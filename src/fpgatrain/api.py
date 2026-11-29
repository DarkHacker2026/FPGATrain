# SPDX-License-Identifier: Apache-2.0
"""Public Python API: training step, MNIST dataset loader, staged precision search."""

from __future__ import annotations

import gc
import gzip
import hashlib
import math
import os
import struct
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fpgatrain.model.layers import MLP
from fpgatrain.model.losses import MSELoss, SoftmaxCrossEntropy
from fpgatrain.model.optimizers import SGD
from fpgatrain.quant.fixed_point import (
    FixedPointConfig,
    quantize,
    saturate_or_wrap,
)
from fpgatrain.quant.rounding import round_shift
from fpgatrain.quant.stochastic import RngStreams
from fpgatrain.reference.update import clip_gradient


@dataclass
class StepMetrics:
    """Per-step integer training telemetry."""

    loss_q: int
    correct: int
    batch_size: int
    sat_count: int
    zero_updates: int
    total_updates: int
    grad_max: int


@dataclass
class TrainingResult:
    """Summary returned by ``train()`` and ``simulate_training()``."""

    final_accuracy: float
    val_accuracy: float | None
    loss_history: list[float]
    sat_count: int
    zero_updates: int
    total_updates: int
    steps_run: int
    seed: int
    provenance: str
    bit_exact: bool | None = None

    @property
    def zero_update_rate(self) -> float:
        return (self.zero_updates / self.total_updates) if self.total_updates > 0 else 0.0


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {path}")
        buf = f.read(count * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(count, rows * cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {path}")
        buf = f.read(count)
    return np.frombuffer(buf, dtype=np.uint8)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mnist_splits(
    *,
    data_dir: str | Path | None = None,
    train_samples: int = 10000,
    val_samples: int = 2000,
    test_samples: int = 10000,
    seed: int = 20261128,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    dict[str, str],
]:
    """Load deterministic MNIST train/validation/test uint8 arrays and file checksums."""
    env_dir = os.environ.get("FPGATRAIN_DATA_DIR") if "os" in globals() else None
    root = (
        Path(data_dir)
        if data_dir is not None
        else (Path(env_dir) if env_dir else Path.home() / ".cache" / "fpgatrain" / "mnist")
    )
    raw_dir = root / "MNIST" / "raw"
    files = {
        "train_images": raw_dir / "train-images-idx3-ubyte.gz",
        "train_labels": raw_dir / "train-labels-idx1-ubyte.gz",
        "test_images": raw_dir / "t10k-images-idx3-ubyte.gz",
        "test_labels": raw_dir / "t10k-labels-idx1-ubyte.gz",
    }
    missing = [p for p in files.values() if not p.exists()]
    if missing:
        try:
            import torchvision

            torchvision.datasets.MNIST(root=str(root), train=True, download=True)
            torchvision.datasets.MNIST(root=str(root), train=False, download=True)
        except Exception as exc:  # pragma: no cover - network/optional dep
            raise FileNotFoundError(
                f"MNIST raw IDX files missing under {raw_dir}: {missing}"
            ) from exc

    checksums = {name: _sha256_file(p) for name, p in files.items()}
    x_tr_all = _read_idx_images(files["train_images"])
    y_tr_all = _read_idx_labels(files["train_labels"])
    x_te_all = _read_idx_images(files["test_images"])
    y_te_all = _read_idx_labels(files["test_labels"])

    if train_samples + val_samples > len(x_tr_all):
        raise ValueError("train_samples + val_samples exceeds 60,000 MNIST training samples")
    if test_samples > len(x_te_all):
        raise ValueError("test_samples exceeds 10,000 MNIST test samples")

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(x_tr_all))
    tr_idx = perm[:train_samples]
    va_idx = perm[train_samples : train_samples + val_samples]

    return (
        (x_tr_all[tr_idx], y_tr_all[tr_idx]),
        (x_tr_all[va_idx], y_tr_all[va_idx]),
        (x_te_all[:test_samples], y_te_all[:test_samples]),
        checksums,
    )


def quantize_uint8_dataset(
    images: np.ndarray,
    config: FixedPointConfig,
) -> list[list[int]]:
    """Quantize uint8 [0..255] image rows into fixed-point ``(act_width, act_frac)`` ints."""
    lut = [
        quantize(
            px / 255.0,
            config.act_width,
            config.act_frac,
            rounding="nearest",
            saturation=True,
            allow_float=True,
        )
        for px in range(256)
    ]
    return [[lut[int(px)] for px in row] for row in images]


def _make_loss(model: MLP, *, target_shift: int = 0) -> MSELoss | SoftmaxCrossEntropy:
    if model.loss_name == "mse":
        return MSELoss(model.config, target_shift=target_shift)
    return SoftmaxCrossEntropy(model.config)


def _learning_rate_to_shift(learning_rate: float) -> int:
    exp = round(math.log2(learning_rate))
    if abs(learning_rate - (2.0**exp)) > 1e-12:
        raise ValueError(
            f"Hardware SGD requires power-of-two learning_rate, got {learning_rate}"
        )
    return int(exp)


def train_step(
    model: MLP,
    batch_inputs: list[list[int]],
    batch_labels: list[int],
    *,
    optimizer: SGD,
    rng_streams: RngStreams,
    target_shift: int = 0,
) -> StepMetrics:
    """Execute one bit-exact integer fixed-point forward + backward + optimizer update step."""
    batch_size = len(batch_inputs)
    if batch_size == 0 or batch_size != len(batch_labels):
        raise ValueError("batch_inputs and batch_labels must be non-empty of equal length")

    cfg = model.config
    loss_fn = _make_loss(model, target_shift=target_shift)
    num_layers = len(model.linear_layers)

    # Zero batch gradient accumulators
    accum_gw: list[list[list[int]]] = [
        [[0] * layer.in_features for _ in range(layer.out_features)]
        for layer in model.linear_layers
    ]
    accum_gb: list[list[int]] = [[0] * layer.out_features for layer in model.linear_layers]

    loss_sum = 0
    correct = 0
    sat_total = 0
    grad_max = 0

    for x, label in zip(batch_inputs, batch_labels, strict=True):
        preds, cache, fwd_sat = model.forward_with_cache(x, rng_streams=rng_streams)
        sat_total += fwd_sat

        # Accuracy prediction (argmax)
        pred_cls = 0
        best_v = preds[0]
        for k in range(1, len(preds)):
            if preds[k] > best_v:
                best_v = preds[k]
                pred_cls = k
        if pred_cls == label:
            correct += 1

        loss_prng = rng_streams.get("loss")
        if isinstance(loss_fn, MSELoss):
            lq, lsat1 = loss_fn.loss(preds, label, prng=loss_prng)
            g_out, lsat2 = loss_fn.grad(preds, label, prng=loss_prng)
            sat_total += lsat1 + lsat2
            loss_sum += lq
        else:
            g_out, lsat2, _ = loss_fn.grad(preds, label, prng=loss_prng)
            sat_total += lsat2

        for idx in range(num_layers - 1, -1, -1):
            layer_in, pre_act = cache[idx]
            if idx < num_layers - 1:
                assert pre_act is not None
                g_out = model.activation.backward(g_out, pre_act)

            bwd_prng = rng_streams.get(f"backward_layer_{idx}")
            g_in, gw, gb, bwd_sat = model.linear_layers[idx].backward(
                g_out,
                layer_in,
                compute_grad_in=(idx > 0),
                prng=bwd_prng,
            )
            sat_total += bwd_sat

            if batch_size == 1:
                accum_gw[idx] = gw
                accum_gb[idx] = gb
            else:
                gw_acc = accum_gw[idx]
                nz_cols = [c_j for c_j, a_v in enumerate(layer_in) if a_v != 0]
                for r_i, row in enumerate(gw):
                    if g_out[r_i] == 0:
                        continue
                    acc_row = gw_acc[r_i]
                    for c_j in nz_cols:
                        gval = row[c_j]
                        if gval:
                            acc_row[c_j] += gval
                gb_acc = accum_gb[idx]
                for r_i, gval in enumerate(gb):
                    if gval:
                        gb_acc[r_i] += gval

            if idx > 0:
                assert g_in is not None
                g_out = g_in

    # Batch-normalize (exact power-of-two shift when power-of-two, else integer floor div),
    # optional clipping, and update each layer on its isolated optimizer RNG stream.
    is_pow2 = (batch_size & (batch_size - 1)) == 0
    batch_shift = batch_size.bit_length() - 1 if is_pow2 else 0
    lo_g = -(1 << (cfg.grad_width - 1))
    hi_g = (1 << (cfg.grad_width - 1)) - 1
    mod_g = 1 << cfg.grad_width
    sat_g = cfg.saturation
    is_stoch_g = cfg.rounding == "stochastic"
    is_near_g = cfg.rounding == "nearest"
    half_b = 1 << (batch_shift - 1) if batch_shift > 0 else 0
    b_mask = (1 << batch_shift) - 1 if batch_shift > 0 else 0

    zero_updates = 0
    total_updates = 0
    for idx, layer in enumerate(model.linear_layers):
        opt_prng = rng_streams.get(f"optimizer_layer_{idx}")
        if batch_size > 1:
            norm_gw: list[list[int]] = []
            if is_pow2 and is_stoch_g:
                words_b = (batch_shift + opt_prng.width - 1) // opt_prng.width
                s_lfsr = opt_prng.state
                lfsr_mask = opt_prng._mask
                t0, t1, t2, t3 = opt_prng._t0, opt_prng._t1, opt_prng._t2, opt_prng._t3
                lfsr_w = opt_prng.width
                for row in accum_gw[idx]:
                    nrow: list[int] = []
                    for s_val in row:
                        if words_b == 1:
                            u = s_lfsr & b_mask
                            if t0 >= 0:
                                fb = (
                                    (s_lfsr >> t0)
                                    ^ (s_lfsr >> t1)
                                    ^ (s_lfsr >> t2)
                                    ^ (s_lfsr >> t3)
                                ) & 1
                            else:
                                fb = 0
                                for tb in opt_prng._tap_bits:
                                    fb ^= (s_lfsr >> tb) & 1
                            s_lfsr = ((s_lfsr << 1) | fb) & lfsr_mask
                        else:
                            u_c = 0
                            for wi in range(words_b):
                                u_c |= s_lfsr << (wi * lfsr_w)
                                if t0 >= 0:
                                    fb = (
                                        (s_lfsr >> t0)
                                        ^ (s_lfsr >> t1)
                                        ^ (s_lfsr >> t2)
                                        ^ (s_lfsr >> t3)
                                    ) & 1
                                else:
                                    fb = 0
                                    for tb in opt_prng._tap_bits:
                                        fb ^= (s_lfsr >> tb) & 1
                                s_lfsr = ((s_lfsr << 1) | fb) & lfsr_mask
                            u = u_c & b_mask
                        q = s_val >> batch_shift
                        r = s_val - (q << batch_shift)
                        g_avg = q + 1 if u < r else q
                        if g_avg > hi_g or g_avg < lo_g:
                            sat_total += 1
                            g_avg = (
                                (hi_g if g_avg > hi_g else lo_g)
                                if sat_g
                                else ((g_avg - lo_g) & (mod_g - 1)) + lo_g
                            )
                        nrow.append(g_avg)
                    norm_gw.append(nrow)
                opt_prng.state = s_lfsr
                opt_prng.words_consumed += (
                    len(accum_gw[idx]) * len(accum_gw[idx][0]) * words_b
                )
            elif is_pow2 and is_near_g:
                for row in accum_gw[idx]:
                    nrow = []
                    for s_val in row:
                        if s_val == 0:
                            nrow.append(0)
                            continue
                        q = s_val >> batch_shift
                        r = s_val - (q << batch_shift)
                        if r < half_b:
                            g_avg = q
                        elif r > half_b:
                            g_avg = q + 1
                        else:
                            g_avg = q if (q & 1) == 0 else q + 1
                        if g_avg > hi_g or g_avg < lo_g:
                            sat_total += 1
                            g_avg = (
                                (hi_g if g_avg > hi_g else lo_g)
                                if sat_g
                                else ((g_avg - lo_g) & (mod_g - 1)) + lo_g
                            )
                        nrow.append(g_avg)
                    norm_gw.append(nrow)
            else:
                for row in accum_gw[idx]:
                    nrow = []
                    for s_val in row:
                        if is_pow2:
                            g_avg = round_shift(
                                s_val, batch_shift, mode=cfg.rounding, prng=opt_prng
                            )
                        else:
                            g_avg = s_val // batch_size
                        g_sat, sat_flag = saturate_or_wrap(g_avg, cfg.grad_width, cfg.saturation)
                        if sat_flag:
                            sat_total += 1
                        nrow.append(g_sat)
                    norm_gw.append(nrow)

            norm_gb: list[int] = []
            for s_val in accum_gb[idx]:
                if is_pow2:
                    g_avg = round_shift(s_val, batch_shift, mode=cfg.rounding, prng=opt_prng)
                else:
                    g_avg = s_val // batch_size
                g_sat, sat_flag = saturate_or_wrap(g_avg, cfg.grad_width, cfg.saturation)
                if sat_flag:
                    sat_total += 1
                norm_gb.append(g_sat)
        else:
            norm_gw = accum_gw[idx]
            norm_gb = accum_gb[idx]

        if optimizer.grad_clip is not None:
            clipped_gw: list[list[int]] = []
            for row in norm_gw:
                crow, _ = clip_gradient(row, optimizer.grad_clip)
                clipped_gw.append(crow)
            norm_gw = clipped_gw
            norm_gb, _ = clip_gradient(norm_gb, optimizer.grad_clip)

        for row in norm_gw:
            for gval in row:
                ag = abs(gval)
                if ag > grad_max:
                    grad_max = ag

        sat_u, zero_u, tot_u = optimizer.step_layer(
            layer, norm_gw, norm_gb, prng=opt_prng
        )
        sat_total += sat_u
        zero_updates += zero_u
        total_updates += tot_u

    return StepMetrics(
        loss_q=loss_sum // batch_size,
        correct=correct,
        batch_size=batch_size,
        sat_count=sat_total,
        zero_updates=zero_updates,
        total_updates=total_updates,
        grad_max=grad_max,
    )


def evaluate_model(
    model: MLP,
    inputs: list[list[int]],
    labels: list[int],
) -> float:
    """Evaluate classification accuracy on quantized integer inputs."""
    if not inputs:
        return 0.0
    correct = 0
    for x, y in zip(inputs, labels, strict=True):
        if model.predict(x) == y:
            correct += 1
    return correct / float(len(inputs))


def simulate_training(
    model: MLP,
    train_inputs: list[list[int]],
    train_labels: list[int],
    *,
    val_inputs: list[list[int]] | None = None,
    val_labels: list[int] | None = None,
    test_inputs: list[list[int]] | None = None,
    test_labels: list[int] | None = None,
    steps: int | None = None,
    epochs: int = 1,
    batch_size: int = 1,
    lr_shift: int = -8,
    momentum_shift: int | None = None,
    grad_clip: int | None = None,
    seed: int = 20261128,
    provenance: str = "PYTHON_FIXED_POINT_REFERENCE",
    target_shift: int = 0,
    on_epoch_end: Callable[[int, MLP, int, int, int], None] | None = None,
) -> TrainingResult:
    """Run deterministic fixed-point simulation training over integer inputs."""
    rng_streams = RngStreams(
        root_seed=model.config.stochastic_seed,
        lfsr_width=model.config.stochastic_lfsr_width,
    )
    opt = SGD(lr_shift=lr_shift, momentum_shift=momentum_shift, grad_clip=grad_clip)
    n_samples = len(train_inputs)
    if n_samples == 0:
        raise ValueError("train_inputs must be non-empty")

    order_rng = np.random.Generator(np.random.PCG64(seed))
    loss_history: list[float] = []
    sat_total = 0
    zero_updates = 0
    total_updates = 0
    steps_run = 0
    epoch_idx = 0

    steps_per_epoch = (n_samples + batch_size - 1) // batch_size
    max_steps = steps if steps is not None else epochs * steps_per_epoch
    while steps_run < max_steps:
        epoch_idx += 1
        perm = order_rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            if steps_run >= max_steps:
                break
            idx_slice = perm[start : start + batch_size]
            bx = [train_inputs[int(i)] for i in idx_slice]
            by = [int(train_labels[int(i)]) for i in idx_slice]
            metrics = train_step(
                model,
                bx,
                by,
                optimizer=opt,
                rng_streams=rng_streams,
                target_shift=target_shift,
            )
            loss_history.append(float(metrics.loss_q) / float(1 << model.config.accum_frac))
            sat_total += metrics.sat_count
            zero_updates += metrics.zero_updates
            total_updates += metrics.total_updates
            steps_run += 1
        if on_epoch_end is not None:
            on_epoch_end(epoch_idx, model, sat_total, zero_updates, total_updates)

    val_acc = (
        evaluate_model(model, val_inputs, val_labels)
        if val_inputs is not None and val_labels is not None
        else None
    )
    if test_inputs is not None and test_labels is not None:
        final_acc = evaluate_model(model, test_inputs, test_labels)
    elif val_acc is not None:
        final_acc = val_acc
    else:
        final_acc = evaluate_model(model, train_inputs, train_labels)

    return TrainingResult(
        final_accuracy=final_acc,
        val_accuracy=val_acc,
        loss_history=loss_history,
        sat_count=sat_total,
        zero_updates=zero_updates,
        total_updates=total_updates,
        steps_run=steps_run,
        seed=seed,
        provenance=provenance,
        bit_exact=None,
    )


def train(
    model: MLP,
    dataset: str = "mnist",
    *,
    backend: str = "simulation",
    steps: int = 1000,
    batch_size: int = 1,
    learning_rate: float = 2**-8,
    momentum_shift: int | None = None,
    grad_clip: int | None = None,
    train_samples: int = 10000,
    val_samples: int = 2000,
    test_samples: int = 10000,
    seed: int = 20261128,
    data_dir: str | Path | None = None,
) -> TrainingResult:
    """High-level training entry point matching the v0.1 public API."""
    if backend != "simulation":
        raise NotImplementedError(
            f"Backend {backend!r} is implemented in Phase 3-4; Phase 1 supports 'simulation'."
        )
    if dataset != "mnist":
        raise ValueError(f"Unsupported dataset {dataset!r}; expected 'mnist'")

    lr_shift = _learning_rate_to_shift(learning_rate)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te), _ = load_mnist_splits(
        data_dir=data_dir,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        seed=seed,
    )
    q_tr = quantize_uint8_dataset(x_tr, model.config)
    q_va = quantize_uint8_dataset(x_va, model.config)
    q_te = quantize_uint8_dataset(x_te, model.config)
    y_tr_list = [int(v) for v in y_tr]
    y_va_list = [int(v) for v in y_va]
    y_te_list = [int(v) for v in y_te]

    provenance = (
        "REPRESENTATIVE_MNIST_BENCHMARK"
        if train_samples >= 10000 and test_samples >= 10000
        else "SMOKE-SCALE DIAGNOSTIC ONLY / NOT EVIDENCE OF MNIST ACCEPTANCE"
    )
    return simulate_training(
        model,
        q_tr,
        y_tr_list,
        val_inputs=q_va,
        val_labels=y_va_list,
        test_inputs=q_te,
        test_labels=y_te_list,
        steps=steps,
        batch_size=batch_size,
        lr_shift=lr_shift,
        momentum_shift=momentum_shift,
        grad_clip=grad_clip,
        seed=seed,
        provenance=provenance,
    )


def verify_bit_exact(*args: Any, **kwargs: Any) -> bool:
    """Phase 2+ RTL vs. Python bit-exact verification entry point."""
    raise NotImplementedError(
        "RTL cocotb verification is implemented starting in Phase 2."
    )


@dataclass
class SweepCandidate:
    """One candidate evaluation entry produced by ``PrecisionSearch``."""

    stage: str
    name: str
    config: FixedPointConfig
    lr_shift: int
    grad_clip: int | None
    momentum_shift: int | None
    train_samples: int
    val_samples: int
    test_samples: int
    val_accuracy: float
    test_accuracy: float
    sat_count: int
    zero_update_rate: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config"] = asdict(self.config)
        return d


class PrecisionSearch:
    """Staged fixed-point precision search (Stages A-F) over width/rounding/frac/LR/clip."""

    FRAC_PROFILES: dict[int, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = {
        # (act_frac, weight_frac, grad_frac, accum_frac)
        8: ((4, 4, 5, 8), (5, 5, 6, 10)),
        10: ((5, 5, 7, 10), (6, 6, 8, 12)),
        12: ((6, 6, 8, 12), (7, 7, 9, 14)),
        16: ((8, 8, 10, 16), (10, 10, 12, 20)),
    }

    def __init__(
        self,
        *,
        layers: list[int] | None = None,
        seed: int = 20261128,
        batch_size: int = 32,
        epochs: int = 4,
    ) -> None:
        self.layers = layers or [784, 64, 10]
        self.seed = seed
        self.batch_size = batch_size
        self.epochs = epochs

    @staticmethod
    def make_config(
        width: int,
        profile_idx: int = 0,
        *,
        rounding: str = "stochastic",
        saturation: bool = True,
        seed: int = 0xA5A5,
        lfsr_width: int = 16,
    ) -> FixedPointConfig:
        af, wf, gf, acc_f = PrecisionSearch.FRAC_PROFILES[width][profile_idx]
        acc_w = max(2 * width + 6, 20)
        opt_w = max(width + 6, 16)
        opt_f = max(wf + 4, 8)
        return FixedPointConfig(
            act_width=width,
            act_frac=af,
            weight_width=width,
            weight_frac=wf,
            grad_width=max(width + 2, 10),
            grad_frac=gf,
            accum_width=acc_w,
            accum_frac=acc_f,
            optimizer_state_width=opt_w,
            optimizer_state_frac=opt_f,
            rounding=rounding,  # type: ignore[arg-type]
            saturation=saturation,
            stochastic_seed=seed,
            stochastic_lfsr_width=lfsr_width,
        )

    def evaluate_candidate(
        self,
        *,
        stage: str,
        name: str,
        cfg: FixedPointConfig,
        lr_shift: int,
        grad_clip: int | None,
        momentum_shift: int | None,
        x_tr: np.ndarray,
        y_tr: list[int],
        x_va: np.ndarray,
        y_va: list[int],
        x_te: np.ndarray,
        y_te: list[int],
        rationale: str,
    ) -> SweepCandidate:
        q_tr = quantize_uint8_dataset(x_tr, cfg)
        model = MLP(
            self.layers,
            activation="relu",
            loss="mse",
            optimizer="sgd_momentum" if momentum_shift is not None else "sgd",
            config=cfg,
            init_seed=self.seed,
        )
        res = simulate_training(
            model,
            q_tr,
            y_tr,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr_shift=lr_shift,
            momentum_shift=momentum_shift,
            grad_clip=grad_clip,
            seed=self.seed,
        )
        del q_tr
        gc.collect()

        q_va = quantize_uint8_dataset(x_va, cfg)
        val_acc = evaluate_model(model, q_va, y_va)
        del q_va
        gc.collect()

        q_te = quantize_uint8_dataset(x_te, cfg)
        test_acc = evaluate_model(model, q_te, y_te)
        del q_te
        gc.collect()

        return SweepCandidate(
            stage=stage,
            name=name,
            config=cfg,
            lr_shift=lr_shift,
            grad_clip=grad_clip,
            momentum_shift=momentum_shift,
            train_samples=int(len(x_tr)),
            val_samples=int(len(x_va)),
            test_samples=int(len(x_te)),
            val_accuracy=val_acc,
            test_accuracy=test_acc,
            sat_count=res.sat_count,
            zero_update_rate=res.zero_update_rate,
            rationale=rationale,
        )

    def evaluate_batch(
        self,
        specs: list[dict[str, Any]],
        x_tr: np.ndarray,
        y_tr: list[int],
        x_va: np.ndarray,
        y_va: list[int],
        x_te: np.ndarray,
        y_te: list[int],
        *,
        max_workers: int = 1,
        on_candidate_done: Callable[[SweepCandidate], None] | None = None,
    ) -> list[SweepCandidate]:
        """Evaluate a list of candidate specs sequentially or across worker processes."""
        if max_workers <= 1 or len(specs) <= 1:
            out: list[SweepCandidate] = []
            for s in specs:
                cand = self.evaluate_candidate(
                    stage=s["stage"],
                    name=s["name"],
                    cfg=s["cfg"],
                    lr_shift=s["lr_shift"],
                    grad_clip=s["grad_clip"],
                    momentum_shift=s["momentum_shift"],
                    x_tr=x_tr,
                    y_tr=y_tr,
                    x_va=x_va,
                    y_va=y_va,
                    x_te=x_te,
                    y_te=y_te,
                    rationale=s["rationale"],
                )
                if on_candidate_done is not None:
                    on_candidate_done(cand)
                out.append(cand)
            return out

        with ProcessPoolExecutor(max_workers=min(max_workers, len(specs))) as pool:
            futures = [
                pool.submit(
                    self.evaluate_candidate,
                    stage=s["stage"],
                    name=s["name"],
                    cfg=s["cfg"],
                    lr_shift=s["lr_shift"],
                    grad_clip=s["grad_clip"],
                    momentum_shift=s["momentum_shift"],
                    x_tr=x_tr,
                    y_tr=y_tr,
                    x_va=x_va,
                    y_va=y_va,
                    x_te=x_te,
                    y_te=y_te,
                    rationale=s["rationale"],
                )
                for s in specs
            ]
            return [f.result() for f in futures]

    def run_staged(
        self,
        x_tr: np.ndarray,
        y_tr: list[int],
        x_va: np.ndarray,
        y_va: list[int],
        x_te: np.ndarray,
        y_te: list[int],
        *,
        max_workers: int = 1,
        include_stage_f: bool = False,
        on_candidate_done: Callable[[SweepCandidate], None] | None = None,
    ) -> list[SweepCandidate]:
        """Execute staged precision search (Stages A-E, plus optional Stage F)."""
        results: list[SweepCandidate] = []

        # Stage A: Width sweep (profile 0, stochastic, sat=True, lr_shift=-8, clip=None)
        specs_a = [
            {
                "stage": "A_width",
                "name": f"w{w}_p0_stoch_sat1_lr-8",
                "cfg": self.make_config(w, 0, rounding="stochastic", saturation=True),
                "lr_shift": -8,
                "grad_clip": None,
                "momentum_shift": None,
                "rationale": "Stage A: baseline width sweep",
            }
            for w in (8, 10, 12, 16)
        ]
        stage_a = self.evaluate_batch(
            specs_a,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            max_workers=max_workers,
            on_candidate_done=on_candidate_done,
        )
        results.extend(stage_a)
        best_w = max(stage_a, key=lambda c: c.val_accuracy).config.act_width

        # Stage B: Rounding x Saturation for best width
        specs_b = [
            {
                "stage": "B_round_sat",
                "name": f"w{best_w}_p0_{rnd}_sat{int(sat)}_lr-8",
                "cfg": self.make_config(best_w, 0, rounding=rnd, saturation=sat),
                "lr_shift": -8,
                "grad_clip": None,
                "momentum_shift": None,
                "rationale": f"Stage B: rounding={rnd}, saturation={sat} at width={best_w}",
            }
            for rnd in ("nearest", "stochastic")
            for sat in (True, False)
        ]
        stage_b = self.evaluate_batch(
            specs_b,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            max_workers=max_workers,
            on_candidate_done=on_candidate_done,
        )
        results.extend(stage_b)
        best_b = max(stage_b, key=lambda c: c.val_accuracy)
        best_rnd = best_b.config.rounding
        best_sat = best_b.config.saturation

        # Stage C: Fractional profile sweep (profile 0 vs profile 1)
        specs_c = [
            {
                "stage": "C_frac_profile",
                "name": f"w{best_w}_p{pidx}_{best_rnd}_sat{int(best_sat)}_lr-8",
                "cfg": self.make_config(best_w, pidx, rounding=best_rnd, saturation=best_sat),
                "lr_shift": -8,
                "grad_clip": None,
                "momentum_shift": None,
                "rationale": f"Stage C: fraction profile {pidx} for width={best_w}",
            }
            for pidx in (0, 1)
        ]
        stage_c = self.evaluate_batch(
            specs_c,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            max_workers=max_workers,
            on_candidate_done=on_candidate_done,
        )
        results.extend(stage_c)
        best_c = max(stage_c, key=lambda c: c.val_accuracy)
        best_cfg = best_c.config

        # Stage D: Learning-rate shift sweep (-6 .. -9)
        specs_d = [
            {
                "stage": "D_lr_shift",
                "name": f"w{best_w}_{best_rnd}_sat{int(best_sat)}_lr{lrs}",
                "cfg": best_cfg,
                "lr_shift": lrs,
                "grad_clip": None,
                "momentum_shift": None,
                "rationale": f"Stage D: lr_shift={lrs}",
            }
            for lrs in (-6, -7, -8, -9)
        ]
        stage_d = self.evaluate_batch(
            specs_d,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            max_workers=max_workers,
            on_candidate_done=on_candidate_done,
        )
        results.extend(stage_d)
        best_lr = max(stage_d, key=lambda c: c.val_accuracy).lr_shift

        # Stage E: Gradient clipping off/on
        clip_thresh = 1 << best_cfg.grad_frac
        specs_e = [
            {
                "stage": "E_grad_clip",
                "name": f"w{best_w}_{best_rnd}_sat{int(best_sat)}_lr{best_lr}_clip{clip_val}",
                "cfg": best_cfg,
                "lr_shift": best_lr,
                "grad_clip": clip_val,
                "momentum_shift": None,
                "rationale": f"Stage E: grad_clip={clip_val}",
            }
            for clip_val in (None, clip_thresh)
        ]
        stage_e = self.evaluate_batch(
            specs_e,
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            y_te,
            max_workers=max_workers,
            on_candidate_done=on_candidate_done,
        )
        results.extend(stage_e)

        if include_stage_f:
            best_e = max(stage_e, key=lambda c: c.val_accuracy)
            cfg_12 = self.make_config(12, 0, rounding=best_rnd, saturation=best_sat)
            specs_f = [
                {
                    "stage": "F_refinement",
                    "name": f"{best_e.name}_mom3_lr-6",
                    "cfg": best_e.config,
                    "lr_shift": -6,
                    "grad_clip": best_e.grad_clip,
                    "momentum_shift": 3,
                    "rationale": (
                        "Stage F: add hardware shift-momentum (1 - 2^-3 = 0.875) at lr=2^-6"
                    ),
                },
                {
                    "stage": "F_refinement",
                    "name": f"{best_e.name}_mom3_lr-7",
                    "cfg": best_e.config,
                    "lr_shift": -7,
                    "grad_clip": best_e.grad_clip,
                    "momentum_shift": 3,
                    "rationale": (
                        "Stage F: add hardware shift-momentum (1 - 2^-3 = 0.875) at lr=2^-7"
                    ),
                },
                {
                    "stage": "F_refinement",
                    "name": f"w12_p0_{best_rnd}_sat{int(best_sat)}_mom3_lr-6",
                    "cfg": cfg_12,
                    "lr_shift": -6,
                    "grad_clip": 1 << cfg_12.grad_frac,
                    "momentum_shift": 3,
                    "rationale": "Stage F: compact 12-bit hardware candidate with shift-momentum",
                },
            ]
            stage_f = self.evaluate_batch(
                specs_f,
                x_tr,
                y_tr,
                x_va,
                y_va,
                x_te,
                y_te,
                max_workers=max_workers,
                on_candidate_done=on_candidate_done,
            )
            results.extend(stage_f)

        return results
