# SPDX-License-Identifier: Apache-2.0
"""Public Python API: training step, MNIST dataset loader, staged precision search."""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import struct
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from fpgatrain._version import __version__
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


# ==============================================================================
# Phase 3 Part 1 Public API
# ==============================================================================

MLP_CONFIG_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "MLPConfig",
    "type": "object",
    "properties": {
        "num_layers": {"type": "integer", "enum": [1, 2]},
        "in_dim": {"type": "integer", "minimum": 1},
        "hidden_dim": {"type": "integer", "minimum": 1},
        "out_dim": {"type": "integer", "minimum": 1},
        "p_lanes": {"type": "integer", "minimum": 1},
        "batch_size": {"type": "integer", "minimum": 1},
        "use_bias": {"type": "boolean"},
        "scale_2x": {"type": "boolean"},
        "act_width": {"type": "integer", "minimum": 2},
        "act_frac": {"type": "integer", "minimum": 0},
        "weight_width": {"type": "integer", "minimum": 2},
        "weight_frac": {"type": "integer", "minimum": 0},
        "grad_width": {"type": "integer", "minimum": 2},
        "grad_frac": {"type": "integer", "minimum": 0},
        "acc_width": {"type": "integer", "minimum": 2},
        "acc_frac_fwd": {"type": "integer", "minimum": 0},
        "acc_frac_bwd": {"type": "integer", "minimum": 0},
        "opt_state_width": {"type": "integer", "minimum": 2},
        "opt_state_frac": {"type": "integer", "minimum": 0},
        "loss_width": {"type": "integer", "minimum": 2},
        "loss_frac": {"type": "integer", "minimum": 0},
        "lr_shift": {"type": "integer"},
        "momentum_shift": {"type": "integer"},
        "rounding": {"type": "string", "enum": ["stochastic", "nearest", "truncate"]},
        "saturation": {"type": "boolean"},
        "use_momentum": {"type": "boolean"},
        "adapt_enable": {"type": "boolean"},
        "replay_depth": {"type": "integer", "minimum": 1},
        "sample_width": {"type": "integer", "minimum": 2},
        "lfsr_width": {"type": "integer", "enum": [8, 12, 16, 24, 32]},
        "seed": {"type": "integer"},
    },
    "additionalProperties": True,
}


def validate_config_dict(data: dict[str, Any]) -> None:
    """Validate raw configuration dictionary against schema."""
    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration must be a dictionary/JSON object, got {type(data).__name__}"
        )
    if "num_layers" in data and data["num_layers"] not in (1, 2):
        raise ValueError(f"num_layers must be 1 or 2, got {data['num_layers']}")
    for dim_key in ("in_dim", "hidden_dim", "out_dim", "p_lanes", "batch_size"):
        if dim_key in data:
            val = data[dim_key]
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{dim_key} must be an integer >= 1, got {val}")
    if "p_lanes" in data and "out_dim" in data and data["p_lanes"] > data["out_dim"]:
        raise ValueError(
            f"p_lanes must be in [1, out_dim={data['out_dim']}], got {data['p_lanes']}"
        )
    if "lfsr_width" in data and data["lfsr_width"] not in (8, 12, 16, 24, 32):
        raise ValueError(
            f"lfsr_width must be in (8, 12, 16, 24, 32), got {data['lfsr_width']}"
        )
    if "seed" in data and data["seed"] == 0:
        raise ValueError("seed must be non-zero")
    if "rounding" in data and data["rounding"] not in ("stochastic", "nearest", "truncate"):
        raise ValueError(
            f"rounding must be 'stochastic', 'nearest', or 'truncate', got {data['rounding']}"
        )


@dataclass
class MLPConfig:
    """Configuration for fixed-point MLP trainer matching ``rtl/ft_mlp_trainer.v``.

    Defaults to the promoted v0.1 hardware configuration.
    """

    # Architecture
    num_layers: int = 2
    in_dim: int = 4
    hidden_dim: int = 4
    out_dim: int = 3
    p_lanes: int = 1
    batch_size: int = 1
    use_bias: bool = True
    scale_2x: bool = True

    # Fixed-point formats
    act_width: int = 16
    act_frac: int = 10
    weight_width: int = 16
    weight_frac: int = 10
    grad_width: int = 16
    grad_frac: int = 12
    acc_width: int = 38
    acc_frac_fwd: int = 20
    acc_frac_bwd: int = 22
    opt_state_width: int = 22
    opt_state_frac: int = 14
    loss_width: int = 16
    loss_frac: int = 10

    # Training hyperparameters
    lr_shift: int = -7
    momentum_shift: int = 1
    rounding: str = "stochastic"
    saturation: bool = True
    use_momentum: bool = True
    adapt_enable: bool = False

    # LFSR & replay
    replay_depth: int = 16
    sample_width: int = 16
    lfsr_width: int = 16
    seed: int = 0xA5A5

    def validate(self) -> None:
        """Validate parameter ranges and hardware constraints."""
        if self.num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2, got {self.num_layers}")
        if self.in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {self.in_dim}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {self.out_dim}")
        if self.p_lanes < 1 or self.p_lanes > self.out_dim:
            raise ValueError(
                f"p_lanes must be in [1, out_dim={self.out_dim}], got {self.p_lanes}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        for name, w in [
            ("act_width", self.act_width),
            ("weight_width", self.weight_width),
            ("grad_width", self.grad_width),
            ("acc_width", self.acc_width),
            ("opt_state_width", self.opt_state_width),
            ("loss_width", self.loss_width),
            ("sample_width", self.sample_width),
        ]:
            if w < 2:
                raise ValueError(f"{name} must be >= 2, got {w}")
        if self.lfsr_width not in (8, 12, 16, 24, 32):
            raise ValueError(
                f"lfsr_width must be in (8, 12, 16, 24, 32), got {self.lfsr_width}"
            )
        if self.seed == 0:
            raise ValueError("seed must be non-zero")
        if self.rounding not in ("stochastic", "nearest", "truncate"):
            raise ValueError(
                f"rounding must be 'stochastic', 'nearest', or 'truncate', got {self.rounding}"
            )

    @property
    def fixed_point(self) -> FixedPointConfig:
        """Return the equivalent ``FixedPointConfig``."""
        return FixedPointConfig(
            act_width=self.act_width,
            act_frac=self.act_frac,
            weight_width=self.weight_width,
            weight_frac=self.weight_frac,
            grad_width=self.grad_width,
            grad_frac=self.grad_frac,
            accum_width=self.acc_width,
            accum_frac=self.acc_frac_fwd,
            optimizer_state_width=self.opt_state_width,
            optimizer_state_frac=self.opt_state_frac,
            rounding=self.rounding,  # type: ignore[arg-type]
            saturation=self.saturation,
            stochastic_seed=self.seed,
            stochastic_lfsr_width=self.lfsr_width,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLPConfig:
        """Construct and validate configuration from flat or nested dictionary."""
        validate_config_dict(data)
        flat: dict[str, Any] = {}

        if "fixed_point" in data and isinstance(data["fixed_point"], dict):
            fp = data["fixed_point"]
            for k, v in fp.items():
                if k == "accum_width":
                    flat["acc_width"] = v
                elif k == "accum_frac":
                    flat["acc_frac_fwd"] = v
                elif k == "stochastic_seed":
                    flat["seed"] = v
                elif k == "stochastic_lfsr_width":
                    flat["lfsr_width"] = v
                else:
                    flat[k] = v

        if "model" in data and isinstance(data["model"], dict):
            m = data["model"]
            if "layers" in m and isinstance(m["layers"], list):
                layers = m["layers"]
                if len(layers) == 2:
                    flat["num_layers"] = 1
                    flat["in_dim"] = layers[0]
                    flat["out_dim"] = layers[1]
                elif len(layers) == 3:
                    flat["num_layers"] = 2
                    flat["in_dim"] = layers[0]
                    flat["hidden_dim"] = layers[1]
                    flat["out_dim"] = layers[2]
            for k in ("use_bias", "p_lanes", "scale_2x"):
                if k in m:
                    flat[k] = m[k]

        if "training" in data and isinstance(data["training"], dict):
            tr = data["training"]
            for k in ("lr_shift", "momentum_shift", "batch_size", "seed", "adapt_enable"):
                if k in tr:
                    flat[k] = tr[k]
            if "optimizer" in tr:
                flat["use_momentum"] = "mom" in str(tr["optimizer"]).lower()

        for k, v in data.items():
            if k not in ("fixed_point", "model", "training"):
                flat[k] = v

        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in flat.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    def to_json(self, path: Path | str | None = None, indent: int = 2) -> str:
        """Serialize configuration to JSON string and optionally write to file."""
        s = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s

    @classmethod
    def from_json(cls, path_or_str: Path | str) -> MLPConfig:
        """Deserialize configuration from JSON file or JSON string."""
        p = Path(path_or_str)
        if p.exists() and p.is_file():
            raw_text = p.read_text(encoding="utf-8")
        else:
            raw_text = str(path_or_str)
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in config, got {type(data).__name__}")
        return cls.from_dict(data)


@dataclass
class TrainResult:
    """Deterministic, serializable training result."""

    steps_run: int
    final_loss: float
    loss_history: list[float]
    sat_count: int
    zero_updates: int
    total_updates: int
    weight_change_count: int
    flags: dict[str, bool]
    weights: dict[str, Any]
    biases: dict[str, Any]
    backend: str = "reference"
    predictions: list[list[int]] = field(default_factory=list)

    @property
    def zero_update_rate(self) -> float:
        """Fraction of total weight updates that were zero/frozen."""
        return (self.zero_updates / self.total_updates) if self.total_updates > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert results to serializable dictionary."""
        return {
            "steps_run": self.steps_run,
            "final_loss": self.final_loss,
            "loss_history": self.loss_history,
            "sat_count": self.sat_count,
            "zero_updates": self.zero_updates,
            "total_updates": self.total_updates,
            "weight_change_count": self.weight_change_count,
            "zero_update_rate": self.zero_update_rate,
            "flags": self.flags,
            "weights": self.weights,
            "biases": self.biases,
            "backend": self.backend,
            "predictions": self.predictions,
        }

    def to_json(self, path: Path | str | None = None, indent: int = 2) -> str:
        """Serialize result to JSON string and optionally save to file."""
        s = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s


def train_mlp(
    config: MLPConfig | dict[str, Any] | None = None,
    dataset: list[tuple[list[int], list[int]]] | None = None,
    steps: int = 1,
    backend: str = "reference",
    seed: int | None = None,
) -> TrainResult:
    """Train an MLP using the bit-exact fixed-point reference or RTL simulation."""
    if config is None:
        cfg = MLPConfig()
    elif isinstance(config, dict):
        cfg = MLPConfig.from_dict(config)
    else:
        cfg = config
    cfg.validate()

    if backend == "simulation":
        sim_res = run_simulation(config=cfg, top="ft_mlp_trainer", vec_count=steps)
        return TrainResult(
            steps_run=steps,
            final_loss=0.0,
            loss_history=[0.0] * steps,
            sat_count=0,
            zero_updates=0,
            total_updates=0,
            weight_change_count=0,
            flags={"sim_pass": sim_res["status"] == "PASS"},
            weights={},
            biases={},
            backend="simulation",
        )

    if backend != "reference":
        raise ValueError(f"Unknown backend '{backend}'. Must be 'reference' or 'simulation'.")

    from fpgatrain.reference.trainer import MlpTrainerRef

    ref = MlpTrainerRef(
        num_layers=cfg.num_layers,
        in_dim=cfg.in_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        p_lanes=cfg.p_lanes,
        batch_size=cfg.batch_size,
        act_width=cfg.act_width,
        act_frac=cfg.act_frac,
        weight_width=cfg.weight_width,
        weight_frac=cfg.weight_frac,
        grad_width=cfg.grad_width,
        grad_frac=cfg.grad_frac,
        acc_width=cfg.acc_width,
        acc_frac_fwd=cfg.acc_frac_fwd,
        acc_frac_bwd=cfg.acc_frac_bwd,
        opt_state_width=cfg.opt_state_width,
        opt_state_frac=cfg.opt_state_frac,
        loss_width=cfg.loss_width,
        loss_frac=cfg.loss_frac,
        use_bias=cfg.use_bias,
        scale_2x=cfg.scale_2x,
        lr_shift=cfg.lr_shift,
        momentum_shift=cfg.momentum_shift,
        rounding=cfg.rounding,
        saturation=cfg.saturation,
        adapt_enable=cfg.adapt_enable,
        replay_depth=cfg.replay_depth,
        sample_width=cfg.sample_width,
        lfsr_width=cfg.lfsr_width,
        seed=seed if seed is not None else cfg.seed,
    )

    ref.configure(
        freeze=False,
        task_id=0,
        adapt_en=cfg.adapt_enable,
        replay_en=False,
        use_momentum=cfg.use_momentum,
    )

    if dataset is None:
        gen_data: list[tuple[list[int], list[int]]] = []
        for s in range(steps * cfg.batch_size):
            x = [int(((i * 17 + s * 31) % 1024) - 512) for i in range(cfg.in_dim)]
            y = [int(((o * 23 + s * 41) % 512) - 256) for o in range(cfg.out_dim)]
            gen_data.append((x, y))
        data_samples = gen_data
    else:
        data_samples = dataset

    loss_history: list[float] = []
    all_preds: list[list[int]] = []
    total_sat = 0
    zero_upds = 0
    total_upds = 0
    w_chgs = 0
    flags_acc = {
        "fwd_sat_flag": False,
        "bwd_sat_flag": False,
        "opt_sat_flag": False,
        "replay_full_flag": False,
        "policy_changed": False,
        "error": False,
    }

    n_weights = (
        (cfg.out_dim * cfg.in_dim)
        if cfg.num_layers == 1
        else (cfg.hidden_dim * cfg.in_dim + cfg.out_dim * cfg.hidden_dim)
    )
    if cfg.use_bias:
        n_biases = cfg.out_dim if cfg.num_layers == 1 else (cfg.hidden_dim + cfg.out_dim)
    else:
        n_biases = 0
    updates_per_sample = n_weights + n_biases

    idx = 0
    for _ in range(steps):
        batch: list[tuple[list[int], list[int]]] = []
        for _ in range(cfg.batch_size):
            batch.append(data_samples[idx % len(data_samples)])
            idx += 1
        res = ref.run_pass(batch)
        for p in res["preds"]:
            all_preds.append(p)
        for loss_int in res["losses"]:
            loss_history.append(float(loss_int) / (1 << cfg.loss_frac))
        for k in flags_acc:
            if res.get(k, False):
                flags_acc[k] = True
        total_upds += updates_per_sample * cfg.batch_size

    weights_dict = {
        "w0": [row[:] for row in ref.w0],
        "w1": [row[:] for row in ref.w1] if cfg.num_layers == 2 else [],
    }
    biases_dict = {
        "b0": list(ref.b0) if cfg.use_bias else [],
        "b1": list(ref.b1) if (cfg.use_bias and cfg.num_layers == 2) else [],
    }

    final_loss = loss_history[-1] if loss_history else 0.0

    return TrainResult(
        steps_run=steps,
        final_loss=final_loss,
        loss_history=loss_history,
        sat_count=total_sat,
        zero_updates=zero_upds,
        total_updates=total_upds,
        weight_change_count=w_chgs,
        flags=flags_acc,
        weights=weights_dict,
        biases=biases_dict,
        backend="reference",
        predictions=all_preds,
    )


def evaluate_mlp(
    config: MLPConfig | dict[str, Any] | None = None,
    weights: dict[str, Any] | None = None,
    inputs: list[list[int]] | None = None,
    targets: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate an MLP forward pass and compute predictions and losses."""
    if config is None:
        cfg = MLPConfig()
    elif isinstance(config, dict):
        cfg = MLPConfig.from_dict(config)
    else:
        cfg = config
    cfg.validate()

    from fpgatrain.reference.activation import relu
    from fpgatrain.reference.dense import dense_forward
    from fpgatrain.reference.loss import mse_loss_and_grad_from_targets
    from fpgatrain.reference.trainer import MlpTrainerRef

    ref = MlpTrainerRef(
        num_layers=cfg.num_layers,
        in_dim=cfg.in_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        p_lanes=cfg.p_lanes,
        batch_size=1,
        act_width=cfg.act_width,
        act_frac=cfg.act_frac,
        weight_width=cfg.weight_width,
        weight_frac=cfg.weight_frac,
        grad_width=cfg.grad_width,
        grad_frac=cfg.grad_frac,
        acc_width=cfg.acc_width,
        acc_frac_fwd=cfg.acc_frac_fwd,
        acc_frac_bwd=cfg.acc_frac_bwd,
        opt_state_width=cfg.opt_state_width,
        opt_state_frac=cfg.opt_state_frac,
        loss_width=cfg.loss_width,
        loss_frac=cfg.loss_frac,
        use_bias=cfg.use_bias,
        scale_2x=cfg.scale_2x,
        rounding=cfg.rounding,
        saturation=cfg.saturation,
        seed=cfg.seed,
    )

    if weights is not None:
        if "w0" in weights and weights["w0"]:
            ref.w0 = [list(row) for row in weights["w0"]]
        if "w1" in weights and weights["w1"] and cfg.num_layers == 2:
            ref.w1 = [list(row) for row in weights["w1"]]
        if "b0" in weights and weights["b0"] and cfg.use_bias:
            ref.b0 = list(weights["b0"])
        if "b1" in weights and weights["b1"] and cfg.use_bias and cfg.num_layers == 2:
            ref.b1 = list(weights["b1"])

    if inputs is None:
        inputs = [[int((i * 100) % 512) for i in range(cfg.in_dim)]]

    cfg_fwd = ref._fwd_cfg()
    predictions: list[list[int]] = []
    losses: list[float] = []

    for idx, x in enumerate(inputs):
        b0_in = ref.b0 if ref.use_bias else None
        z0, _ = dense_forward(x, ref.w0, b0_in, cfg_fwd, prng=ref.prng_fwd0)
        if cfg.num_layers == 2:
            h0 = relu(z0)
            b1_in = ref.b1 if ref.use_bias else None
            preds, _ = dense_forward(h0, ref.w1, b1_in, cfg_fwd, prng=ref.prng_fwd1)
        else:
            preds = z0
        predictions.append(preds)

        if targets is not None and idx < len(targets):
            y = targets[idx]
            _, _, loss_val, _ = mse_loss_and_grad_from_targets(
                preds,
                y,
                pred_frac=cfg.act_frac,
                target_frac=cfg.act_frac,
                grad_width=cfg.grad_width,
                grad_frac=cfg.grad_frac,
                loss_width=cfg.loss_width,
                loss_frac=cfg.loss_frac,
                rounding=cfg.rounding,
                saturation=cfg.saturation,
                scale_2x=cfg.scale_2x,
                prng=ref.prng_loss,
            )
            losses.append(float(loss_val) / (1 << cfg.loss_frac))

    return {
        "predictions": predictions,
        "losses": losses,
        "sample_count": len(inputs),
        "config": cfg.to_dict(),
    }


def generate_rtl(
    config: MLPConfig | dict[str, Any] | None = None,
    output_dir: Path | str = "rtl_gen",
) -> dict[str, Any]:
    """Generate and package RTL sources with configuration manifest."""
    if config is None:
        cfg = MLPConfig()
    elif isinstance(config, dict):
        cfg = MLPConfig.from_dict(config)
    else:
        cfg = config
    cfg.validate()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent.parent.parent
    src_rtl_dir = repo_root / "rtl"
    if not src_rtl_dir.exists():
        src_rtl_dir = Path(__file__).resolve().parent / "rtl"

    if not src_rtl_dir.exists():
        raise FileNotFoundError(f"RTL sources directory not found at {src_rtl_dir}")

    copied_files: list[dict[str, str]] = []
    file_names = [
        "ft_pkg.vh",
        "ft_lfsr.v",
        "ft_stoch_round.v",
        "ft_fx_mac.v",
        "ft_dense_fwd.v",
        "ft_relu.v",
        "ft_loss_grad.v",
        "ft_dense_bwd.v",
        "ft_relu_grad.v",
        "ft_pow2_scale.v",
        "ft_momentum.v",
        "ft_sgd_update.v",
        "ft_precision_ctl.v",
        "ft_replay_buf.v",
        "ft_task_gate.v",
        "ft_train_ctrl.v",
        "ft_mlp_trainer.v",
    ]

    for fname in file_names:
        src_f = src_rtl_dir / fname
        if src_f.exists():
            dst_f = out_path / fname
            dst_f.write_text(src_f.read_text(encoding="utf-8"), encoding="utf-8")
            h = hashlib.sha256(dst_f.read_bytes()).hexdigest()
            copied_files.append({"name": fname, "sha256": h, "path": str(dst_f)})

    round_val = 1 if cfg.rounding == "stochastic" else (0 if cfg.rounding == "nearest" else 2)
    param_defaults = {
        "NUM_LAYERS": cfg.num_layers,
        "IN_DIM": cfg.in_dim,
        "HIDDEN_DIM": cfg.hidden_dim,
        "OUT_DIM": cfg.out_dim,
        "P": cfg.p_lanes,
        "BATCH_SIZE": cfg.batch_size,
        "ACT_WIDTH": cfg.act_width,
        "ACT_FRAC": cfg.act_frac,
        "WEIGHT_WIDTH": cfg.weight_width,
        "WEIGHT_FRAC": cfg.weight_frac,
        "GRAD_WIDTH": cfg.grad_width,
        "GRAD_FRAC": cfg.grad_frac,
        "ACC_WIDTH": cfg.acc_width,
        "ACC_FRAC_FWD": cfg.acc_frac_fwd,
        "ACC_FRAC_BWD": cfg.acc_frac_bwd,
        "OPT_STATE_WIDTH": cfg.opt_state_width,
        "OPT_STATE_FRAC": cfg.opt_state_frac,
        "LOSS_WIDTH": cfg.loss_width,
        "LOSS_FRAC": cfg.loss_frac,
        "USE_BIAS": int(cfg.use_bias),
        "SCALE_2X": int(cfg.scale_2x),
        "LR_SHIFT": cfg.lr_shift,
        "MOMENTUM_SHIFT": cfg.momentum_shift,
        "ROUND_MODE": round_val,
        "SATURATE": int(cfg.saturation),
        "ADAPT_ENABLE": int(cfg.adapt_enable),
        "REPLAY_DEPTH": cfg.replay_depth,
        "SAMPLE_WIDTH": cfg.sample_width,
        "LFSR_WIDTH": cfg.lfsr_width,
        "SEED": cfg.seed,
    }

    # Emit a reproducible, configuration-bound FuseSoC core alongside RTL sources.
    core_lines = [
        "CAPI=2:",
        "# SPDX-License-Identifier: CERN-OHL-P-2.0",
        "name: fpgatrain:lib:ft_cores:0.1.0",
        (
            "description: Reproducible configuration-bound Verilog-2001 RTL bundle "
            "generated by fpgatrain."
        ),
        "",
        "filesets:",
        "  rtl:",
        "    files:",
    ]
    for fn in file_names:
        if fn.endswith(".vh"):
            core_lines.append(f"      - {fn}: {{ is_include_file: true }}")
        else:
            core_lines.append(f"      - {fn}")
    core_lines.extend(
        [
            "    file_type: verilogSource",
            "",
            "parameters:",
        ]
    )
    for pname, pval in param_defaults.items():
        core_lines.extend(
            [
                f"  {pname}:",
                "    datatype: int",
                f"    default: {pval}",
                "    paramtype: vlogparam",
            ]
        )
    core_lines.extend(
        [
            "",
            "targets:",
            "  default:",
            "    filesets: [rtl]",
            "    toplevel: ft_mlp_trainer",
            "    parameters:",
        ]
    )
    for pname in param_defaults:
        core_lines.append(f"      - {pname}")
    core_lines.extend(
        [
            "  lint:",
            "    default_tool: verilator",
            "    filesets: [rtl]",
            "    toplevel: ft_mlp_trainer",
            "    tools:",
            "      verilator:",
            "        mode: lint-only",
            "        verilator_options: [-Wall, -Wno-DECLFILENAME]",
            "  sim:",
            "    default_tool: verilator",
            "    filesets: [rtl]",
            "    toplevel: ft_mlp_trainer",
            "    parameters:",
        ]
    )
    for pname in param_defaults:
        core_lines.append(f"      - {pname}")
    core_path = out_path / "fpgatrain.core"
    core_path.write_text("\n".join(core_lines) + "\n", encoding="utf-8")
    copied_files.append(
        {
            "name": "fpgatrain.core",
            "sha256": hashlib.sha256(core_path.read_bytes()).hexdigest(),
            "path": str(core_path),
        }
    )

    manifest = {
        "top_module": "ft_mlp_trainer",
        "version": __version__,
        "parameters": param_defaults,
        "files": copied_files,
    }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "status": "SUCCESS",
        "output_dir": str(out_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "files": [f["name"] for f in copied_files],
    }


def run_simulation(
    config: MLPConfig | dict[str, Any] | None = None,
    top: str = "ft_mlp_trainer",
    test_module: str | None = None,
    vec_count: int = 1,
    sim: str = "verilator",
    build_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute cocotb RTL simulation under Verilator."""
    if config is None:
        cfg = MLPConfig()
    elif isinstance(config, dict):
        cfg = MLPConfig.from_dict(config)
    else:
        cfg = config
    cfg.validate()

    import shutil

    if sim == "verilator" and not shutil.which("verilator"):
        raise RuntimeError("Verilator executable 'verilator' not found on PATH.")

    repo_root = Path(__file__).resolve().parent.parent.parent
    if test_module is None:
        test_module = f"test_{top}"

    round_val = 1 if cfg.rounding == "stochastic" else (0 if cfg.rounding == "nearest" else 2)
    params = {
        "NUM_LAYERS": cfg.num_layers,
        "IN_DIM": cfg.in_dim,
        "HIDDEN_DIM": cfg.hidden_dim,
        "OUT_DIM": cfg.out_dim,
        "P": cfg.p_lanes,
        "BATCH_SIZE": cfg.batch_size,
        "ACT_WIDTH": cfg.act_width,
        "ACT_FRAC": cfg.act_frac,
        "WEIGHT_WIDTH": cfg.weight_width,
        "WEIGHT_FRAC": cfg.weight_frac,
        "GRAD_WIDTH": cfg.grad_width,
        "GRAD_FRAC": cfg.grad_frac,
        "ACC_WIDTH": cfg.acc_width,
        "ACC_FRAC_FWD": cfg.acc_frac_fwd,
        "ACC_FRAC_BWD": cfg.acc_frac_bwd,
        "OPT_STATE_WIDTH": cfg.opt_state_width,
        "OPT_STATE_FRAC": cfg.opt_state_frac,
        "LOSS_WIDTH": cfg.loss_width,
        "LOSS_FRAC": cfg.loss_frac,
        "USE_BIAS": int(cfg.use_bias),
        "SCALE_2X": int(cfg.scale_2x),
        "LR_SHIFT": cfg.lr_shift,
        "MOMENTUM_SHIFT": cfg.momentum_shift,
        "ROUND_MODE": round_val,
        "SATURATE": int(cfg.saturation),
        "ADAPT_ENABLE": int(cfg.adapt_enable),
        "REPLAY_DEPTH": cfg.replay_depth,
        "SAMPLE_WIDTH": cfg.sample_width,
        "LFSR_WIDTH": cfg.lfsr_width,
        "SEED": cfg.seed,
    }

    sources = [
        repo_root / "rtl" / "ft_lfsr.v",
        repo_root / "rtl" / "ft_stoch_round.v",
        repo_root / "rtl" / "ft_fx_mac.v",
        repo_root / "rtl" / "ft_dense_fwd.v",
        repo_root / "rtl" / "ft_relu.v",
        repo_root / "rtl" / "ft_loss_grad.v",
        repo_root / "rtl" / "ft_dense_bwd.v",
        repo_root / "rtl" / "ft_relu_grad.v",
        repo_root / "rtl" / "ft_pow2_scale.v",
        repo_root / "rtl" / "ft_momentum.v",
        repo_root / "rtl" / "ft_sgd_update.v",
        repo_root / "rtl" / "ft_precision_ctl.v",
        repo_root / "rtl" / "ft_replay_buf.v",
        repo_root / "rtl" / "ft_task_gate.v",
        repo_root / "rtl" / "ft_train_ctrl.v",
        repo_root / "rtl" / "ft_mlp_trainer.v",
    ]
    bdir = Path(build_dir or repo_root / "sim_build" / f"{top}_sim")

    import importlib

    run_cocotb_mod = importlib.import_module("scripts.run_cocotb")
    run_cocotb_mod._run_suite(
        sim=sim,
        toplevel=top,
        sources=sources,
        test_module=test_module,
        build_dir=bdir,
        params=params,
        vec_count=vec_count,
    )

    return {
        "status": "PASS",
        "top": top,
        "test_module": test_module,
        "vec_count": vec_count,
        "sim": sim,
        "parameters": params,
    }

