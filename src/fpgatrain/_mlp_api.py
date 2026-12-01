# SPDX-License-Identifier: Apache-2.0
"""Phase 3 public MLPConfig, TrainResult, RTL generation, and simulation API."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from fpgatrain._version import __version__
from fpgatrain.quant.fixed_point import FixedPointConfig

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

