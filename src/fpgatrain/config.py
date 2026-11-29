# SPDX-License-Identifier: Apache-2.0
"""YAML configuration loading and validation for FPGATrain."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fpgatrain.quant.fixed_point import FixedPointConfig


@dataclass(frozen=True)
class TrainConfig:
    """Full experiment configuration loaded from YAML."""

    layers: list[int]
    activation: str
    loss: str
    optimizer: str
    fixed_point: FixedPointConfig
    lr_shift: int = -8
    momentum_shift: int | None = None
    grad_clip: int | None = None
    target_shift: int = 0
    batch_size: int = 1
    steps: int = 1000
    seed: int = 20261128
    dataset: str = "mnist"


def load_config(path: str | Path) -> TrainConfig:
    """Load and validate a ``TrainConfig`` from a YAML file."""
    cfg_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    fp_raw = raw["fixed_point"]
    fp = FixedPointConfig(
        act_width=int(fp_raw["act_width"]),
        act_frac=int(fp_raw["act_frac"]),
        weight_width=int(fp_raw["weight_width"]),
        weight_frac=int(fp_raw["weight_frac"]),
        grad_width=int(fp_raw["grad_width"]),
        grad_frac=int(fp_raw["grad_frac"]),
        accum_width=int(fp_raw["accum_width"]),
        accum_frac=int(fp_raw["accum_frac"]),
        optimizer_state_width=int(fp_raw["optimizer_state_width"]),
        optimizer_state_frac=int(fp_raw["optimizer_state_frac"]),
        rounding=fp_raw["rounding"],
        saturation=bool(fp_raw["saturation"]),
        stochastic_seed=int(fp_raw["stochastic_seed"]),
        stochastic_lfsr_width=int(fp_raw["stochastic_lfsr_width"]),
    )
    train_raw = raw.get("training", {})
    model_raw = raw.get("model", {})
    return TrainConfig(
        layers=[int(x) for x in model_raw.get("layers", [784, 64, 10])],
        activation=str(model_raw.get("activation", "relu")),
        loss=str(model_raw.get("loss", "mse")),
        optimizer=str(model_raw.get("optimizer", "sgd")),
        fixed_point=fp,
        lr_shift=int(train_raw.get("lr_shift", -8)),
        momentum_shift=(
            int(train_raw["momentum_shift"])
            if train_raw.get("momentum_shift") is not None
            else None
        ),
        grad_clip=(
            int(train_raw["grad_clip"]) if train_raw.get("grad_clip") is not None else None
        ),
        target_shift=int(train_raw.get("target_shift", 0)),
        batch_size=int(train_raw.get("batch_size", 1)),
        steps=int(train_raw.get("steps", 1000)),
        seed=int(train_raw.get("seed", 20261128)),
        dataset=str(train_raw.get("dataset", "mnist")),
    )
