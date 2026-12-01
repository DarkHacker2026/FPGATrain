# SPDX-License-Identifier: Apache-2.0
"""Public Python API facade re-exporting dataset, trainer, and MLP configuration APIs."""

from __future__ import annotations

from fpgatrain._dataset import load_mnist_splits, quantize_uint8_dataset
from fpgatrain._mlp_api import (
    MLP_CONFIG_JSON_SCHEMA,
    MLPConfig,
    TrainResult,
    evaluate_mlp,
    generate_rtl,
    run_simulation,
    train_mlp,
    validate_config_dict,
)
from fpgatrain._trainer_api import (
    PrecisionSearch,
    StepMetrics,
    SweepCandidate,
    TrainingResult,
    evaluate_model,
    simulate_training,
    train,
    train_step,
    verify_bit_exact,
)

__all__ = [
    "MLP_CONFIG_JSON_SCHEMA",
    "MLPConfig",
    "PrecisionSearch",
    "StepMetrics",
    "SweepCandidate",
    "TrainResult",
    "TrainingResult",
    "evaluate_mlp",
    "evaluate_model",
    "generate_rtl",
    "load_mnist_splits",
    "quantize_uint8_dataset",
    "run_simulation",
    "simulate_training",
    "train",
    "train_mlp",
    "train_step",
    "validate_config_dict",
    "verify_bit_exact",
]
