# SPDX-License-Identifier: Apache-2.0
"""Thin re-export wrapper for ``fpgatrain.api`` training functions."""

from fpgatrain.api import TrainingResult, simulate_training, train, train_step

__all__ = ["TrainingResult", "simulate_training", "train", "train_step"]
