# SPDX-License-Identifier: Apache-2.0
"""Thin re-export wrapper for ``fpgatrain.model.losses``."""

from fpgatrain.model.losses import MSELoss, SoftmaxCrossEntropy

__all__ = ["MSELoss", "SoftmaxCrossEntropy"]
