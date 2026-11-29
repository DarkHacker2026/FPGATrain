# SPDX-License-Identifier: Apache-2.0
"""Loss classes wrapping integer fixed-point loss and gradient operators."""

from __future__ import annotations

from fpgatrain.quant.fixed_point import FixedPointConfig
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.loss import (
    mse_loss,
    mse_loss_grad,
    softmax_cross_entropy_grad,
)


class MSELoss:
    """Bit-exact fixed-point MSE loss for one-hot targets quantized to ``act`` format."""

    def __init__(self, config: FixedPointConfig, *, target_shift: int = 0) -> None:
        self.config = config
        self.target_shift = target_shift
        self.is_approximate = False

    def loss(
        self, preds: list[int], label: int, *, prng: LfsrPrng | None = None
    ) -> tuple[int, int]:
        return mse_loss(
            preds, label, self.config, prng=prng, target_shift=self.target_shift
        )

    def grad(
        self, preds: list[int], label: int, *, prng: LfsrPrng | None = None
    ) -> tuple[list[int], int]:
        return mse_loss_grad(
            preds, label, self.config, prng=prng, target_shift=self.target_shift
        )


class SoftmaxCrossEntropy:
    """APPROXIMATE_LUT fixed-point Softmax cross-entropy gradient."""

    def __init__(self, config: FixedPointConfig) -> None:
        self.config = config
        self.is_approximate = True
        self.label = "APPROXIMATE_LUT"

    def grad(
        self, logits: list[int], label: int, *, prng: LfsrPrng | None = None
    ) -> tuple[list[int], int, str]:
        return softmax_cross_entropy_grad(logits, label, self.config, prng=prng)
