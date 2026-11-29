# SPDX-License-Identifier: Apache-2.0
"""Fixed-point SGD and momentum optimizer wrappers."""

from __future__ import annotations

from fpgatrain.model.layers import Linear
from fpgatrain.quant.fixed_point import FixedPointConfig
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.update import sgd_momentum_update, sgd_update


class SGD:
    """Power-of-two shift SGD optimizer with optional shift-based momentum."""

    def __init__(
        self,
        *,
        lr_shift: int = -8,
        momentum_shift: int | None = None,
        grad_clip: int | None = None,
    ) -> None:
        if lr_shift > 0:
            raise ValueError(f"lr_shift should be <= 0 (power-of-two <= 1), got {lr_shift}")
        self.lr_shift = lr_shift
        self.momentum_shift = momentum_shift
        self.grad_clip = grad_clip

    def step_layer(
        self,
        layer: Linear,
        grad_w: list[list[int]],
        grad_b: list[int] | None = None,
        *,
        freeze: bool = False,
        prng: LfsrPrng | None = None,
    ) -> tuple[int, int, int]:
        """Update ``layer.weights`` (and ``layer.bias`` if enabled).

        Returns ``(sat_count, zero_updates, total_updates)``.
        """
        cfg: FixedPointConfig = layer.config
        if self.momentum_shift is None:
            new_w, sat_w, zero_w, tot_w = sgd_update(
                layer.weights,
                grad_w,
                lr_shift=self.lr_shift,
                config=cfg,
                freeze=freeze,
                prng=prng,
            )
            layer.weights = new_w
        else:
            new_w, new_v, sat_w, zero_w, tot_w = sgd_momentum_update(
                layer.weights,
                grad_w,
                layer.velocity,
                lr_shift=self.lr_shift,
                momentum_shift=self.momentum_shift,
                config=cfg,
                freeze=freeze,
                prng=prng,
            )
            layer.weights = new_w
            layer.velocity = new_v

        sat_total = sat_w
        zero_total = zero_w
        total_updates = tot_w

        if layer.use_bias and layer.bias is not None and grad_b is not None:
            if self.momentum_shift is None:
                new_b, sat_b, zero_b, tot_b = sgd_update(
                    [layer.bias],
                    [grad_b],
                    lr_shift=self.lr_shift,
                    config=cfg,
                    freeze=freeze,
                    prng=prng,
                )
                layer.bias = new_b[0]
            else:
                new_b, new_bv, sat_b, zero_b, tot_b = sgd_momentum_update(
                    [layer.bias],
                    [grad_b],
                    [layer.bias_velocity],
                    lr_shift=self.lr_shift,
                    momentum_shift=self.momentum_shift,
                    config=cfg,
                    freeze=freeze,
                    prng=prng,
                )
                layer.bias = new_b[0]
                layer.bias_velocity = new_bv[0]
            sat_total += sat_b
            zero_total += zero_b
            total_updates += tot_b

        return sat_total, zero_total, total_updates
