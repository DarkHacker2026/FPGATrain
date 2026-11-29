# SPDX-License-Identifier: Apache-2.0
"""Fixed-point MSE loss/gradient (exact) and LUT Softmax-CE gradient (approximate)."""

from __future__ import annotations

import math

from fpgatrain.quant.fixed_point import (
    FixedPointConfig,
    accumulate,
    max_int,
    requantize,
    saturate_or_wrap,
)
from fpgatrain.quant.rounding import require_int
from fpgatrain.quant.stochastic import LfsrPrng

# 256-entry integer exp(-d) LUT for d in [0, 8) scaled to Q0.16 unsigned (0..65535).
# Used ONLY by softmax_cross_entropy_grad, which is explicitly labeled APPROXIMATE_LUT.
_EXP_LUT_SIZE = 256
_EXP_LUT_MAX_D = 8.0
_EXP_LUT_FRAC = 16
_EXP_LUT: tuple[int, ...] = tuple(
    int(round(math.exp(-(_EXP_LUT_MAX_D * idx / _EXP_LUT_SIZE)) * (1 << _EXP_LUT_FRAC)))
    for idx in range(_EXP_LUT_SIZE + 1)
)


def mse_target_positive(act_width: int, act_frac: int, target_shift: int = 0) -> int:
    """Positive one-hot MSE target in ``(act_width, act_frac)``."""
    shift = act_frac + target_shift
    raw = (1 << shift) if shift >= 0 else 0
    return min(raw, max_int(act_width))


def mse_loss(
    preds: list[int],
    label: int,
    config: FixedPointConfig,
    *,
    prng: LfsrPrng | None = None,
    target_shift: int = 0,
) -> tuple[int, int]:
    """Compute fixed-point MSE sum ``sum_k (pred_k - target_k)^2`` in ``accum_width``.

    Targets are one-hot vectors quantized to ``(act_width, act_frac)`` with
    ``target_pos = min(1 << (act_frac + target_shift), max_int(act_width))`` and ``target_neg = 0``.
    """
    pos_target = mse_target_positive(config.act_width, config.act_frac, target_shift=target_shift)
    acc = 0
    sat_count = 0
    sq_frac = 2 * config.act_frac

    for k, pred in enumerate(preds):
        p = require_int(pred, "pred")
        t = pos_target if k == label else 0
        diff = p - t
        sq = diff * diff
        term, sat_t = requantize(
            sq,
            sq_frac,
            config.accum_width,
            config.accum_frac,
            rounding=config.rounding,
            saturation=config.saturation,
            prng=prng,
            return_sat=True,
        )
        if sat_t:
            sat_count += 1
        acc, sat_a = accumulate(
            acc,
            term,
            config.accum_width,
            saturation=config.saturation,
            return_sat=True,
        )
        if sat_a:
            sat_count += 1

    return acc, sat_count


def mse_loss_grad(
    preds: list[int],
    label: int,
    config: FixedPointConfig,
    *,
    prng: LfsrPrng | None = None,
    target_shift: int = 0,
) -> tuple[list[int], int]:
    """Compute bit-exact integer MSE gradient ``(pred_k - target_k)`` in gradient format."""
    pos_target = mse_target_positive(config.act_width, config.act_frac, target_shift=target_shift)
    grads: list[int] = []
    sat_count = 0

    for k, pred in enumerate(preds):
        p = require_int(pred, "pred")
        t = pos_target if k == label else 0
        diff = p - t
        g, sat = requantize(
            diff,
            config.act_frac,
            config.grad_width,
            config.grad_frac,
            rounding=config.rounding,
            saturation=config.saturation,
            prng=prng,
            return_sat=True,
        )
        if sat:
            sat_count += 1
        grads.append(g)

    return grads, sat_count


def softmax_cross_entropy_grad(
    logits: list[int],
    label: int,
    config: FixedPointConfig,
    *,
    prng: LfsrPrng | None = None,
) -> tuple[list[int], int, str]:
    """APPROXIMATE_LUT integer Softmax cross-entropy gradient ``p_k - one_hot_k``.

    Uses a 256-entry LUT for exp(-d) on d = (max_logit - logit_k) in [0, 8).
    Maximum probability error vs exact exp is bounded by LUT quantization + 1/256 grid (< 0.015).
    Returns ``(grads, sat_count, "APPROXIMATE_LUT")``.
    """
    if not logits:
        raise ValueError("logits must be non-empty")
    int_logits = [require_int(v, "logit") for v in logits]
    m_val = max(int_logits)

    # Map d = m_val - logit_k (in act_frac) to LUT index in [0, 256]:
    # index = round(d * (256 / (8 * 2^act_frac))) = (d * 32) >> act_frac.
    exp_vals: list[int] = []
    for v in int_logits:
        d = m_val - v
        idx = (d << 5) >> config.act_frac
        if idx >= _EXP_LUT_SIZE:
            exp_vals.append(0)
        else:
            exp_vals.append(_EXP_LUT[idx])

    denom = sum(exp_vals)
    if denom <= 0:
        denom = 1

    # Integer fixed-point probability in grad_frac: (exp_k << grad_frac) // denom
    grads: list[int] = []
    sat_count = 0
    one_q = 1 << config.grad_frac
    for k, e_val in enumerate(exp_vals):
        prob_q = (e_val << config.grad_frac) // denom
        target_q = one_q if k == label else 0
        g, sat = saturate_or_wrap(prob_q - target_q, config.grad_width, config.saturation)
        if sat:
            sat_count += 1
        grads.append(g)

    return grads, sat_count, "APPROXIMATE_LUT"
