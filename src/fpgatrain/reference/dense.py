# SPDX-License-Identifier: Apache-2.0
"""Bit-exact dense forward reference in strict ascending row/column order."""

from __future__ import annotations

from fpgatrain.quant.fixed_point import FixedPointConfig, requantize, saturate_or_wrap
from fpgatrain.quant.rounding import ROUND_STOCHASTIC, normalize_round_mode, require_int
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.mac import dot_product


def dense_forward(
    inputs: list[int],
    weights: list[list[int]],
    bias: list[int] | None,
    config: FixedPointConfig,
    *,
    prng: LfsrPrng | None = None,
    rounding_override: str | None = None,
) -> tuple[list[int], int]:
    """Compute dense layer ``y = W x + b`` in integer fixed-point.

    ``weights`` has shape ``[out_dim][in_dim]`` in ``(weight_width, weight_frac)``.
    ``bias`` (if provided) is stored in ``(weight_width, weight_frac)`` and aligned
    to ``(accum_width, accum_frac)`` before accumulation.
    """
    out_dim = len(weights)
    if bias is not None and len(bias) != out_dim:
        raise ValueError(f"Bias length {len(bias)} != out_dim {out_dim}")

    for v in inputs:
        require_int(v, "input")

    rounding = rounding_override if rounding_override is not None else config.rounding
    prod_frac = config.act_frac + config.weight_frac
    shift = prod_frac - config.accum_frac
    consumes_prng = shift > 0 and normalize_round_mode(rounding) == ROUND_STOCHASTIC

    if consumes_prng or shift > 0:
        outputs: list[int] = []
        sat_total = 0
        for i in range(out_dim):
            init_acc = 0
            if bias is not None:
                init_acc, sat_b = requantize(
                    bias[i],
                    config.weight_frac,
                    config.accum_width,
                    config.accum_frac,
                    rounding=rounding,
                    saturation=config.saturation,
                    prng=prng,
                    return_sat=True,
                )
                if sat_b:
                    sat_total += 1
            acc, sat_mac = dot_product(
                inputs,
                weights[i],
                bias=init_acc,
                prod_frac=prod_frac,
                accum_width=config.accum_width,
                accum_frac=config.accum_frac,
                rounding=rounding,
                saturation=config.saturation,
                prng=prng,
            )
            sat_total += sat_mac
            out_val, sat_out = requantize(
                acc,
                config.accum_frac,
                config.act_width,
                config.act_frac,
                rounding=rounding,
                saturation=config.saturation,
                prng=prng,
                return_sat=True,
            )
            if sat_out:
                sat_total += 1
            outputs.append(out_val)
        return outputs, sat_total

    # Fast bit-exact pure-Python-int path when shift <= 0 (0 LFSR calls per MAC)
    lo = -(1 << (config.accum_width - 1))
    hi = (1 << (config.accum_width - 1)) - 1
    mod = 1 << config.accum_width
    left_shift = -shift
    sat_mode = config.saturation
    nz = [(j, a) for j, a in enumerate(inputs) if a != 0]

    outputs = []
    sat_total = 0
    for i in range(out_dim):
        w_row = weights[i]
        acc = 0
        if bias is not None:
            acc, sat_b = requantize(
                bias[i],
                config.weight_frac,
                config.accum_width,
                config.accum_frac,
                rounding=rounding,
                saturation=sat_mode,
                prng=prng,
                return_sat=True,
            )
            if sat_b:
                sat_total += 1
        else:
            acc, sat_0 = saturate_or_wrap(0, config.accum_width, sat_mode)
            if sat_0:
                sat_total += 1

        if left_shift == 0:
            if sat_mode:
                for j, a_val in nz:
                    w_val = w_row[j]
                    if w_val == 0:
                        continue
                    acc += a_val * w_val
                    if acc > hi:
                        acc = hi
                        sat_total += 1
                    elif acc < lo:
                        acc = lo
                        sat_total += 1
            else:
                for j, a_val in nz:
                    w_val = w_row[j]
                    if w_val == 0:
                        continue
                    acc += a_val * w_val
                    if acc > hi or acc < lo:
                        acc = ((acc - lo) & (mod - 1)) + lo
                        sat_total += 1
        else:
            for j, a_val in nz:
                w_val = w_row[j]
                if w_val == 0:
                    continue
                acc += (a_val * w_val) << left_shift
                if acc > hi or acc < lo:
                    sat_total += 1
                    if sat_mode:
                        acc = hi if acc > hi else lo
                    else:
                        acc = ((acc - lo) & (mod - 1)) + lo

        out_val, sat_out = requantize(
            acc,
            config.accum_frac,
            config.act_width,
            config.act_frac,
            rounding=rounding,
            saturation=sat_mode,
            prng=prng,
            return_sat=True,
        )
        if sat_out:
            sat_total += 1
        outputs.append(out_val)

    return outputs, sat_total
