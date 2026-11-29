# SPDX-License-Identifier: Apache-2.0
"""Bit-exact integer fixed-point MAC and deterministic ascending dot product."""

from __future__ import annotations

from fpgatrain.quant.fixed_point import accumulate, multiply, saturate_or_wrap
from fpgatrain.quant.rounding import (
    ROUND_STOCHASTIC,
    normalize_round_mode,
    require_int,
    round_shift,
)
from fpgatrain.quant.stochastic import LfsrPrng


def mac_step(
    acc: int,
    a: int,
    b: int,
    *,
    prod_frac: int,
    accum_width: int,
    accum_frac: int,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, bool]:
    """Perform one signed fixed-point multiply-accumulate step ``acc + a * b``."""
    prod = multiply(a, b)
    shift = prod_frac - accum_frac
    if shift == 0:
        term = prod
    elif shift < 0:
        term = prod << (-shift)
    else:
        term = round_shift(prod, shift, mode=rounding, prng=prng)
    return accumulate(acc, term, accum_width, saturation=saturation, return_sat=True)


def dot_product(
    vec_a: list[int],
    vec_b: list[int],
    *,
    bias: int = 0,
    prod_frac: int,
    accum_width: int,
    accum_frac: int,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
) -> tuple[int, int]:
    """Compute signed inner product in strict ascending index order ``0 .. N-1``."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector length mismatch: {len(vec_a)} != {len(vec_b)}")

    acc, sat0 = saturate_or_wrap(require_int(bias, "bias"), accum_width, saturation)
    sat_count = 1 if sat0 else 0
    shift = prod_frac - accum_frac
    consumes_prng = shift > 0 and normalize_round_mode(rounding) == ROUND_STOCHASTIC

    if not consumes_prng:
        # Skipping exact zero operands when shift <= 0 or non-stochastic is 100% bit-exact
        # because 0 * b == 0 and acc + 0 == acc (acc is already clamped/wrapped in accum_width).
        for a_val, b_val in zip(vec_a, vec_b, strict=True):
            if a_val == 0 or b_val == 0:
                continue
            acc, sat = mac_step(
                acc,
                a_val,
                b_val,
                prod_frac=prod_frac,
                accum_width=accum_width,
                accum_frac=accum_frac,
                rounding=rounding,
                saturation=saturation,
                prng=prng,
            )
            if sat:
                sat_count += 1
    else:
        for a_val, b_val in zip(vec_a, vec_b, strict=True):
            acc, sat = mac_step(
                acc,
                a_val,
                b_val,
                prod_frac=prod_frac,
                accum_width=accum_width,
                accum_frac=accum_frac,
                rounding=rounding,
                saturation=saturation,
                prng=prng,
            )
            if sat:
                sat_count += 1

    return acc, sat_count
