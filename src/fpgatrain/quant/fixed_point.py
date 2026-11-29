# SPDX-License-Identifier: Apache-2.0
"""Core fixed-point configuration, quantization, scaling, multiplication, and accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, overload

from fpgatrain.quant.rounding import (
    ROUND_NEAREST,
    ROUND_STOCHASTIC,
    normalize_round_mode,
    require_int,
    round_shift,
)
from fpgatrain.quant.stochastic import LFSR_TAPS, LfsrPrng


@dataclass(frozen=True)
class FixedPointConfig:
    """Explicit signed two's-complement fixed-point precision configuration."""

    act_width: int
    act_frac: int

    weight_width: int
    weight_frac: int

    grad_width: int
    grad_frac: int

    accum_width: int
    accum_frac: int

    optimizer_state_width: int
    optimizer_state_frac: int

    rounding: Literal["nearest", "stochastic", "truncate"]
    saturation: bool

    stochastic_seed: int
    stochastic_lfsr_width: int

    def __post_init__(self) -> None:
        for name in (
            "act_width",
            "weight_width",
            "grad_width",
            "accum_width",
            "optimizer_state_width",
        ):
            val = getattr(self, name)
            if val < 2:
                raise ValueError(f"{name} must be >= 2, got {val}")
        for name in (
            "act_frac",
            "weight_frac",
            "grad_frac",
            "accum_frac",
            "optimizer_state_frac",
        ):
            val = getattr(self, name)
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if self.rounding not in ("nearest", "stochastic", "truncate"):
            raise ValueError(f"Unsupported rounding {self.rounding!r}")
        if self.stochastic_lfsr_width not in LFSR_TAPS:
            raise ValueError(
                f"stochastic_lfsr_width must be in {sorted(LFSR_TAPS)}, "
                f"got {self.stochastic_lfsr_width}"
            )


def min_int(width: int) -> int:
    """Minimum representable signed two's-complement integer for ``width``."""
    return -(1 << (width - 1))


def max_int(width: int) -> int:
    """Maximum representable signed two's-complement integer for ``width``."""
    return (1 << (width - 1)) - 1


def saturate_or_wrap(value: int, width: int, saturation: bool) -> tuple[int, bool]:
    """Clamp ``value`` to signed ``width`` bits (if ``saturation``) or wrap two's-complement."""
    value = require_int(value, "value")
    if width < 2:
        raise ValueError(f"width must be >= 2, got {width}")
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    if lo <= value <= hi:
        return value, False
    if saturation:
        return (hi if value > hi else lo), True
    mod = 1 << width
    wrapped = ((value - lo) & (mod - 1)) + lo
    return wrapped, True


def quantize(
    value: int | float,
    width: int,
    frac: int,
    *,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
    allow_float: bool = False,
) -> int:
    """Quantize a scalar into signed fixed-point ``(width, frac)``.

    By default, ``float`` inputs are rejected with ``TypeError`` so accidental float
    leakage into integer datapaths fails loudly. Pass ``allow_float=True`` only at
    dataset or model-initialization boundaries.
    """
    if isinstance(value, bool):
        raise TypeError("quantize() does not accept bool")
    if isinstance(value, int):
        scaled = value << frac
        out, _ = saturate_or_wrap(scaled, width, saturation)
        return out

    if not allow_float:
        raise TypeError(
            "quantize() rejects float inputs by default; pass allow_float=True at boundaries"
        )

    # Convert exact IEEE-754 float to rational num/den * 2^frac for exact integer rounding.
    frac_val = Fraction(float(value)) * (1 << frac)
    num = frac_val.numerator
    den = frac_val.denominator
    mode_code = normalize_round_mode(rounding)
    q, rem = divmod(num, den)  # floor quotient, non-negative remainder in [0, den)

    if mode_code == ROUND_NEAREST:
        twice_rem = rem << 1
        if twice_rem < den:
            rounded = q
        elif twice_rem > den:
            rounded = q + 1
        else:
            rounded = q if (q & 1) == 0 else q + 1
    elif mode_code == ROUND_STOCHASTIC:
        if prng is None:
            raise ValueError("prng must be provided when rounding='stochastic'")
        # Compare u / 2^W < rem / den  <=>  u * den < rem * 2^W using exact integers.
        w_bits = max(prng.width, 16)
        u = prng.next_bits(w_bits)
        rounded = q + 1 if (u * den) < (rem << w_bits) else q
    else:
        rounded = q

    out, _ = saturate_or_wrap(rounded, width, saturation)
    return out


def dequantize(q: int, frac: int) -> float:
    """Convert signed fixed-point integer ``q`` with ``frac`` fractional bits to float."""
    q = require_int(q, "q")
    return float(q) / float(1 << frac)


@overload
def requantize(
    value: int,
    in_frac: int,
    out_width: int,
    out_frac: int,
    *,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
    return_sat: Literal[False] = False,
) -> int: ...


@overload
def requantize(
    value: int,
    in_frac: int,
    out_width: int,
    out_frac: int,
    *,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
    return_sat: Literal[True],
) -> tuple[int, bool]: ...


def requantize(
    value: int,
    in_frac: int,
    out_width: int,
    out_frac: int,
    *,
    rounding: str | int = "nearest",
    saturation: bool = True,
    prng: LfsrPrng | None = None,
    return_sat: bool = False,
) -> int | tuple[int, bool]:
    """Convert integer fixed-point value from ``in_frac`` to ``(out_width, out_frac)``.

    Rounding occurs before saturation/wraparound.
    """
    value = require_int(value, "value")
    shift = in_frac - out_frac
    rounded = round_shift(value, shift, mode=rounding, prng=prng)
    out, sat_flag = saturate_or_wrap(rounded, out_width, saturation)
    return (out, sat_flag) if return_sat else out


def multiply(a: int, b: int) -> int:
    """Exact signed integer multiplication (output width = a_width + b_width)."""
    return require_int(a, "a") * require_int(b, "b")


@overload
def accumulate(
    acc: int,
    term: int,
    accum_width: int,
    *,
    saturation: bool = True,
    return_sat: Literal[False] = False,
) -> int: ...


@overload
def accumulate(
    acc: int,
    term: int,
    accum_width: int,
    *,
    saturation: bool = True,
    return_sat: Literal[True],
) -> tuple[int, bool]: ...


def accumulate(
    acc: int,
    term: int,
    accum_width: int,
    *,
    saturation: bool = True,
    return_sat: bool = False,
) -> int | tuple[int, bool]:
    """Add ``term`` into ``acc`` and immediately apply ``accum_width`` saturation/wrap."""
    total = require_int(acc, "acc") + require_int(term, "term")
    out, sat_flag = saturate_or_wrap(total, accum_width, saturation)
    return (out, sat_flag) if return_sat else out
