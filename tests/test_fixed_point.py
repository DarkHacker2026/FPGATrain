# SPDX-License-Identifier: Apache-2.0
"""Tests for fixed-point arithmetic, rounding, saturation, and accumulation."""

from __future__ import annotations

import pytest

from fpgatrain.quant import (
    LfsrPrng,
    accumulate,
    multiply,
    quantize,
    requantize,
    round_shift,
)


def test_round_half_to_even_positive() -> None:
    # s=2 (divisor 4)
    assert round_shift(1, 2, "nearest") == 0   # 0.25 -> 0
    assert round_shift(3, 2, "nearest") == 1   # 0.75 -> 1
    assert round_shift(5, 2, "nearest") == 1   # 1.25 -> 1
    assert round_shift(7, 2, "nearest") == 2   # 1.75 -> 2


def test_round_half_to_even_negative() -> None:
    # s=2 (divisor 4)
    assert round_shift(-1, 2, "nearest") == 0   # -0.25 -> 0
    assert round_shift(-3, 2, "nearest") == -1  # -0.75 -> -1
    assert round_shift(-5, 2, "nearest") == -1  # -1.25 -> -1
    assert round_shift(-7, 2, "nearest") == -2  # -1.75 -> -2


def test_round_half_to_even_tie() -> None:
    # Exact 0.5 ties with s=2: round to even integer
    assert round_shift(2, 2, "nearest") == 0    # +0.5 -> 0 (even)
    assert round_shift(6, 2, "nearest") == 2    # +1.5 -> 2 (even)
    assert round_shift(10, 2, "nearest") == 2   # +2.5 -> 2 (even)
    assert round_shift(-2, 2, "nearest") == 0   # -0.5 -> 0 (even)
    assert round_shift(-6, 2, "nearest") == -2  # -1.5 -> -2 (even)
    assert round_shift(-10, 2, "nearest") == -2 # -2.5 -> -2 (even)


def test_saturation_after_rounding() -> None:
    # 8-bit signed max is 127. Value 127.75 (511 with s=2) rounds to 128 -> saturates to 127.
    out, sat = requantize(
        511,
        in_frac=2,
        out_width=8,
        out_frac=0,
        rounding="nearest",
        saturation=True,
        return_sat=True,
    )
    assert out == 127
    assert sat is True

    # Negative min is -128. Value -128.75 (-515 with s=2) rounds to -129 -> saturates to -128.
    out_n, sat_n = requantize(
        -515,
        in_frac=2,
        out_width=8,
        out_frac=0,
        rounding="nearest",
        saturation=True,
        return_sat=True,
    )
    assert out_n == -128
    assert sat_n is True


def test_wraparound_after_rounding() -> None:
    # Value 511 with s=2 rounds to 128 -> wraps in signed 8-bit to -128.
    out, sat = requantize(
        511,
        in_frac=2,
        out_width=8,
        out_frac=0,
        rounding="nearest",
        saturation=False,
        return_sat=True,
    )
    assert out == -128
    assert sat is True


def test_accumulate_saturates_each_add() -> None:
    # 4-bit signed range [-8, 7]. Adding +6 then +5 saturates to 7, then -4 -> 3 (not 7).
    acc, s1 = accumulate(6, 5, accum_width=4, saturation=True, return_sat=True)
    assert acc == 7
    assert s1 is True
    acc2, s2 = accumulate(acc, -4, accum_width=4, saturation=True, return_sat=True)
    assert acc2 == 3
    assert s2 is False


def test_accumulate_order_matters() -> None:
    # With saturation at each add on 4-bit [-8, 7]:
    # (6 + 5) - 4 = 7 - 4 = 3
    # (6 - 4) + 5 = 2 + 5 = 7
    a1 = accumulate(accumulate(6, 5, 4, saturation=True), -4, 4, saturation=True)
    a2 = accumulate(accumulate(6, -4, 4, saturation=True), 5, 4, saturation=True)
    assert a1 == 3
    assert a2 == 7
    assert a1 != a2


def test_quantize_rejects_float_by_default() -> None:
    with pytest.raises(TypeError):
        quantize(0.5, width=8, frac=4)
    assert quantize(0.5, width=8, frac=4, allow_float=True) == 8
    assert multiply(-16, 12) == -192


def test_nearest_consumes_no_lfsr() -> None:
    prng = LfsrPrng(width=16, seed=0xA5A5)
    before = prng.state
    assert round_shift(13, 2, "nearest", prng=prng) == 3
    assert prng.state == before
    assert prng.words_consumed == 0


def test_bypass_consumes_no_lfsr() -> None:
    prng = LfsrPrng(width=16, seed=0xA5A5)
    before = prng.state
    assert round_shift(-13, 2, "truncate", prng=prng) == -4
    assert prng.state == before
    assert prng.words_consumed == 0
