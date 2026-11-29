# SPDX-License-Identifier: Apache-2.0
"""Tests for multiword LFSR stochastic rounding and 100k exact integer oracle."""

from __future__ import annotations

import math

from fpgatrain.quant import LfsrPrng, RngStreams, requantize, round_shift
from fpgatrain.quant.stochastic import LFSR_TAPS


def _oracle_step_lfsr(state: int, width: int) -> tuple[int, int]:
    """Independent exact LFSR oracle matching GF(2) tap specification."""
    taps = [t - 1 for t in LFSR_TAPS[width] if t > 0]
    fb = 0
    for t in taps:
        fb ^= (state >> t) & 1
    next_state = ((state << 1) | fb) & ((1 << width) - 1)
    return state, next_state


def _oracle_stochastic_requantize(
    x: int,
    shift: int,
    out_width: int,
    saturation: bool,
    lfsr_state: int,
    lfsr_width: int,
) -> tuple[int, int, int]:
    """Independent exact integer oracle for multiword stochastic rounding + sat/wrap."""
    words_needed = math.ceil(shift / lfsr_width) if shift > 0 else 0
    u_concat = 0
    for idx in range(words_needed):
        word, lfsr_state = _oracle_step_lfsr(lfsr_state, lfsr_width)
        u_concat |= word << (idx * lfsr_width)

    if shift <= 0:
        rounded = x << (-shift)
    else:
        u = u_concat & ((1 << shift) - 1)
        q = x // (1 << shift)  # exact floor division toward -infinity
        r = x - q * (1 << shift)
        rounded = q + 1 if u < r else q

    lo = -(1 << (out_width - 1))
    hi = (1 << (out_width - 1)) - 1
    if saturation:
        out = hi if rounded > hi else (lo if rounded < lo else rounded)
    else:
        mod = 1 << out_width
        out = ((rounded - lo) % mod) + lo
    return out, lfsr_state, words_needed


def test_stochastic_negative_example() -> None:
    # Exact spec test: x = -13, s = 2 -> q = -4, r = 3
    # u=0 -> -3, u=1 -> -3, u=2 -> -3, u=3 -> -4
    outcomes: list[int] = []
    for target_u in range(4):
        prng = LfsrPrng(width=8, seed=0x80 | target_u)
        # Note: lowest 2 bits of initial state == target_u
        outcomes.append(round_shift(-13, 2, "stochastic", prng=prng))
    assert outcomes == [-3, -3, -3, -4]


def test_stochastic_zero_residual_consumes_lfsr() -> None:
    prng = LfsrPrng(width=16, seed=0xA5A5)
    # x = -16, s = 2 -> exact multiple (r == 0), yet must consume ceil(2/16) = 1 word
    res = round_shift(-16, 2, "stochastic", prng=prng)
    assert res == -4
    assert prng.words_consumed == 1
    assert prng.state != 0xA5A5


def test_stochastic_multiword_shift() -> None:
    # SHIFT=19 with LFSR_WIDTH=8 requires ceil(19/8) = 3 LFSR words per conversion.
    prng = LfsrPrng(width=8, seed=0x5A)
    oracle_state = 0x5A
    x = -(1 << 20) + 123456
    got = requantize(x, in_frac=19, out_width=10, out_frac=0, rounding="stochastic", prng=prng)
    expected, oracle_state, words = _oracle_stochastic_requantize(
        x, shift=19, out_width=10, saturation=True, lfsr_state=oracle_state, lfsr_width=8
    )
    assert words == 3
    assert prng.words_consumed == 3
    assert got == expected
    assert prng.state == oracle_state


def test_rng_stream_isolation() -> None:
    streams_a = RngStreams(root_seed=20261128, lfsr_width=16)
    streams_b = RngStreams(root_seed=20261128, lfsr_width=16)

    # Advance forward_layer_0 heavily in streams_a only
    fwd0_a = streams_a.get("forward_layer_0")
    for _ in range(500):
        fwd0_a.next_word()

    # optimizer_layer_0 must remain completely untouched and identical to streams_b
    opt0_a = streams_a.get("optimizer_layer_0")
    opt0_b = streams_b.get("optimizer_layer_0")
    assert [opt0_a.next_word() for _ in range(32)] == [opt0_b.next_word() for _ in range(32)]


def test_stochastic_100k_independent_integer_oracle() -> None:
    """Verify 100,000 narrowing conversions across 10 configs against independent oracle."""
    configs = [
        (8, 0xA5, 3, 8, True),
        (8, 0x3D, 9, 8, False),     # multiword: ceil(9/8) = 2
        (8, 0xFF, 17, 10, True),    # multiword: ceil(17/8) = 3
        (12, 0x5A3, 4, 8, True),
        (12, 0x91B, 14, 10, False), # multiword: ceil(14/12) = 2
        (16, 0xA5A5, 4, 8, True),
        (16, 0xBEEF, 8, 12, True),
        (16, 0x1234, 20, 10, True), # multiword: ceil(20/16) = 2
        (24, 0xABCDEF, 12, 12, False),
        (32, 0xCAFEBABE, 10, 16, True),
    ]
    assert len(configs) == 10
    ops_per_cfg = 10_000
    total_ops = 0
    mismatches = 0

    for lfsr_w, seed, shift, out_w, sat in configs:
        prng = LfsrPrng(width=lfsr_w, seed=seed)
        oracle_state = seed & ((1 << lfsr_w) - 1)
        for idx in range(ops_per_cfg):
            # Deterministic mixed positive, negative, zero-residual, and boundary inputs
            if idx % 17 == 0:
                x = (idx - 5000) << shift  # exact zero residual
            else:
                x = ((idx * 131071) ^ 0x55AA55) - (1 << (shift + out_w - 1))
            got = requantize(
                x,
                in_frac=shift,
                out_width=out_w,
                out_frac=0,
                rounding="stochastic",
                saturation=sat,
                prng=prng,
            )
            exp, oracle_state, _ = _oracle_stochastic_requantize(
                x,
                shift=shift,
                out_width=out_w,
                saturation=sat,
                lfsr_state=oracle_state,
                lfsr_width=lfsr_w,
            )
            if got != exp or prng.state != oracle_state:
                mismatches += 1
            total_ops += 1

    assert total_ops == 100_000
    assert mismatches == 0
