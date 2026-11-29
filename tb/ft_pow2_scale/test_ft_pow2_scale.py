# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_pow2_scale.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import pow2_scale_rtl


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_scale(
    dut,
    *,
    x: int,
    in_width: int,
    out_width: int,
    prng: LfsrPrng | None,
    stall_out: int = 0,
) -> tuple[int, int, int]:
    dut.in_valid.value = 1
    dut.in_data.value = _to_unsigned(x, in_width)
    dut.out_ready.value = 0 if stall_out > 0 else 1
    words = 0

    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        await ReadOnly()
        hs = int(dut.in_valid.value) == 1 and int(dut.in_ready.value) == 1
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if hs:
            break

    dut.in_valid.value = 0
    rem = stall_out
    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        dut.out_ready.value = 0 if rem > 0 else 1
        await ReadOnly()
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        ov = int(dut.out_valid.value) == 1
        if ov and rem == 0:
            out_s = _to_signed(int(dut.out_data.value), out_width)
            sat_f = int(dut.sat_flag.value)
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            return out_s, sat_f, words
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if ov and rem > 0:
            rem -= 1


@cocotb.test()
async def test_pow2_scale_directed_and_random(dut) -> None:
    """Verify power-of-two scaling, rounding, saturation/wraparound, backpressure, and 10k vecs."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    iw = int(dut.IN_WIDTH.value)
    inf = int(dut.IN_FRAC.value)
    ow = int(dut.OUT_WIDTH.value)
    outf = int(dut.OUT_FRAC.value)
    s_shift = _to_signed(int(dut.SCALE_SHIFT.value), 32)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    lo_i, hi_i = -(1 << (iw - 1)), (1 << (iw - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    for idx, x in enumerate([0, 1, -1, lo_i, hi_i, lo_i // 2, hi_i // 2]):
        before = p_ref.words_consumed
        exp_y, exp_sat = pow2_scale_rtl(
            x,
            in_frac=inf,
            out_width=ow,
            out_frac=outf,
            scale_shift=s_shift,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        exp_w = p_ref.words_consumed - before
        got_y, got_sat, got_w = await _push_scale(
            dut, x=x, in_width=iw, out_width=ow, prng=p_rtl, stall_out=2 if idx % 2 == 1 else 0
        )
        assert got_y == exp_y and got_sat == int(exp_sat) and got_w == exp_w

    # Reset during flight
    dut.in_valid.value = 1
    dut.in_data.value = _to_unsigned(hi_i, iw)
    await RisingEdge(dut.clk)
    dut.in_valid.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.out_valid.value) == 0
    await Timer(1, unit="ns")

    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + iw * 13 + ow * 7 + s_shift * 3 + rnd_mode)
    for i in range(n_rand):
        x = rng.randint(lo_i, hi_i)
        before = p_ref.words_consumed
        exp_y, exp_sat = pow2_scale_rtl(
            x,
            in_frac=inf,
            out_width=ow,
            out_frac=outf,
            scale_shift=s_shift,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        exp_w = p_ref.words_consumed - before
        got_y, got_sat, got_w = await _push_scale(
            dut, x=x, in_width=iw, out_width=ow, prng=p_rtl, stall_out=1 if (i % 13 == 0) else 0
        )
        assert got_y == exp_y and got_sat == int(exp_sat) and got_w == exp_w
