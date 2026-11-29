# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_momentum.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import momentum_step_rtl


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.momentum_in.value = 0
    dut.grad_in.value = 0
    dut.freeze.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_momentum(
    dut,
    *,
    m: int,
    g: int,
    freeze: int,
    m_width: int,
    g_width: int,
    prng: LfsrPrng | None,
    stall_out: int = 0,
) -> tuple[int, int, int]:
    dut.in_valid.value = 1
    dut.momentum_in.value = _to_unsigned(m, m_width)
    dut.grad_in.value = _to_unsigned(g, g_width)
    dut.freeze.value = freeze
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
    dut.freeze.value = 0
    rem = stall_out
    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        dut.out_ready.value = 0 if rem > 0 else 1
        await ReadOnly()
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        ov = int(dut.out_valid.value) == 1
        if ov and rem == 0:
            m_out = _to_signed(int(dut.momentum_out.value), m_width)
            sat_f = int(dut.sat_flag.value)
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            return m_out, sat_f, words
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if ov and rem > 0:
            rem -= 1


@cocotb.test()
async def test_momentum_directed_and_random(dut) -> None:
    """Verify momentum decay+grad scaling, freeze, 2-word LFSR sequence, and 10k vecs."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    mw = int(dut.OPT_STATE_WIDTH.value)
    mf = int(dut.OPT_STATE_FRAC.value)
    gw = int(dut.GRAD_WIDTH.value)
    gf = int(dut.GRAD_FRAC.value)
    lr_shift = _to_signed(int(dut.LR_SHIFT.value), 32)
    mom_shift = int(dut.MOMENTUM_SHIFT.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    lo_m, hi_m = -(1 << (mw - 1)), (1 << (mw - 1)) - 1
    lo_g, hi_g = -(1 << (gw - 1)), (1 << (gw - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    directed = [
        (0, 0, False),
        (hi_m, hi_g, False),
        (lo_m, lo_g, False),
        (hi_m, lo_g, False),
        (12345, hi_g, True),
        (-12345, -500, False),
    ]
    for idx, (m, g, frz) in enumerate(directed):
        before = p_ref.words_consumed
        exp_m_out, exp_sat = momentum_step_rtl(
            m,
            g,
            opt_state_width=mw,
            opt_state_frac=mf,
            grad_frac=gf,
            lr_shift=lr_shift,
            momentum_shift=mom_shift,
            freeze=frz,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        exp_words = p_ref.words_consumed - before
        got_m_out, got_sat, got_words = await _push_momentum(
            dut,
            m=m,
            g=g,
            freeze=int(frz),
            m_width=mw,
            g_width=gw,
            prng=p_rtl,
            stall_out=2 if idx % 2 == 1 else 0,
        )
        assert got_m_out == exp_m_out and got_sat == int(exp_sat) and got_words == exp_words
        if frz:
            assert got_m_out == m and got_sat == 0 and got_words == 0

    # Reset during flight
    dut.in_valid.value = 1
    dut.momentum_in.value = _to_unsigned(100, mw)
    dut.grad_in.value = _to_unsigned(50, gw)
    dut.freeze.value = 0
    await RisingEdge(dut.clk)
    dut.in_valid.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.out_valid.value) == 0
    await Timer(1, unit="ns")

    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + mw * 19 + mom_shift * 7 + lr_shift * 3 + rnd_mode)
    for i in range(n_rand):
        m = rng.randint(lo_m, hi_m)
        g = rng.randint(lo_g, hi_g)
        frz = (i % 19 == 0)
        before = p_ref.words_consumed
        exp_m_out, exp_sat = momentum_step_rtl(
            m,
            g,
            opt_state_width=mw,
            opt_state_frac=mf,
            grad_frac=gf,
            lr_shift=lr_shift,
            momentum_shift=mom_shift,
            freeze=frz,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        exp_words = p_ref.words_consumed - before
        got_m_out, got_sat, got_words = await _push_momentum(
            dut,
            m=m,
            g=g,
            freeze=int(frz),
            m_width=mw,
            g_width=gw,
            prng=p_rtl,
            stall_out=1 if (i % 13 == 0) else 0,
        )
        assert got_m_out == exp_m_out and got_sat == int(exp_sat) and got_words == exp_words
