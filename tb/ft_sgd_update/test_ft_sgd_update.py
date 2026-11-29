# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_sgd_update.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import momentum_weight_update_rtl, sgd_step_rtl


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.weight_in.value = 0
    dut.grad_in.value = 0
    dut.momentum_in.value = 0
    dut.freeze.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_sgd(
    dut,
    *,
    w: int,
    g: int,
    m: int,
    freeze: int,
    w_width: int,
    g_width: int,
    m_width: int,
    prng: LfsrPrng | None,
    stall_out: int = 0,
) -> tuple[int, int, int]:
    dut.in_valid.value = 1
    dut.weight_in.value = _to_unsigned(w, w_width)
    dut.grad_in.value = _to_unsigned(g, g_width)
    dut.momentum_in.value = _to_unsigned(m, m_width)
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
            w_out = _to_signed(int(dut.weight_out.value), w_width)
            sat_f = int(dut.sat_flag.value)
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            return w_out, sat_f, words
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if ov and rem > 0:
            rem -= 1


@cocotb.test()
async def test_sgd_update_directed_and_random(dut) -> None:
    """Verify plain SGD and momentum-aware weight updates, freeze, LFSR counts, and 10k vecs."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    ww = int(dut.WEIGHT_WIDTH.value)
    wf = int(dut.WEIGHT_FRAC.value)
    gw = int(dut.GRAD_WIDTH.value)
    gf = int(dut.GRAD_FRAC.value)
    mw = int(dut.OPT_STATE_WIDTH.value)
    mf = int(dut.OPT_STATE_FRAC.value)
    lr_shift = _to_signed(int(dut.LR_SHIFT.value), 32)
    use_mom = bool(int(dut.USE_MOMENTUM.value))
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    lo_w, hi_w = -(1 << (ww - 1)), (1 << (ww - 1)) - 1
    lo_g, hi_g = -(1 << (gw - 1)), (1 << (gw - 1)) - 1
    lo_m, hi_m = -(1 << (mw - 1)), (1 << (mw - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    def _ref(w: int, g: int, m: int, frz: bool) -> tuple[int, bool, int]:
        before = p_ref.words_consumed
        if use_mom:
            wo, so = momentum_weight_update_rtl(
                w,
                m,
                weight_width=ww,
                weight_frac=wf,
                opt_state_frac=mf,
                freeze=frz,
                rounding=rnd_str,
                saturation=sat_mode,
                prng=p_ref,
            )
        else:
            wo, so = sgd_step_rtl(
                w,
                g,
                weight_width=ww,
                weight_frac=wf,
                grad_frac=gf,
                lr_shift=lr_shift,
                freeze=frz,
                rounding=rnd_str,
                saturation=sat_mode,
                prng=p_ref,
            )
        return wo, so, p_ref.words_consumed - before

    # Directed cases: zero grad, +/- grad, min/max weights, freeze=1 (0 LFSR words), backpressure
    directed = [
        (0, 0, 0, False),
        (hi_w, lo_g, lo_m, False),
        (lo_w, hi_g, hi_m, False),
        (1234, hi_g, hi_m, True),
        (-1234, lo_g, lo_m, False),
    ]
    for idx, (w, g, m, frz) in enumerate(directed):
        exp_w_out, exp_sat, exp_words = _ref(w, g, m, frz)
        got_w_out, got_sat, got_words = await _push_sgd(
            dut,
            w=w,
            g=g,
            m=m,
            freeze=int(frz),
            w_width=ww,
            g_width=gw,
            m_width=mw,
            prng=p_rtl,
            stall_out=2 if idx % 2 == 1 else 0,
        )
        assert got_w_out == exp_w_out and got_sat == int(exp_sat) and got_words == exp_words
        if frz:
            assert got_w_out == w and got_sat == 0 and got_words == 0

    # Reset during flight
    dut.in_valid.value = 1
    dut.weight_in.value = _to_unsigned(100, ww)
    dut.grad_in.value = _to_unsigned(50, gw)
    dut.momentum_in.value = _to_unsigned(50, mw)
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
    rng = random.Random(20261129 + ww * 17 + lr_shift * 5 + int(use_mom) + rnd_mode)
    for i in range(n_rand):
        w = rng.randint(lo_w, hi_w)
        g = rng.randint(lo_g, hi_g)
        m = rng.randint(lo_m, hi_m)
        frz = (i % 19 == 0)
        exp_w_out, exp_sat, exp_words = _ref(w, g, m, frz)
        got_w_out, got_sat, got_words = await _push_sgd(
            dut,
            w=w,
            g=g,
            m=m,
            freeze=int(frz),
            w_width=ww,
            g_width=gw,
            m_width=mw,
            prng=p_rtl,
            stall_out=1 if (i % 13 == 0) else 0,
        )
        assert got_w_out == exp_w_out and got_sat == int(exp_sat) and got_words == exp_words
