# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_stoch_round.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from fpgatrain.quant import LfsrPrng, requantize


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.rng_valid.value = 0
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _run_vector(
    dut,
    *,
    in_val: int,
    in_width: int,
    out_width: int,
    prng: LfsrPrng | None,
    stall_in_cycles: int = 0,
    stall_out_cycles: int = 0,
    rng_stall: bool = False,
) -> tuple[int, int, int]:
    """Drive one transfer with optional input/output/RNG stalls; return (out_s, sat, words_used)."""
    words_used = 0
    for _ in range(stall_in_cycles):
        dut.in_valid.value = 0
        await RisingEdge(dut.clk)

    dut.in_valid.value = 1
    dut.in_data.value = _to_unsigned(in_val, in_width)
    dut.out_ready.value = 0 if stall_out_cycles > 0 else 1

    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        await ReadOnly()
        in_hs = int(dut.in_valid.value) == 1 and int(dut.in_ready.value) == 1
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words_used += 1
        if in_hs:
            break

    dut.in_valid.value = 0

    stall_rem = stall_out_cycles
    rng_toggle = 0
    while True:
        if rng_stall:
            rng_toggle ^= 1
            dut.rng_valid.value = rng_toggle
        else:
            dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        dut.out_ready.value = 0 if stall_rem > 0 else 1
        await ReadOnly()
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        out_v = int(dut.out_valid.value) == 1
        out_r = int(dut.out_ready.value) == 1
        if out_v and stall_rem == 0:
            out_s = _to_signed(int(dut.out_data.value), out_width)
            sat = int(dut.sat_flag.value)
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words_used += 1
            assert out_r == 1
            return out_s, sat, words_used
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words_used += 1
        if out_v and stall_rem > 0:
            stall_rem -= 1


@cocotb.test()
async def test_stoch_round_directed_and_random(dut) -> None:
    """Verify directed edge cases, multiword LFSR ordering, stalls, and 10k random vectors."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    in_w = int(dut.IN_WIDTH.value)
    out_w = int(dut.OUT_WIDTH.value)
    shift = int(dut.SHIFT.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    exp_words = ((shift + lfsr_w - 1) // lfsr_w) if (rnd_mode == 1 and shift > 0) else 0

    await _reset(dut)

    # Directed test 1: -13, SHIFT=2, u in {0,1,2,3} -> [-3,-3,-3,-4]
    if rnd_mode == 1 and shift == 2 and in_w >= 6 and out_w >= 4:
        outcomes = []
        for u_val in range(4):
            p = LfsrPrng(width=lfsr_w, seed=0x80 | u_val)
            out_s, _, w_used = await _run_vector(
                dut, in_val=-13, in_width=in_w, out_width=out_w, prng=p
            )
            assert w_used == 1
            outcomes.append(out_s)
        assert outcomes == [-3, -3, -3, -4], f"-13, s=2 failed: {outcomes}"

    # Directed test 2: Zero residual must still consume WORD_COUNT words in stochastic mode
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    zero_res_in = (-4) << shift if shift < in_w - 2 else 0
    out_s, sat, w_used = await _run_vector(
        dut,
        in_val=zero_res_in,
        in_width=in_w,
        out_width=out_w,
        prng=p_rtl,
        stall_in_cycles=2,
        stall_out_cycles=2,
    )
    exp_s, exp_sat = requantize(
        zero_res_in,
        in_frac=shift,
        out_width=out_w,
        out_frac=0,
        rounding=rnd_str,
        saturation=sat_mode,
        prng=p_ref,
        return_sat=True,
    )
    assert out_s == exp_s and sat == int(exp_sat)
    assert w_used == exp_words, f"Expected {exp_words} RNG words on r==0, got {w_used}"
    assert p_rtl.state == p_ref.state

    # Directed test 3: Half-to-even ties + saturation/wraparound boundaries
    directed_vals = [0, 1, -1, (1 << (in_w - 1)) - 1, -(1 << (in_w - 1))]
    if shift >= 2:
        half = 1 << (shift - 1)
        directed_vals.extend([half, -half, (1 << shift) + half, -((1 << shift) + half)])

    for x in directed_vals:
        out_s, sat, w_used = await _run_vector(
            dut,
            in_val=x,
            in_width=in_w,
            out_width=out_w,
            prng=p_rtl,
            stall_out_cycles=1,
            rng_stall=(exp_words > 1),
        )
        exp_s, exp_sat = requantize(
            x,
            in_frac=shift,
            out_width=out_w,
            out_frac=0,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
            return_sat=True,
        )
        assert out_s == exp_s and sat == int(exp_sat) and w_used == exp_words
        assert p_rtl.state == p_ref.state

    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + shift * 13 + rnd_mode * 7 + out_w)
    lo_in, hi_in = -(1 << (in_w - 1)), (1 << (in_w - 1)) - 1

    for idx in range(n_rand):
        x = rng.randint(lo_in, hi_in)
        stall_o = 1 if (idx % 19 == 0) else 0
        out_s, sat, w_used = await _run_vector(
            dut,
            in_val=x,
            in_width=in_w,
            out_width=out_w,
            prng=p_rtl,
            stall_out_cycles=stall_o,
        )
        exp_s, exp_sat = requantize(
            x,
            in_frac=shift,
            out_width=out_w,
            out_frac=0,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
            return_sat=True,
        )
        assert out_s == exp_s, f"idx={idx} x={x} got={out_s} exp={exp_s}"
        assert sat == int(exp_sat), f"idx={idx} sat mismatch"
        assert w_used == exp_words
        assert p_rtl.state == p_ref.state
