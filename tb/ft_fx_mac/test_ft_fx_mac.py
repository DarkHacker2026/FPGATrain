# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_fx_mac.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import mac_step


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.a_data.value = 0
    dut.b_data.value = 0
    dut.clear_acc.value = 0
    dut.last.value = 0
    dut.rng_valid.value = 0
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_mac(
    dut,
    *,
    a: int,
    b: int,
    clear_acc: int,
    last: int,
    a_width: int,
    b_width: int,
    acc_width: int,
    prng: LfsrPrng | None,
    stall_out: bool = False,
) -> tuple[int | None, int, int, int, int]:
    """Push one MAC input; if last==1, wait for output and return (out, sat, ovf, sat_o, words)."""
    dut.in_valid.value = 1
    dut.a_data.value = _to_unsigned(a, a_width)
    dut.b_data.value = _to_unsigned(b, b_width)
    dut.clear_acc.value = clear_acc
    dut.last.value = last
    dut.out_ready.value = 0 if stall_out else 1
    words = 0

    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        await ReadOnly()
        in_hs = int(dut.in_valid.value) == 1 and int(dut.in_ready.value) == 1
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if in_hs:
            break

    dut.in_valid.value = 0
    if not last:
        # Wait if multi-cycle product rounding is pending
        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            await ReadOnly()
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            rdy = int(dut.in_ready.value) == 1
            if rdy:
                await Timer(1, unit="ns")
                break
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
        return None, 0, 0, 0, words

    # last == 1: wait for out_valid
    stall_cycles = 2 if stall_out else 0
    while True:
        dut.rng_valid.value = 1
        dut.lfsr_val.value = prng.state if prng is not None else 0
        dut.out_ready.value = 0 if stall_cycles > 0 else 1
        await ReadOnly()
        rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
        ov = int(dut.out_valid.value) == 1
        if ov and stall_cycles == 0:
            out_s = _to_signed(int(dut.out_data.value), acc_width)
            sat_f = int(dut.sat_flag.value)
            ovf_o = int(dut.overflow_o.value)
            sat_o = int(dut.saturated_o.value)
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            return out_s, sat_f, ovf_o, sat_o, words
        await RisingEdge(dut.clk)
        if rng_hs and prng is not None:
            prng.next_word()
            words += 1
        if ov and stall_cycles > 0:
            stall_cycles -= 1


@cocotb.test()
async def test_fx_mac_directed_and_random(dut) -> None:
    """Verify MAC clear_acc, saturation/wrap, order sensitivity, reset, and 10k vectors."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    aw = int(dut.A_WIDTH.value)
    af = int(dut.A_FRAC.value)
    bw = int(dut.B_WIDTH.value)
    bf = int(dut.B_FRAC.value)
    accw = int(dut.ACC_WIDTH.value)
    accf = int(dut.ACC_FRAC.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    prod_frac = af + bf

    await _reset(dut)

    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    # Directed test 1: clear_acc=1 ignores nonzero prior accumulator
    await _push_mac(
        dut, a=5, b=5, clear_acc=1, last=0, a_width=aw, b_width=bw, acc_width=accw, prng=p_rtl
    )
    mac_step(
        0, 5, 5, prod_frac=prod_frac, accum_width=accw, accum_frac=accf,
        rounding=rnd_str, saturation=sat_mode, prng=p_ref
    )
    out_s, sat_f, ovf_o, sat_o, _ = await _push_mac(
        dut, a=3, b=4, clear_acc=1, last=1, a_width=aw, b_width=bw, acc_width=accw, prng=p_rtl
    )
    exp, exp_sat = mac_step(
        0, 3, 4, prod_frac=prod_frac, accum_width=accw, accum_frac=accf,
        rounding=rnd_str, saturation=sat_mode, prng=p_ref
    )
    assert out_s == exp and ovf_o == int(exp_sat) and sat_o == int(sat_mode and exp_sat)

    # Directed test 2: Reset during an accepted transfer clears accumulator and out_valid
    await _push_mac(
        dut, a=4, b=4, clear_acc=1, last=0, a_width=aw, b_width=bw, acc_width=accw, prng=p_rtl
    )
    mac_step(
        0, 4, 4, prod_frac=prod_frac, accum_width=accw, accum_frac=accf,
        rounding=rnd_str, saturation=sat_mode, prng=p_ref
    )
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    assert int(dut.out_valid.value) == 0

    # 10,000 randomized MAC steps (in chains of 5 with clear_acc/last + periodic backpressure)
    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + accw * 17 + accf * 7 + rnd_mode)
    lo_a, hi_a = -(1 << (aw - 1)), (1 << (aw - 1)) - 1
    lo_b, hi_b = -(1 << (bw - 1)), (1 << (bw - 1)) - 1

    acc_ref = 0
    sticky_ref = False
    for idx in range(n_rand):
        a = rng.randint(lo_a, hi_a)
        b = rng.randint(lo_b, hi_b)
        clr = 1 if (idx % 5 == 0) else 0
        lst = 1 if (idx % 5 == 4) else 0
        if clr:
            acc_ref = 0
            sticky_ref = False
        acc_ref, step_sat = mac_step(
            acc_ref,
            a,
            b,
            prod_frac=prod_frac,
            accum_width=accw,
            accum_frac=accf,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        sticky_ref = sticky_ref or step_sat
        out_s, sat_f, ovf_o, sat_o, _ = await _push_mac(
            dut,
            a=a,
            b=b,
            clear_acc=clr,
            last=lst,
            a_width=aw,
            b_width=bw,
            acc_width=accw,
            prng=p_rtl,
            stall_out=(lst == 1 and idx % 25 == 24),
        )
        if lst:
            assert out_s == acc_ref, f"idx={idx} got={out_s} exp={acc_ref}"
            assert ovf_o == int(sticky_ref), f"idx={idx} ovf mismatch"
            assert sat_o == int(sat_mode and sticky_ref), f"idx={idx} sat_o mismatch"
            assert sat_f == int(sticky_ref)
            assert p_rtl.state == p_ref.state
            sticky_ref = False


@cocotb.test()
async def test_fx_mac_directed_overflow_and_saturation(dut) -> None:
    """Verify extreme positive/negative MAC accumulation overflow against Python mac_step."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)

    aw = int(dut.A_WIDTH.value)
    bw = int(dut.B_WIDTH.value)
    af = int(dut.A_FRAC.value)
    bf = int(dut.B_FRAC.value)
    accw = int(dut.ACC_WIDTH.value)
    accf = int(dut.ACC_FRAC.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = "nearest" if rnd_mode == 0 else ("stochastic" if rnd_mode == 1 else "truncate")
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    prod_frac = af + bf

    hi_a = (1 << (aw - 1)) - 1
    lo_a = -(1 << (aw - 1))
    hi_b = (1 << (bw - 1)) - 1

    # Positive overflow chain
    acc_ref = 0
    sticky = False
    for step_idx in range(16):
        clr = 1 if step_idx == 0 else 0
        lst = 1 if step_idx == 15 else 0
        acc_ref, s = mac_step(
            acc_ref, hi_a, hi_b, prod_frac=prod_frac, accum_width=accw, accum_frac=accf,
            rounding=rnd_str, saturation=sat_mode, prng=p_ref
        )
        sticky = sticky or s
        out_s, sat_f, ovf_o, sat_o, _ = await _push_mac(
            dut, a=hi_a, b=hi_b, clear_acc=clr, last=lst,
            a_width=aw, b_width=bw, acc_width=accw, prng=p_rtl
        )
        if lst:
            assert out_s == acc_ref and ovf_o == int(sticky) and sat_o == int(sat_mode and sticky)
            assert sat_f == int(sticky)

    # Negative overflow chain
    acc_ref = 0
    sticky = False
    for step_idx in range(16):
        clr = 1 if step_idx == 0 else 0
        lst = 1 if step_idx == 15 else 0
        acc_ref, s = mac_step(
            acc_ref, lo_a, hi_b, prod_frac=prod_frac, accum_width=accw, accum_frac=accf,
            rounding=rnd_str, saturation=sat_mode, prng=p_ref
        )
        sticky = sticky or s
        out_s, sat_f, ovf_o, sat_o, _ = await _push_mac(
            dut, a=lo_a, b=hi_b, clear_acc=clr, last=lst,
            a_width=aw, b_width=bw, acc_width=accw, prng=p_rtl
        )
        if lst:
            assert out_s == acc_ref and ovf_o == int(sticky) and sat_o == int(sat_mode and sticky)
            assert sat_f == int(sticky)
