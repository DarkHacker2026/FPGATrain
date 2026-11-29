# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_dense_bwd.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import dense_backward_rtl


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.act_valid.value = 0
    dut.act_data.value = 0
    dut.grad_out_valid.value = 0
    dut.grad_out_data.value = 0
    dut.last_grad_out.value = 0
    dut.weight_grad_ready.value = 1
    dut.grad_in_ready.value = 1
    dut.w_wr_en.value = 0
    dut.w_wr_addr.value = 0
    dut.w_wr_data.value = 0
    dut.w_rd_en.value = 0
    dut.w_rd_addr.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _write_weights(
    dut,
    weights: list[list[int]],
    *,
    in_dim: int,
    out_dim: int,
    w_width: int,
    verify_readback: bool = False,
) -> None:
    for o in range(out_dim):
        for i in range(in_dim):
            dut.w_wr_en.value = 1
            dut.w_wr_addr.value = o * in_dim + i
            dut.w_wr_data.value = _to_unsigned(weights[o][i], w_width)
            await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0

    if verify_readback:
        for o in range(out_dim):
            for i in range(in_dim):
                addr = o * in_dim + i
                dut.w_rd_en.value = 1
                dut.w_rd_addr.value = addr
                await RisingEdge(dut.clk)
                dut.w_rd_en.value = 0
                await ReadOnly()
                got = _to_signed(int(dut.w_rd_data.value), w_width)
                assert got == weights[o][i], (
                    f"w_rd_data mismatch addr={addr}: got={got}, exp={weights[o][i]}"
                )
                await Timer(1, unit="ns")


async def _run_bwd_pass(
    dut,
    acts: list[int],
    gouts: list[int],
    *,
    in_dim: int,
    out_dim: int,
    act_width: int,
    gout_width: int,
    wg_width: int,
    gin_width: int,
    prng: LfsrPrng | None,
    stall_inputs: bool = False,
    stall_wg_cycles: int = 0,
    stall_gin_cycles: int = 0,
    test_busy_lock: bool = False,
) -> tuple[list[list[int]], list[int], int, int, int, int]:
    """Run backward pass; return (wg_matrix, gin_vec, wg_sat, gin_sat, sat, words)."""
    words = 0
    a_idx = 0
    g_idx = 0
    dut.weight_grad_ready.value = 1
    dut.grad_in_ready.value = 1

    # Stream act and grad_out (optionally staggered for backpressure test)
    while a_idx < in_dim or g_idx < out_dim:
        a_drive = 1 if (a_idx < in_dim and not (stall_inputs and g_idx == 0 and a_idx > 0)) else 0
        g_drive = (
            1
            if (g_idx < out_dim and not (stall_inputs and a_idx < in_dim and g_idx > 0))
            else 0
        )
        dut.act_valid.value = a_drive
        dut.act_data.value = _to_unsigned(acts[a_idx], act_width) if a_drive else 0
        dut.grad_out_valid.value = g_drive
        dut.grad_out_data.value = _to_unsigned(gouts[g_idx], gout_width) if g_drive else 0
        dut.last_grad_out.value = 1 if (g_drive and g_idx == out_dim - 1) else 0

        await ReadOnly()
        a_hs = int(dut.act_valid.value) == 1 and int(dut.act_ready.value) == 1
        g_hs = int(dut.grad_out_valid.value) == 1 and int(dut.grad_out_ready.value) == 1
        await RisingEdge(dut.clk)
        if a_hs:
            a_idx += 1
        if g_hs:
            g_idx += 1

    dut.act_valid.value = 0
    dut.grad_out_valid.value = 0
    dut.last_grad_out.value = 0

    # Stage 1: Collect OUT_DIM * IN_DIM weight gradients in row-major order
    wg_flat: list[int] = []
    did_busy_test = False
    while len(wg_flat) < out_dim * in_dim:
        rem = stall_wg_cycles if len(wg_flat) == 0 else 0
        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            dut.weight_grad_ready.value = 0 if rem > 0 else 1
            if test_busy_lock and not did_busy_test and int(dut.busy.value) == 1:
                dut.w_wr_en.value = 1
                dut.w_wr_addr.value = 0
                dut.w_wr_data.value = 0x55
                dut.w_rd_en.value = 1
                dut.w_rd_addr.value = 0
                did_busy_test = True
            else:
                dut.w_wr_en.value = 0
                dut.w_rd_en.value = 0

            await ReadOnly()
            if did_busy_test:
                assert int(dut.error_o.value) == 0, "error_o must remain 0 while busy==1"
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            wv = int(dut.weight_grad_valid.value) == 1
            if wv and rem == 0:
                wg_flat.append(_to_signed(int(dut.weight_grad_data.value), wg_width))
                await RisingEdge(dut.clk)
                dut.w_wr_en.value = 0
                dut.w_rd_en.value = 0
                if rng_hs and prng is not None:
                    prng.next_word()
                    words += 1
                break
            await RisingEdge(dut.clk)
            dut.w_wr_en.value = 0
            dut.w_rd_en.value = 0
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if wv and rem > 0:
                rem -= 1

    # Stage 2: Collect IN_DIM input gradients in ascending order
    gin: list[int] = []
    while len(gin) < in_dim:
        rem = stall_gin_cycles if len(gin) == 0 else 0
        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            dut.grad_in_ready.value = 0 if rem > 0 else 1
            await ReadOnly()
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            gv = int(dut.grad_in_valid.value) == 1
            if gv and rem == 0:
                gin.append(_to_signed(int(dut.grad_in_data.value), gin_width))
                wg_sat = int(dut.weight_grad_sat_flag.value)
                gin_sat = int(dut.grad_in_sat_flag.value)
                sat_f = int(dut.sat_flag.value)
                await RisingEdge(dut.clk)
                if rng_hs and prng is not None:
                    prng.next_word()
                    words += 1
                break
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if gv and rem > 0:
                rem -= 1

    await ReadOnly()
    assert int(dut.busy.value) == 0, "busy must return to 0 after final grad_in"
    await Timer(1, unit="ns")

    wg_mat = [wg_flat[o * in_dim : (o + 1) * in_dim] for o in range(out_dim)]
    return wg_mat, gin, wg_sat, gin_sat, sat_f, words


@cocotb.test()
async def test_dense_bwd_directed_and_random(dut) -> None:
    """Verify two-stage backward, transposed access, error_o, busy lock, and 10k vectors."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    in_dim = int(dut.IN_DIM.value)
    out_dim = int(dut.OUT_DIM.value)
    p_lanes = int(dut.P.value)
    aw = int(dut.ACT_WIDTH.value)
    af = int(dut.ACT_FRAC.value)
    ww = int(dut.WEIGHT_WIDTH.value)
    wf = int(dut.WEIGHT_FRAC.value)
    gow = int(dut.GRAD_OUT_WIDTH.value)
    gof = int(dut.GRAD_OUT_FRAC.value)
    giw = int(dut.GRAD_IN_WIDTH.value)
    gif = int(dut.GRAD_IN_FRAC.value)
    wgw = int(dut.WEIGHT_GRAD_WIDTH.value)
    wgf = int(dut.WEIGHT_GRAD_FRAC.value)
    accw = int(dut.ACC_WIDTH.value)
    accf = int(dut.ACC_FRAC.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    lo_a, hi_a = -(1 << (aw - 1)), (1 << (aw - 1)) - 1
    lo_w, hi_w = -(1 << (ww - 1)), (1 << (ww - 1)) - 1
    lo_g, hi_g = -(1 << (gow - 1)), (1 << (gow - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    # Directed 1: Zero weight matrix + readback + busy lock + simultaneous wr/rd error_o
    w_zero = [[0 for _ in range(in_dim)] for _ in range(out_dim)]
    await _write_weights(
        dut, w_zero, in_dim=in_dim, out_dim=out_dim, w_width=ww, verify_readback=True
    )

    # Simultaneous w_wr_en && w_rd_en while !busy must assert error_o=1 and not corrupt w_mem[0]
    dut.w_wr_en.value = 1
    dut.w_wr_addr.value = 0
    dut.w_wr_data.value = 0x33
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0
    dut.w_rd_en.value = 0
    await ReadOnly()
    assert int(dut.error_o.value) == 1, "simultaneous w_wr_en && w_rd_en must assert error_o"
    await RisingEdge(dut.clk)
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_rd_en.value = 0
    await ReadOnly()
    assert _to_signed(int(dut.w_rd_data.value), ww) == 0, "error_o op modified memory!"
    await Timer(1, unit="ns")

    x_neg = [max(lo_a, -(i + 1) * (1 << max(0, af - 2))) for i in range(in_dim)]
    g_neg = [max(lo_g, -(o + 1) * (1 << max(0, gof - 2))) for o in range(out_dim)]
    before = p_ref.words_consumed
    exp_wg, exp_gin, exp_wgs, exp_gins = dense_backward_rtl(
        g_neg,
        x_neg,
        w_zero,
        act_frac=af,
        weight_frac=wf,
        grad_out_frac=gof,
        grad_in_width=giw,
        grad_in_frac=gif,
        weight_grad_width=wgw,
        weight_grad_frac=wgf,
        accum_width=accw,
        accum_frac=accf,
        p_lanes=p_lanes,
        rounding=rnd_str,
        saturation=sat_mode,
        prng=p_ref,
    )
    exp_w = p_ref.words_consumed - before
    got_wg, got_gin, got_wgs, got_gins, got_sat, got_w = await _run_bwd_pass(
        dut,
        x_neg,
        g_neg,
        in_dim=in_dim,
        out_dim=out_dim,
        act_width=aw,
        gout_width=gow,
        wg_width=wgw,
        gin_width=giw,
        prng=p_rtl,
        test_busy_lock=True,
    )
    assert got_wg == exp_wg and got_gin == exp_gin
    assert got_wgs == int(exp_wgs) and got_gins == int(exp_gins)
    assert got_sat == int(exp_wgs or exp_gins) and got_w == exp_w

    # Verify busy=1 write was ignored
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_rd_en.value = 0
    await ReadOnly()
    assert _to_signed(int(dut.w_rd_data.value), ww) == 0, "busy=1 write corrupted w_mem"
    await Timer(1, unit="ns")

    # Directed 2: Asymmetric weights for transposed access + backpressure + LFSR count
    w_asym = [
        [
            min(hi_w, max(lo_w, (o + 1) * 100 - (i + 1) * 17))
            for i in range(in_dim)
        ]
        for o in range(out_dim)
    ]
    await _write_weights(dut, w_asym, in_dim=in_dim, out_dim=out_dim, w_width=ww)
    x_ext = [lo_a if (i % 2 == 0) else hi_a for i in range(in_dim)]
    g_ext = [hi_g if (o % 2 == 0) else lo_g for o in range(out_dim)]
    before = p_ref.words_consumed
    exp_wg, exp_gin, exp_wgs, exp_gins = dense_backward_rtl(
        g_ext,
        x_ext,
        w_asym,
        act_frac=af,
        weight_frac=wf,
        grad_out_frac=gof,
        grad_in_width=giw,
        grad_in_frac=gif,
        weight_grad_width=wgw,
        weight_grad_frac=wgf,
        accum_width=accw,
        accum_frac=accf,
        p_lanes=p_lanes,
        rounding=rnd_str,
        saturation=sat_mode,
        prng=p_ref,
    )
    exp_w = p_ref.words_consumed - before
    got_wg, got_gin, got_wgs, got_gins, got_sat, got_w = await _run_bwd_pass(
        dut,
        x_ext,
        g_ext,
        in_dim=in_dim,
        out_dim=out_dim,
        act_width=aw,
        gout_width=gow,
        wg_width=wgw,
        gin_width=giw,
        prng=p_rtl,
        stall_inputs=True,
        stall_wg_cycles=2,
        stall_gin_cycles=2,
    )
    assert got_wg == exp_wg and got_gin == exp_gin and got_w == exp_w
    assert got_wgs == int(exp_wgs) and got_gins == int(exp_gins)
    if rnd_mode == 1 and (af + gof - wgf) == 10 and (accf - gif) == 10 and lfsr_w == 16:
        assert got_w == out_dim * in_dim + in_dim

    # Directed 3: Reset during Stage 1 clears busy and valid outputs
    dut.act_valid.value = 1
    dut.act_data.value = _to_unsigned(1, aw)
    dut.grad_out_valid.value = 1
    dut.grad_out_data.value = _to_unsigned(1, gow)
    dut.last_grad_out.value = 1 if out_dim == 1 else 0
    await RisingEdge(dut.clk)
    dut.act_valid.value = 0
    dut.grad_out_valid.value = 0
    dut.last_grad_out.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.busy.value) == 0
    assert int(dut.weight_grad_valid.value) == 0 and int(dut.grad_in_valid.value) == 0
    assert int(dut.weight_grad_sat_flag.value) == 0 and int(dut.grad_in_sat_flag.value) == 0
    await Timer(1, unit="ns")

    # Randomized verification: >= 10,000 total output elements per configuration
    n_elems_target = int(os.environ.get("FT_VEC_COUNT", "10000"))
    elems_per_pass = out_dim * in_dim + in_dim
    n_passes = max(1, (n_elems_target + elems_per_pass - 1) // elems_per_pass)
    rng = random.Random(20261129 + in_dim * 23 + out_dim * 37 + p_lanes * 11 + rnd_mode)

    w_rand = w_asym
    for p_idx in range(n_passes):
        if p_idx % 20 == 0:
            w_rand = [
                [rng.randint(lo_w // 4, hi_w // 4) for _ in range(in_dim)]
                for _ in range(out_dim)
            ]
            await _write_weights(dut, w_rand, in_dim=in_dim, out_dim=out_dim, w_width=ww)
        x_rand = [rng.randint(lo_a // 2, hi_a // 2) for _ in range(in_dim)]
        g_rand = [rng.randint(lo_g // 2, hi_g // 2) for _ in range(out_dim)]
        before = p_ref.words_consumed
        exp_wg, exp_gin, exp_wgs, exp_gins = dense_backward_rtl(
            g_rand,
            x_rand,
            w_rand,
            act_frac=af,
            weight_frac=wf,
            grad_out_frac=gof,
            grad_in_width=giw,
            grad_in_frac=gif,
            weight_grad_width=wgw,
            weight_grad_frac=wgf,
            accum_width=accw,
            accum_frac=accf,
            p_lanes=p_lanes,
            rounding=rnd_str,
            saturation=sat_mode,
            prng=p_ref,
        )
        exp_w = p_ref.words_consumed - before
        got_wg, got_gin, got_wgs, got_gins, got_sat, got_w = await _run_bwd_pass(
            dut,
            x_rand,
            g_rand,
            in_dim=in_dim,
            out_dim=out_dim,
            act_width=aw,
            gout_width=gow,
            wg_width=wgw,
            gin_width=giw,
            prng=p_rtl,
            stall_wg_cycles=1 if (p_idx % 17 == 0) else 0,
            stall_gin_cycles=1 if (p_idx % 19 == 0) else 0,
        )
        assert got_wg == exp_wg, f"pass={p_idx} wg mismatch"
        assert got_gin == exp_gin, f"pass={p_idx} gin mismatch"
        assert got_wgs == int(exp_wgs) and got_gins == int(exp_gins)
        assert got_sat == int(exp_wgs or exp_gins) and got_w == exp_w
