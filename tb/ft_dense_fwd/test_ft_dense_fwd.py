# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_dense_fwd.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import FixedPointConfig, LfsrPrng
from fpgatrain.reference import dense_forward


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.act_valid.value = 0
    dut.act_data.value = 0
    dut.clear_acc.value = 0
    dut.last_act.value = 0
    dut.w_wr_en.value = 0
    dut.w_wr_addr.value = 0
    dut.w_wr_data.value = 0
    dut.w_rd_en.value = 0
    dut.w_rd_addr.value = 0
    dut.b_wr_en.value = 0
    dut.b_wr_addr.value = 0
    dut.b_wr_data.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _write_weights_and_biases(
    dut,
    weights: list[list[int]],
    bias: list[int] | None,
    *,
    in_dim: int,
    out_dim: int,
    w_width: int,
    use_bias: int,
    verify_readback: bool = False,
) -> None:
    for o in range(out_dim):
        for i in range(in_dim):
            addr = o * in_dim + i
            dut.w_wr_en.value = 1
            dut.w_wr_addr.value = addr
            dut.w_wr_data.value = _to_unsigned(weights[o][i], w_width)
            await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0

    if use_bias and bias is not None:
        for o in range(out_dim):
            dut.b_wr_en.value = 1
            dut.b_wr_addr.value = o
            dut.b_wr_data.value = _to_unsigned(bias[o], w_width)
            await RisingEdge(dut.clk)
        dut.b_wr_en.value = 0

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
                exp = weights[o][i]
                assert got == exp, (
                    f"w_rd_data mismatch at addr={addr} (o={o}, i={i}): got={got}, exp={exp}"
                )
                await Timer(1, unit="ns")


async def _run_forward_pass(
    dut,
    acts: list[int],
    *,
    in_dim: int,
    out_dim: int,
    act_width: int,
    prng: LfsrPrng | None,
    clear_first: int = 1,
    stall_in_every: int = 0,
    stall_out_cycles: int = 0,
    attempt_busy_write: bool = False,
) -> tuple[list[int], list[int], int]:
    """Stream IN_DIM activations, collect OUT_DIM outputs, return (outs, sats, lfsr_words)."""
    words = 0
    for i, a in enumerate(acts):
        if stall_in_every and (i % stall_in_every == 1):
            dut.act_valid.value = 0
            await RisingEdge(dut.clk)
        dut.act_valid.value = 1
        dut.act_data.value = _to_unsigned(a, act_width)
        dut.clear_acc.value = clear_first if i == 0 else 0
        dut.last_act.value = 1 if i == (in_dim - 1) else 0
        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            await ReadOnly()
            hs = int(dut.act_valid.value) == 1 and int(dut.act_ready.value) == 1
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if hs:
                break

    dut.act_valid.value = 0
    dut.clear_acc.value = 0
    dut.last_act.value = 0

    outs: list[int] = []
    sats: list[int] = []
    did_busy_wr = False

    while len(outs) < out_dim:
        stall_rem = stall_out_cycles if len(outs) == 0 else 0
        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            dut.out_ready.value = 0 if stall_rem > 0 else 1
            if attempt_busy_write and not did_busy_wr and int(dut.busy.value) == 1:
                dut.w_wr_en.value = 1
                dut.w_wr_addr.value = 0
                dut.w_wr_data.value = 0x55
                did_busy_wr = True
            else:
                dut.w_wr_en.value = 0

            await ReadOnly()
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            ov = int(dut.out_valid.value) == 1
            if ov and stall_rem == 0:
                outs.append(_to_signed(int(dut.out_data.value), act_width))
                sats.append(int(dut.sat_flag.value))
                await RisingEdge(dut.clk)
                dut.w_wr_en.value = 0
                if rng_hs and prng is not None:
                    prng.next_word()
                    words += 1
                break
            await RisingEdge(dut.clk)
            dut.w_wr_en.value = 0
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if ov and stall_rem > 0:
                stall_rem -= 1

    await ReadOnly()
    assert int(dut.busy.value) == 0, "busy must return to 0 after final output accepted"
    await Timer(1, unit="ns")
    return outs, sats, words


def _ref_per_neuron(
    acts: list[int],
    weights: list[list[int]],
    bias: list[int] | None,
    cfg: FixedPointConfig,
    prng: LfsrPrng | None,
) -> tuple[list[int], list[int], int]:
    outs: list[int] = []
    sats: list[int] = []
    before = prng.words_consumed if prng is not None else 0
    for o in range(len(weights)):
        b_o = [bias[o]] if bias is not None else None
        out_o, sat_o = dense_forward(acts, [weights[o]], b_o, cfg, prng=prng)
        outs.append(out_o[0])
        sats.append(1 if sat_o > 0 else 0)
    used = (prng.words_consumed - before) if prng is not None else 0
    return outs, sats, used


@cocotb.test()
async def test_dense_fwd_directed_and_random(dut) -> None:
    """Verify weight readback, busy locking, directed edge cases, LFSR counts, and 10k outputs."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    in_dim = int(dut.IN_DIM.value)
    out_dim = int(dut.OUT_DIM.value)
    p_lanes = int(dut.P.value)
    aw = int(dut.ACT_WIDTH.value)
    af = int(dut.ACT_FRAC.value)
    ww = int(dut.WEIGHT_WIDTH.value)
    wf = int(dut.WEIGHT_FRAC.value)
    accw = int(dut.ACC_WIDTH.value)
    accf = int(dut.ACC_FRAC.value)
    use_bias = int(dut.USE_BIAS.value)
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    cfg = FixedPointConfig(
        act_width=aw,
        act_frac=af,
        weight_width=ww,
        weight_frac=wf,
        grad_width=ww,
        grad_frac=wf,
        accum_width=accw,
        accum_frac=accf,
        optimizer_state_width=ww,
        optimizer_state_frac=wf,
        rounding=rnd_str,
        saturation=sat_mode,
        stochastic_seed=0xA5A5,
        stochastic_lfsr_width=lfsr_w,
    )

    lo_a, hi_a = -(1 << (aw - 1)), (1 << (aw - 1)) - 1
    lo_w, hi_w = -(1 << (ww - 1)), (1 << (ww - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    # Directed 1: Zero weight matrix (with bias if enabled) + weight readback verification
    w_zero = [[0 for _ in range(in_dim)] for _ in range(out_dim)]
    b_vals = (
        [min(hi_w, (o + 1) * (1 << max(0, wf - 2))) for o in range(out_dim)]
        if use_bias
        else None
    )
    await _write_weights_and_biases(
        dut,
        w_zero,
        b_vals,
        in_dim=in_dim,
        out_dim=out_dim,
        w_width=ww,
        use_bias=use_bias,
        verify_readback=True,
    )
    x_neg = [max(lo_a, -(i + 1) * (1 << max(0, af - 2))) for i in range(in_dim)]
    got_o, got_s, w_used = await _run_forward_pass(
        dut,
        x_neg,
        in_dim=in_dim,
        out_dim=out_dim,
        act_width=aw,
        prng=p_rtl,
        attempt_busy_write=True,
    )
    exp_o, exp_s, exp_w = _ref_per_neuron(x_neg, w_zero, b_vals, cfg, p_ref)
    assert got_o == exp_o and got_s == exp_s and w_used == exp_w

    # Verify weight write during busy=1 was ignored (w_mem[0] is still 0)
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_rd_en.value = 0
    await ReadOnly()
    assert _to_signed(int(dut.w_rd_data.value), ww) == 0, "busy=1 write was not ignored!"
    await Timer(1, unit="ns")

    # Directed 2: Identity-like matrix + min/max signed extremes + input/output backpressure
    unit_w = 1 << wf
    w_ident = [
        [
            (unit_w if unit_w <= hi_w else hi_w) if o == i else 0
            for i in range(in_dim)
        ]
        for o in range(out_dim)
    ]
    b_zero = [0 for _ in range(out_dim)] if use_bias else None
    await _write_weights_and_biases(
        dut, w_ident, b_zero, in_dim=in_dim, out_dim=out_dim, w_width=ww, use_bias=use_bias
    )
    x_ext = [lo_a if (i % 2 == 0) else hi_a for i in range(in_dim)]
    got_o, got_s, w_used = await _run_forward_pass(
        dut,
        x_ext,
        in_dim=in_dim,
        out_dim=out_dim,
        act_width=aw,
        prng=p_rtl,
        stall_in_every=2,
        stall_out_cycles=2,
    )
    exp_o, exp_s, exp_w = _ref_per_neuron(x_ext, w_ident, b_zero, cfg, p_ref)
    assert got_o == exp_o and got_s == exp_s and w_used == exp_w

    # Directed 3: Extreme weights (min/max) for saturation/wraparound + LFSR word count
    w_ext = [[lo_w if ((o + i) % 2 == 0) else hi_w for i in range(in_dim)] for o in range(out_dim)]
    b_ext = [hi_w if (o % 2 == 0) else lo_w for o in range(out_dim)] if use_bias else None
    await _write_weights_and_biases(
        dut, w_ext, b_ext, in_dim=in_dim, out_dim=out_dim, w_width=ww, use_bias=use_bias
    )
    got_o, got_s, w_used = await _run_forward_pass(
        dut, x_ext, in_dim=in_dim, out_dim=out_dim, act_width=aw, prng=p_rtl
    )
    exp_o, exp_s, exp_w = _ref_per_neuron(x_ext, w_ext, b_ext, cfg, p_ref)
    assert got_o == exp_o and got_s == exp_s and w_used == exp_w
    if rnd_mode == 1 and accf > af and lfsr_w >= (accf - af):
        assert w_used == out_dim, f"Expected {out_dim} LFSR words, got {w_used}"
    elif rnd_mode in (0, 2):
        assert w_used == 0, f"Expected 0 LFSR words for nearest/truncate, got {w_used}"

    # Directed 4: Reset during active forward pass clears busy and out_valid
    dut.act_valid.value = 1
    dut.act_data.value = _to_unsigned(1, aw)
    dut.clear_acc.value = 1
    dut.last_act.value = 1 if in_dim == 1 else 0
    await RisingEdge(dut.clk)
    dut.act_valid.value = 0
    await ReadOnly()
    assert int(dut.busy.value) == 1
    await Timer(1, unit="ns")
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.busy.value) == 0
    assert int(dut.out_valid.value) == 0
    await Timer(1, unit="ns")

    # Randomized verification: >= 10,000 output neuron comparisons
    n_outputs_target = int(os.environ.get("FT_DENSE_OUT_VECS", "10000"))
    n_passes = max(1, (n_outputs_target + out_dim - 1) // out_dim)
    rng = random.Random(20261129 + in_dim * 17 + out_dim * 31 + p_lanes * 7 + rnd_mode)

    # Refresh weights periodically (every 20 passes) to exercise many weight matrices fast
    for p_idx in range(n_passes):
        if p_idx % 20 == 0:
            w_rand = [
                [rng.randint(lo_w // 4, hi_w // 4) for _ in range(in_dim)]
                for _ in range(out_dim)
            ]
            b_rand = (
                [rng.randint(lo_w // 4, hi_w // 4) for _ in range(out_dim)]
                if use_bias
                else None
            )
            await _write_weights_and_biases(
                dut, w_rand, b_rand, in_dim=in_dim, out_dim=out_dim, w_width=ww, use_bias=use_bias
            )
        x_rand = [rng.randint(lo_a // 2, hi_a // 2) for _ in range(in_dim)]
        stall_in = 2 if (p_idx % 13 == 0) else 0
        stall_out = 1 if (p_idx % 11 == 0) else 0
        got_o, got_s, w_used = await _run_forward_pass(
            dut,
            x_rand,
            in_dim=in_dim,
            out_dim=out_dim,
            act_width=aw,
            prng=p_rtl,
            stall_in_every=stall_in,
            stall_out_cycles=stall_out,
        )
        exp_o, exp_s, exp_w = _ref_per_neuron(x_rand, w_rand, b_rand, cfg, p_ref)
        assert got_o == exp_o, f"pass={p_idx} out mismatch: got={got_o}, exp={exp_o}"
        assert got_s == exp_s, f"pass={p_idx} sat mismatch: got={got_s}, exp={exp_s}"
        assert w_used == exp_w, f"pass={p_idx} LFSR words mismatch: got={w_used}, exp={exp_w}"
