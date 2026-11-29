# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_loss_grad.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.quant import LfsrPrng
from fpgatrain.reference import mse_loss_and_grad_from_targets


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.pred_valid.value = 0
    dut.pred_data.value = 0
    dut.target_valid.value = 0
    dut.target_data.value = 0
    dut.last_pred.value = 0
    dut.rng_valid.value = 1
    dut.lfsr_val.value = 0
    dut.grad_ready.value = 1
    dut.loss_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _run_loss_seq(
    dut,
    preds: list[int],
    targets: list[int],
    *,
    pred_width: int,
    target_width: int,
    grad_width: int,
    loss_width: int,
    prng: LfsrPrng | None,
    stall_pred_idx: int = -1,
    stall_target_idx: int = -1,
    stall_grad_cycles: int = 0,
    stall_loss_cycles: int = 0,
) -> tuple[list[int], int, int, int]:
    """Drive lockstep pred/target streams; return (grads, loss, sat_flag, lfsr_words)."""
    grads: list[int] = []
    words = 0
    n_cls = len(preds)

    for idx in range(n_cls):
        p_val = _to_unsigned(preds[idx], pred_width)
        t_val = _to_unsigned(targets[idx], target_width)
        is_last = 1 if idx == (n_cls - 1) else 0

        if idx == stall_pred_idx:
            # Target valid while prediction stalls -> target_ready must be 0
            dut.pred_valid.value = 0
            dut.target_valid.value = 1
            dut.target_data.value = t_val
            dut.last_pred.value = is_last
            await ReadOnly()
            assert int(dut.target_ready.value) == 0, "target_ready must stall if pred_valid==0"
            await RisingEdge(dut.clk)
        elif idx == stall_target_idx:
            # Prediction valid while target stalls -> pred_ready must be 0
            dut.pred_valid.value = 1
            dut.pred_data.value = p_val
            dut.target_valid.value = 0
            dut.last_pred.value = is_last
            await ReadOnly()
            assert int(dut.pred_ready.value) == 0, "pred_ready must stall if target_valid==0"
            await RisingEdge(dut.clk)

        dut.pred_valid.value = 1
        dut.pred_data.value = p_val
        dut.target_valid.value = 1
        dut.target_data.value = t_val
        dut.last_pred.value = is_last

        while True:
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            await ReadOnly()
            hs = (
                int(dut.pred_valid.value) == 1
                and int(dut.target_valid.value) == 1
                and int(dut.pred_ready.value) == 1
                and int(dut.target_ready.value) == 1
            )
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if hs:
                break

        dut.pred_valid.value = 0
        dut.target_valid.value = 0
        dut.last_pred.value = 0

        # Wait for per-class grad_valid (and loss_valid if last)
        g_rem = stall_grad_cycles if idx == 0 else 0
        l_rem = stall_loss_cycles if is_last else 0
        got_grad = False
        got_loss = False
        loss_val = 0
        sat_val = 0

        while (not got_grad) or (is_last and not got_loss):
            dut.rng_valid.value = 1
            dut.lfsr_val.value = prng.state if prng is not None else 0
            dut.grad_ready.value = 0 if g_rem > 0 else 1
            dut.loss_ready.value = 0 if l_rem > 0 else 1
            await ReadOnly()
            rng_hs = int(dut.rng_valid.value) == 1 and int(dut.rng_ready.value) == 1
            gv = int(dut.grad_valid.value) == 1
            lv = int(dut.loss_valid.value) == 1
            if gv and (not got_grad) and g_rem == 0:
                grads.append(_to_signed(int(dut.grad_data.value), grad_width))
                got_grad = True
            if is_last and lv and (not got_loss) and l_rem == 0:
                loss_val = _to_signed(int(dut.loss_data.value), loss_width)
                sat_val = int(dut.sat_flag.value)
                got_loss = True
            await RisingEdge(dut.clk)
            if rng_hs and prng is not None:
                prng.next_word()
                words += 1
            if gv and g_rem > 0:
                g_rem -= 1
            if is_last and lv and l_rem > 0:
                l_rem -= 1

    # Wait 1 cycle for ST_DRAIN -> ST_IDLE
    await RisingEdge(dut.clk)
    return grads, loss_val, sat_val, words


@cocotb.test()
async def test_loss_grad_directed_and_random(dut) -> None:
    """Verify MSE/half-MSE loss, gradients, lockstep handshake, LFSR counts, and 10k vectors."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    n_cls = int(dut.NUM_CLASSES.value)
    pw = int(dut.PRED_WIDTH.value)
    pf = int(dut.PRED_FRAC.value)
    tw = int(dut.TARGET_WIDTH.value)
    tf = int(dut.TARGET_FRAC.value)
    gw = int(dut.GRAD_WIDTH.value)
    gf = int(dut.GRAD_FRAC.value)
    lw = int(dut.LOSS_WIDTH.value)
    lf = int(dut.LOSS_FRAC.value)
    scale_2x = bool(int(dut.SCALE_2X.value))
    rnd_mode = int(dut.ROUND_MODE.value)
    sat_mode = bool(int(dut.SATURATE.value))
    lfsr_w = int(dut.LFSR_WIDTH.value)

    rnd_str = {0: "nearest", 1: "stochastic", 2: "truncate"}[rnd_mode]
    lo_p, hi_p = -(1 << (pw - 1)), (1 << (pw - 1)) - 1
    lo_t, hi_t = -(1 << (tw - 1)), (1 << (tw - 1)) - 1

    await _reset(dut)
    p_rtl = LfsrPrng(width=lfsr_w, seed=0xA5A5)
    p_ref = LfsrPrng(width=lfsr_w, seed=0xA5A5)

    # Directed 1: One-hot target (2048 in Q6.10, clamped to hi_t) + all-zero predictions
    target_pos = min(2048 if tf >= 10 else (1 << tf), hi_t)
    t_onehot = [target_pos if c == 0 else 0 for c in range(n_cls)]
    p_zeros = [0 for _ in range(n_cls)]

    before = p_ref.words_consumed
    exp_g, exp_gs, exp_l, exp_ls = mse_loss_and_grad_from_targets(
        p_zeros,
        t_onehot,
        pred_frac=pf,
        target_frac=tf,
        grad_width=gw,
        grad_frac=gf,
        loss_width=lw,
        loss_frac=lf,
        rounding=rnd_str,
        saturation=sat_mode,
        scale_2x=scale_2x,
        prng=p_ref,
    )
    exp_w = p_ref.words_consumed - before
    got_g, got_l, got_sat, got_w = await _run_loss_seq(
        dut,
        p_zeros,
        t_onehot,
        pred_width=pw,
        target_width=tw,
        grad_width=gw,
        loss_width=lw,
        prng=p_rtl,
        stall_pred_idx=0,
        stall_target_idx=n_cls - 1 if n_cls > 1 else -1,
        stall_grad_cycles=2,
        stall_loss_cycles=2,
    )
    exp_any_sat = int(exp_ls or any(exp_gs))
    assert got_g == exp_g and got_l == exp_l and got_sat == exp_any_sat and got_w == exp_w

    # Directed 2: Min/max predictions for positive/negative errors + saturation
    p_ext = [lo_p if (c % 2 == 0) else hi_p for c in range(n_cls)]
    t_ext = [hi_t if (c % 2 == 0) else lo_t for c in range(n_cls)]
    before = p_ref.words_consumed
    exp_g, exp_gs, exp_l, exp_ls = mse_loss_and_grad_from_targets(
        p_ext,
        t_ext,
        pred_frac=pf,
        target_frac=tf,
        grad_width=gw,
        grad_frac=gf,
        loss_width=lw,
        loss_frac=lf,
        rounding=rnd_str,
        saturation=sat_mode,
        scale_2x=scale_2x,
        prng=p_ref,
    )
    exp_w = p_ref.words_consumed - before
    got_g, got_l, got_sat, got_w = await _run_loss_seq(
        dut,
        p_ext,
        t_ext,
        pred_width=pw,
        target_width=tw,
        grad_width=gw,
        loss_width=lw,
        prng=p_rtl,
    )
    exp_any_sat = int(exp_ls or any(exp_gs))
    assert got_g == exp_g and got_l == exp_l and got_sat == exp_any_sat and got_w == exp_w

    # Directed 3: Reset during an active sequence
    dut.pred_valid.value = 1
    dut.pred_data.value = _to_unsigned(123, pw)
    dut.target_valid.value = 1
    dut.target_data.value = _to_unsigned(0, tw)
    dut.last_pred.value = 0
    await RisingEdge(dut.clk)
    dut.pred_valid.value = 0
    dut.target_valid.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.grad_valid.value) == 0 and int(dut.loss_valid.value) == 0
    await Timer(1, unit="ns")

    # Randomized verification: >= 10,000 class comparisons per configuration
    n_target = int(os.environ.get("FT_VEC_COUNT", "10000"))
    n_seqs = max(1, (n_target + n_cls - 1) // n_cls)
    rng = random.Random(20261129 + n_cls * 19 + pw * 7 + rnd_mode + int(scale_2x))

    for s_idx in range(n_seqs):
        preds = [rng.randint(lo_p // 2, hi_p // 2) for _ in range(n_cls)]
        lbl = rng.randrange(n_cls)
        targs = [target_pos if c == lbl else 0 for c in range(n_cls)]
        before = p_ref.words_consumed
        exp_g, exp_gs, exp_l, exp_ls = mse_loss_and_grad_from_targets(
            preds,
            targs,
            pred_frac=pf,
            target_frac=tf,
            grad_width=gw,
            grad_frac=gf,
            loss_width=lw,
            loss_frac=lf,
            rounding=rnd_str,
            saturation=sat_mode,
            scale_2x=scale_2x,
            prng=p_ref,
        )
        exp_w = p_ref.words_consumed - before
        got_g, got_l, got_sat, got_w = await _run_loss_seq(
            dut,
            preds,
            targs,
            pred_width=pw,
            target_width=tw,
            grad_width=gw,
            loss_width=lw,
            prng=p_rtl,
            stall_grad_cycles=1 if (s_idx % 17 == 0) else 0,
            stall_loss_cycles=1 if (s_idx % 19 == 0) else 0,
        )
        exp_any_sat = int(exp_ls or any(exp_gs))
        assert got_g == exp_g, f"seq={s_idx} grad mismatch: got={got_g}, exp={exp_g}"
        assert got_l == exp_l, f"seq={s_idx} loss mismatch: got={got_l}, exp={exp_l}"
        assert got_sat == exp_any_sat, f"seq={s_idx} sat mismatch: got={got_sat}, exp={exp_any_sat}"
        assert got_w == exp_w, f"seq={s_idx} LFSR words mismatch: got={got_w}, exp={exp_w}"
