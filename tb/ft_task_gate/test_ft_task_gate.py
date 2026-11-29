# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_task_gate.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.reference import TaskGateRef


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.cfg_valid.value = 0
    dut.task_id.value = 0
    dut.adapt_en.value = 0
    dut.lr_offset.value = 0
    dut.freeze_mask_in.value = 0
    dut.replay_en_in.value = 0
    dut.policy_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_cfg(
    dut,
    ref: TaskGateRef,
    *,
    task_id: int,
    adapt_en: bool,
    lr_offset: int,
    freeze_mask_in: int,
    replay_en_in: bool,
    lr_w: int,
    stall_out: int = 0,
) -> tuple[int, int, bool, bool]:
    dut.cfg_valid.value = 1
    dut.task_id.value = task_id & 0x3
    dut.adapt_en.value = int(adapt_en)
    dut.lr_offset.value = _to_unsigned(lr_offset, lr_w)
    dut.freeze_mask_in.value = freeze_mask_in & ((1 << ref.num_layers) - 1)
    dut.replay_en_in.value = int(replay_en_in)
    dut.policy_ready.value = 0 if stall_out > 0 else 1

    while True:
        await ReadOnly()
        hs = int(dut.cfg_valid.value) == 1 and int(dut.cfg_ready.value) == 1
        await RisingEdge(dut.clk)
        if hs:
            break

    dut.cfg_valid.value = 0
    exp = ref.step(
        task_id=task_id,
        adapt_en=adapt_en,
        lr_offset=lr_offset,
        freeze_mask_in=freeze_mask_in,
        replay_en_in=replay_en_in,
    )

    rem = stall_out
    while True:
        dut.policy_ready.value = 0 if rem > 0 else 1
        await ReadOnly()
        pv = int(dut.policy_valid.value) == 1
        if pv and rem == 0:
            got = (
                int(dut.freeze_mask.value),
                int(dut.lr_shift.value),
                bool(int(dut.replay_enable.value)),
                bool(int(dut.policy_changed.value)),
            )
            assert got == exp, f"mismatch: got={got}, exp={exp}"
            await RisingEdge(dut.clk)
            await ReadOnly()
            assert int(dut.policy_changed.value) == 0, "policy_changed must clear after acceptance"
            await Timer(1, unit="ns")
            return got
        await RisingEdge(dut.clk)
        if pv and rem > 0:
            rem -= 1


@cocotb.test()
async def test_task_gate_directed_and_random(dut) -> None:
    """Verify binary task_id profiles, signed lr_offset clamping, policy_changed, and 10k ops."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    nl = int(dut.NUM_LAYERS.value)
    lr_w = int(dut.LR_SHIFT_WIDTH.value)
    base_lr = int(dut.BASE_LR_SHIFT.value)
    lr_min = int(dut.LR_SHIFT_MIN.value)
    lr_max = int(dut.LR_SHIFT_MAX.value)

    ref = TaskGateRef(
        num_layers=nl,
        base_lr_shift=base_lr,
        lr_shift_min=lr_min,
        lr_shift_max=lr_max,
    )
    await _reset(dut)

    # Directed: all task IDs 0..3, signed offsets clamping both bounds, repeat same config
    for tid in range(4):
        await _push_cfg(
            dut,
            ref,
            task_id=tid,
            adapt_en=True,
            lr_offset=0,
            freeze_mask_in=0,
            replay_en_in=False,
            lr_w=lr_w,
        )
    # Repeat exact same config -> policy_changed must be False
    _, _, _, chg = await _push_cfg(
        dut,
        ref,
        task_id=3,
        adapt_en=True,
        lr_offset=0,
        freeze_mask_in=0,
        replay_en_in=False,
        lr_w=lr_w,
    )
    assert chg is False

    # Signed positive & negative clamping with backpressure
    lo_off, hi_off = -(1 << (lr_w - 1)), (1 << (lr_w - 1)) - 1
    await _push_cfg(
        dut,
        ref,
        task_id=1,
        adapt_en=True,
        lr_offset=hi_off,
        freeze_mask_in=0,
        replay_en_in=False,
        lr_w=lr_w,
        stall_out=2,
    )
    await _push_cfg(
        dut,
        ref,
        task_id=1,
        adapt_en=True,
        lr_offset=lo_off,
        freeze_mask_in=0,
        replay_en_in=False,
        lr_w=lr_w,
        stall_out=2,
    )
    await _push_cfg(
        dut,
        ref,
        task_id=2,
        adapt_en=False,
        lr_offset=2,
        freeze_mask_in=3,
        replay_en_in=True,
        lr_w=lr_w,
    )

    # Reset
    await _reset(dut)
    ref.reset()

    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + nl * 29 + lr_w * 7)
    for i in range(n_rand):
        await _push_cfg(
            dut,
            ref,
            task_id=rng.randrange(4),
            adapt_en=rng.random() < 0.8,
            lr_offset=rng.randint(lo_off, hi_off),
            freeze_mask_in=rng.randrange(1 << nl),
            replay_en_in=rng.random() < 0.5,
            lr_w=lr_w,
            stall_out=1 if (i % 13 == 0) else 0,
        )
