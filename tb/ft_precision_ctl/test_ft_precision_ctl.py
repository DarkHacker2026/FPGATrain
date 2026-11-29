# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_precision_ctl.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.reference import PrecisionControllerRef


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.sample_valid.value = 0
    dut.loss_value.value = 0
    dut.grad_abs_max.value = 0
    dut.saturation_count.value = 0
    dut.zero_update_count.value = 0
    dut.weight_change_count.value = 0
    dut.task_adapt.value = 0
    dut.task_id.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_sample(
    dut,
    ref: PrecisionControllerRef,
    *,
    loss_value: int,
    grad_abs_max: int,
    saturation_count: int,
    zero_update_count: int,
    weight_change_count: int,
    task_adapt: bool,
    task_id: int,
    idle_cycles: int = 0,
) -> tuple[int, int, int, int, bool, bool, bool]:
    for _ in range(idle_cycles):
        dut.sample_valid.value = 0
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.policy_changed.value) == 0
        assert int(dut.error.value) == 0
        await Timer(1, unit="ns")

    dut.sample_valid.value = 1
    dut.loss_value.value = loss_value & 0xFFFF
    dut.grad_abs_max.value = grad_abs_max & 0xFFFF
    dut.saturation_count.value = saturation_count & 0xFFFF
    dut.zero_update_count.value = zero_update_count & 0xFFFF
    dut.weight_change_count.value = weight_change_count & 0xFFFF
    dut.task_adapt.value = int(task_adapt)
    dut.task_id.value = task_id & 0x3

    await RisingEdge(dut.clk)
    dut.sample_valid.value = 0
    await ReadOnly()

    exp = ref.step(
        loss_value=loss_value,
        grad_abs_max=grad_abs_max,
        saturation_count=saturation_count,
        zero_update_count=zero_update_count,
        weight_change_count=weight_change_count,
        task_adapt=task_adapt,
        task_id=task_id,
    )
    got = (
        int(dut.lr_shift.value),
        int(dut.rounding_mode.value),
        int(dut.freeze_mask.value),
        int(dut.precision_profile.value),
        bool(int(dut.replay_enable.value)),
        bool(int(dut.policy_changed.value)),
        bool(int(dut.error.value)),
    )
    assert got == exp, f"mismatch: got={got}, exp={exp}"
    await Timer(1, unit="ns")
    return got


@cocotb.test()
async def test_precision_ctl_directed_and_random(dut) -> None:
    """Verify adaptive precision policy, hysteresis, task_adapt priority, and 10k samples."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    n_layers = int(dut.NUM_LAYERS.value)
    adapt_en = bool(int(dut.ADAPT_ENABLE.value))
    base_lr = int(dut.BASE_LR_SHIFT.value)
    lr_min = int(dut.LR_SHIFT_MIN.value)
    lr_max = int(dut.LR_SHIFT_MAX.value)
    base_rm = int(dut.BASE_ROUND_MODE.value)
    sat_th = int(dut.SAT_HIGH_THRESHOLD.value)
    zero_th = int(dut.ZERO_HIGH_THRESHOLD.value)
    patience = int(dut.LOSS_PATIENCE.value)
    cooldown = int(dut.HYSTERESIS_COOLDOWN.value)

    ref = PrecisionControllerRef(
        num_layers=n_layers,
        adapt_enable=adapt_en,
        base_lr_shift=base_lr,
        lr_shift_min=lr_min,
        lr_shift_max=lr_max,
        base_round_mode=base_rm,
        sat_high_threshold=sat_th,
        zero_high_threshold=zero_th,
        loss_patience=patience,
        hysteresis_cooldown=cooldown,
    )

    await _reset(dut)
    await ReadOnly()
    assert int(dut.lr_shift.value) == base_lr
    assert int(dut.sample_ready.value) == 1
    assert int(dut.policy_changed.value) == 0
    assert int(dut.error.value) == 0
    await Timer(1, unit="ns")

    # Directed 1: Task adaptation + LR adaptation on same sample + error pulse
    _, _, _, _, _, chg, err = await _push_sample(
        dut,
        ref,
        loss_value=100,
        grad_abs_max=0xFFFF,
        saturation_count=sat_th + 10,
        zero_update_count=0,
        weight_change_count=100,
        task_adapt=True,
        task_id=2,
        idle_cycles=1,
    )
    assert err is True
    if adapt_en:
        assert chg is True
    else:
        assert chg is False

    # Directed 2: Cooldown blocks second LR change, then expires
    for _ in range(cooldown + 2):
        await _push_sample(
            dut,
            ref,
            loss_value=100,
            grad_abs_max=10,
            saturation_count=sat_th + 10,
            zero_update_count=0,
            weight_change_count=10,
            task_adapt=False,
            task_id=0,
            idle_cycles=1,
        )

    # Directed 3: Clamp at LR_SHIFT_MAX and LR_SHIFT_MIN + loss patience saturation
    for i in range(patience + 6):
        await _push_sample(
            dut,
            ref,
            loss_value=100 + i * 10,
            grad_abs_max=10,
            saturation_count=0,
            zero_update_count=0,
            weight_change_count=10,
            task_adapt=False,
            task_id=0,
        )
    for _ in range((lr_max - lr_min) * (cooldown + 1) + 4):
        await _push_sample(
            dut,
            ref,
            loss_value=50,
            grad_abs_max=10,
            saturation_count=0,
            zero_update_count=zero_th + 50,
            weight_change_count=0,
            task_adapt=False,
            task_id=0,
        )

    # Reset mid-stream restores exact reset state
    await _reset(dut)
    ref.reset()

    # 10,000 randomized telemetry samples
    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + n_layers * 13 + int(adapt_en) + cooldown * 7)
    for i in range(n_rand):
        await _push_sample(
            dut,
            ref,
            loss_value=rng.randint(0, 2000),
            grad_abs_max=0xFFFF if (i % 97 == 0) else rng.randint(0, 4000),
            saturation_count=rng.randint(0, sat_th * 2),
            zero_update_count=rng.randint(0, zero_th * 2),
            weight_change_count=rng.randint(0, zero_th * 2),
            task_adapt=(i % 23 == 0),
            task_id=rng.randrange(4),
            idle_cycles=1 if (i % 31 == 0) else 0,
        )
