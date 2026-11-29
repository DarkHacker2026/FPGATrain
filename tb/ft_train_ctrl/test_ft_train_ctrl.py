# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_train_ctrl.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.reference import TrainControllerRef


def _init_inputs(dut) -> None:
    dut.start.value = 0
    dut.freeze.value = 0
    dut.task_id.value = 0
    dut.adapt_en.value = 0
    dut.replay_en.value = 0
    dut.use_momentum.value = 0
    dut.cfg_valid.value = 0
    dut.x_valid.value = 0
    dut.x_data.value = 0
    dut.y_valid.value = 0
    dut.y_data.value = 0
    dut.pred_ready.value = 1
    dut.loss_ready.value = 1
    dut.w_wr_en.value = 0
    dut.w_wr_addr.value = 0
    dut.w_wr_data.value = 0
    dut.w_rd_en.value = 0
    dut.w_rd_addr.value = 0
    dut.tg_cfg_ready.value = 1
    dut.tg_policy_valid.value = 0
    dut.tg_policy_changed.value = 0
    dut.dp_x_ready.value = 1
    dut.dp_y_ready.value = 1
    dut.fwd_done.value = 0
    dut.fwd_in_sat.value = 0
    dut.fwd_out_valid.value = 0
    dut.fwd_out_data.value = 0
    dut.loss_in_valid.value = 0
    dut.loss_in_data.value = 0
    dut.loss_in_sat.value = 0
    dut.bwd_done.value = 0
    dut.bwd_in_sat.value = 0
    dut.bwd_grad_abs_max.value = 0
    dut.wg_done.value = 0
    dut.wg_in_sat.value = 0
    dut.mom_done.value = 0
    dut.mom_in_sat.value = 0
    dut.opt_done.value = 0
    dut.opt_in_sat.value = 0
    dut.opt_zero_upd_cnt.value = 0
    dut.opt_w_chg_cnt.value = 0
    dut.rep_wr_ready.value = 1
    dut.rep_full.value = 0
    dut.pc_sample_ready.value = 1
    dut.pc_policy_changed.value = 0
    dut.pc_error.value = 0
    dut.dp_w_rd_data.value = 0
    dut.dp_w_rd_valid.value = 0


async def _reset(dut) -> None:
    dut.rst.value = 1
    _init_inputs(dut)
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _configure(
    dut,
    ref: TrainControllerRef,
    *,
    freeze: bool,
    task_id: int,
    adapt_en: bool,
    replay_en: bool,
    use_momentum: bool,
    tg_policy_changed: bool = False,
) -> None:
    dut.cfg_valid.value = 1
    dut.freeze.value = int(freeze)
    dut.task_id.value = task_id & 0x3
    dut.adapt_en.value = int(adapt_en)
    dut.replay_en.value = int(replay_en)
    dut.use_momentum.value = int(use_momentum)
    await RisingEdge(dut.clk)
    dut.cfg_valid.value = 0
    # Complete task-gate policy handshake (1 cycle later)
    dut.tg_policy_valid.value = 1
    dut.tg_policy_changed.value = int(tg_policy_changed)
    await RisingEdge(dut.clk)
    dut.tg_policy_valid.value = 0
    dut.tg_policy_changed.value = 0
    ref.configure(
        freeze=freeze,
        task_id=task_id,
        adapt_en=adapt_en,
        replay_en=replay_en,
        use_momentum=use_momentum,
        tg_policy_changed=tg_policy_changed,
    )


async def _drive_sample(
    dut,
    sample: dict[str, object],
    *,
    in_dim: int,
    out_dim: int,
    use_momentum: bool,
    replay_en: bool,
    backpressure: bool = False,
    try_busy_start_and_wr: bool = False,
) -> tuple[list[int], int, list[int], tuple[int, int, int, int, int]]:
    xs = [int(v) for v in sample["x"]]  # type: ignore[attr-defined]
    ys = [int(v) for v in sample["y"]]  # type: ignore[attr-defined]
    preds = [int(v) for v in sample["preds"]]  # type: ignore[attr-defined]
    loss_val = int(sample["loss_data"])  # type: ignore[arg-type]

    # ST_LOAD_X
    for idx, xv in enumerate(xs):
        dut.x_valid.value = 1
        dut.x_data.value = xv & 0xFFFF
        dut.dp_x_ready.value = 0 if (backpressure and idx == 0) else 1
        while True:
            await ReadOnly()
            hs = int(dut.x_valid.value) == 1 and int(dut.x_ready.value) == 1
            await RisingEdge(dut.clk)
            if hs:
                break
            dut.dp_x_ready.value = 1
    dut.x_valid.value = 0

    # ST_LOAD_Y
    for idx, yv in enumerate(ys):
        dut.y_valid.value = 1
        dut.y_data.value = yv & 0xFFFF
        dut.dp_y_ready.value = 0 if (backpressure and idx == 0) else 1
        while True:
            await ReadOnly()
            hs = int(dut.y_valid.value) == 1 and int(dut.y_ready.value) == 1
            await RisingEdge(dut.clk)
            if hs:
                break
            dut.dp_y_ready.value = 1
    dut.y_valid.value = 0

    # ST_FWD (optionally test start/w_wr_en ignored while busy==1)
    if try_busy_start_and_wr:
        dut.start.value = 1
        dut.w_wr_en.value = 1
        dut.w_wr_addr.value = 0
        dut.w_wr_data.value = 0x1234
        await ReadOnly()
        assert int(dut.busy.value) == 1 and int(dut.dp_w_wr_en.value) == 0
        await Timer(1, unit="ns")
    dut.fwd_done.value = 1
    dut.fwd_in_sat.value = int(bool(sample.get("fwd_sat", False)))
    await RisingEdge(dut.clk)
    dut.start.value = 0
    dut.w_wr_en.value = 0
    dut.fwd_done.value = 0
    dut.fwd_in_sat.value = 0

    # ST_EMIT_PRED
    got_preds: list[int] = []
    for idx, pv in enumerate(preds):
        dut.fwd_out_valid.value = 1
        dut.fwd_out_data.value = pv & 0xFFFF
        dut.pred_ready.value = 0 if (backpressure and idx == 0) else 1
        while True:
            await ReadOnly()
            hs = int(dut.pred_valid.value) == 1 and int(dut.pred_ready.value) == 1
            if hs:
                got_preds.append(int(dut.pred_data.value))
            await RisingEdge(dut.clk)
            if hs:
                break
            dut.pred_ready.value = 1
    dut.fwd_out_valid.value = 0

    # ST_LOSS
    dut.loss_in_valid.value = 1
    dut.loss_in_data.value = loss_val & 0xFFFF
    dut.loss_in_sat.value = int(bool(sample.get("loss_sat", False)))
    dut.loss_ready.value = 0 if backpressure else 1
    await RisingEdge(dut.clk)
    dut.loss_in_valid.value = 0
    dut.loss_in_sat.value = 0
    while True:
        await ReadOnly()
        lv = int(dut.loss_valid.value) == 1
        if lv and int(dut.loss_ready.value) == 1:
            got_loss = int(dut.loss_data.value)
            await RisingEdge(dut.clk)
            break
        await RisingEdge(dut.clk)
        dut.loss_ready.value = 1

    # ST_BWD
    dut.bwd_done.value = 1
    dut.bwd_in_sat.value = int(bool(sample.get("bwd_sat", False)))
    dut.bwd_grad_abs_max.value = int(sample.get("grad_abs_max", 0)) & 0xFFFF  # type: ignore[arg-type]
    await RisingEdge(dut.clk)
    dut.bwd_done.value = 0
    dut.bwd_in_sat.value = 0

    # ST_WG
    dut.wg_done.value = 1
    dut.wg_in_sat.value = int(bool(sample.get("wg_sat", False)))
    await RisingEdge(dut.clk)
    dut.wg_done.value = 0
    dut.wg_in_sat.value = 0

    # ST_MOM (if enabled)
    if use_momentum:
        dut.mom_done.value = 1
        dut.mom_in_sat.value = int(bool(sample.get("mom_sat", False)))
        await RisingEdge(dut.clk)
        dut.mom_done.value = 0
        dut.mom_in_sat.value = 0

    # ST_OPT
    dut.opt_done.value = 1
    dut.opt_in_sat.value = int(bool(sample.get("opt_sat", False)))
    dut.opt_zero_upd_cnt.value = int(sample.get("zero_update_count", 0)) & 0xFFFF  # type: ignore[arg-type]
    dut.opt_w_chg_cnt.value = int(sample.get("weight_change_count", 0)) & 0xFFFF  # type: ignore[arg-type]
    await RisingEdge(dut.clk)
    dut.opt_done.value = 0
    dut.opt_in_sat.value = 0

    # ST_REPLAY
    rep_writes: list[int] = []
    dut.rep_wr_ready.value = int(bool(sample.get("rep_wr_ready", True)))
    dut.rep_full.value = int(bool(sample.get("rep_full", False)))
    await ReadOnly()
    if replay_en and int(dut.rep_wr_valid.value) == 1 and int(dut.rep_wr_ready.value) == 1:
        rep_writes.append(int(dut.rep_wr_data.value))
    await RisingEdge(dut.clk)
    dut.rep_wr_ready.value = 1
    dut.rep_full.value = 0

    # ST_POLICY
    dut.pc_sample_ready.value = 1
    dut.pc_policy_changed.value = int(bool(sample.get("pc_policy_changed", False)))
    dut.pc_error.value = int(bool(sample.get("pc_error", False)))
    await ReadOnly()
    assert int(dut.pc_sample_valid.value) == 1
    telem = (
        int(dut.pc_loss_value.value),
        int(dut.pc_grad_abs_max.value),
        int(dut.pc_saturation_count.value),
        int(dut.pc_zero_update_count.value),
        int(dut.pc_weight_change_count.value),
    )
    await RisingEdge(dut.clk)
    dut.pc_policy_changed.value = 0
    dut.pc_error.value = 0

    return got_preds, got_loss, rep_writes, telem


async def _run_pass_and_check(
    dut,
    ref: TrainControllerRef,
    samples: list[dict[str, object]],
    *,
    backpressure: bool = False,
    try_busy_start_and_wr: bool = False,
) -> None:
    exp = ref.run_pass(samples)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    all_preds: list[list[int]] = []
    all_losses: list[int] = []
    all_reps: list[int] = []
    all_telem: list[tuple[int, int, int, int, int]] = []

    for s_idx, s in enumerate(samples):
        gp, gl, gr, gt = await _drive_sample(
            dut,
            s,
            in_dim=ref.in_dim,
            out_dim=ref.out_dim,
            use_momentum=ref.use_momentum,
            replay_en=ref.replay_en,
            backpressure=backpressure,
            try_busy_start_and_wr=(try_busy_start_and_wr and s_idx == 0),
        )
        all_preds.append(gp)
        all_losses.append(gl)
        all_reps.extend(gr)
        all_telem.append(gt)
        if s_idx < len(samples) - 1:
            await ReadOnly()
            assert int(dut.done.value) == 0, "done must not assert before final batch sample"
            await Timer(1, unit="ns")

    # ST_DONE -> done pulse on next rising edge
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.done.value) == 1
    assert all_preds == exp["preds"]
    assert all_losses == exp["losses"]
    assert all_reps == exp["replay_writes"]
    assert all_telem == exp["telemetry"]
    assert bool(int(dut.fwd_sat_flag.value)) is exp["fwd_sat_flag"]
    assert bool(int(dut.bwd_sat_flag.value)) is exp["bwd_sat_flag"]
    assert bool(int(dut.opt_sat_flag.value)) is exp["opt_sat_flag"]
    assert bool(int(dut.replay_full_flag.value)) is exp["replay_full_flag"]
    assert bool(int(dut.policy_changed.value)) is exp["policy_changed"]
    assert bool(int(dut.error.value)) is exp["error"]
    await Timer(1, unit="ns")
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.busy.value) == 0 and int(dut.done.value) == 0
    await Timer(1, unit="ns")


@cocotb.test()
async def test_train_ctrl_directed_and_random(dut) -> None:
    """Verify 13-stage schedule, batching, replay, telemetry, flags, reset, and 10k passes."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    nl = int(dut.NUM_LAYERS.value)
    in_d = int(dut.IN_DIM.value)
    hid_d = int(dut.HIDDEN_DIM.value)
    out_d = int(dut.OUT_DIM.value)
    bs = int(dut.BATCH_SIZE.value)

    ref = TrainControllerRef(
        num_layers=nl, in_dim=in_d, hidden_dim=hid_d, out_dim=out_d, batch_size=bs
    )
    await _reset(dut)
    ref.reset()

    # Directed 1: Host weight access out-of-range & simultaneous wr/rd error pulses
    dut.w_wr_en.value = 1
    dut.w_wr_addr.value = ref.total_weights
    await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0
    await ReadOnly()
    assert int(dut.error.value) == 1 and int(dut.dp_w_wr_en.value) == 0
    await RisingEdge(dut.clk)

    dut.w_wr_en.value = 1
    dut.w_wr_addr.value = 0
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0
    dut.w_rd_en.value = 0
    await ReadOnly()
    assert int(dut.error.value) == 1
    await RisingEdge(dut.clk)

    # Directed 2: Independent cfg_valid before start, momentum+replay+saturation+backpressure
    await _configure(
        dut, ref, freeze=False, task_id=2, adapt_en=True, replay_en=True, use_momentum=True
    )
    directed_samples = [
        {
            "x": [100 + i for i in range(in_d)],
            "y": [200 + o for o in range(out_d)],
            "preds": [300 + o for o in range(out_d)],
            "loss_data": 555 + b,
            "fwd_sat": (b == 0),
            "loss_sat": False,
            "bwd_sat": (b == 0),
            "wg_sat": False,
            "mom_sat": (b == 0),
            "opt_sat": False,
            "rep_wr_ready": (b != bs - 1),
            "rep_full": (b == bs - 1),
            "grad_abs_max": 42 + b,
            "zero_update_count": 3,
            "weight_change_count": 7,
            "pc_policy_changed": (b == 0),
            "pc_error": False,
        }
        for b in range(bs)
    ]
    await _run_pass_and_check(
        dut, ref, directed_samples, backpressure=True, try_busy_start_and_wr=True
    )

    # Directed 3: Next pass clears sticky flags + reset during active stage
    await _configure(
        dut, ref, freeze=True, task_id=0, adapt_en=False, replay_en=False, use_momentum=False
    )
    clean_samples = [
        {
            "x": [1] * in_d,
            "y": [2] * out_d,
            "preds": [3] * out_d,
            "loss_data": 10,
        }
        for _ in range(bs)
    ]
    await _run_pass_and_check(dut, ref, clean_samples)

    # Reset mid-pass
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    await _reset(dut)
    ref.reset()

    # Randomized passes: >= 10,000 total sample passes per configuration
    n_target = int(os.environ.get("FT_VEC_COUNT", "10000"))
    n_passes = max(1, (n_target + bs - 1) // bs)
    rng = random.Random(20261129 + nl * 17 + in_d * 7 + bs * 31)

    for p_idx in range(n_passes):
        if p_idx % 10 == 0:
            await _configure(
                dut,
                ref,
                freeze=(rng.random() < 0.2),
                task_id=rng.randrange(4),
                adapt_en=(rng.random() < 0.7),
                replay_en=(rng.random() < 0.5),
                use_momentum=(rng.random() < 0.5),
            )
        samples = [
            {
                "x": [rng.randint(0, 65535) for _ in range(in_d)],
                "y": [rng.randint(0, 65535) for _ in range(out_d)],
                "preds": [rng.randint(0, 65535) for _ in range(out_d)],
                "loss_data": rng.randint(0, 65535),
                "fwd_sat": rng.random() < 0.1,
                "loss_sat": rng.random() < 0.05,
                "bwd_sat": rng.random() < 0.1,
                "wg_sat": rng.random() < 0.1,
                "mom_sat": rng.random() < 0.1,
                "opt_sat": rng.random() < 0.1,
                "rep_wr_ready": rng.random() < 0.9,
                "rep_full": rng.random() < 0.1,
                "grad_abs_max": rng.randint(0, 4000),
                "zero_update_count": rng.randint(0, 200),
                "weight_change_count": rng.randint(0, 200),
                "pc_policy_changed": rng.random() < 0.1,
                "pc_error": rng.random() < 0.02,
            }
            for _ in range(bs)
        ]
        await _run_pass_and_check(dut, ref, samples)
