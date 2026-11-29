# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_mlp_trainer.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from fpgatrain.reference import MlpTrainerRef


def _s2u(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


def _u2s(val: int, width: int) -> int:
    mask = (1 << width) - 1
    v = val & mask
    if v & (1 << (width - 1)):
        v -= 1 << width
    return v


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
    dut.b_wr_en.value = 0
    dut.b_wr_addr.value = 0
    dut.b_wr_data.value = 0
    dut.b_rd_en.value = 0
    dut.b_rd_addr.value = 0
    dut.rep_rd_req_valid.value = 0
    dut.rep_rd_addr.value = 0
    dut.rep_rd_rand.value = 0
    dut.rep_rd_ready.value = 1


async def _reset(dut) -> None:
    dut.rst.value = 1
    _init_inputs(dut)
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


def _build_ref(dut) -> MlpTrainerRef:
    num_layers = int(dut.NUM_LAYERS.value)
    in_dim = int(dut.IN_DIM.value)
    hidden_dim = int(dut.HIDDEN_DIM.value)
    out_dim = int(dut.OUT_DIM.value)
    p_lanes = int(dut.P.value)
    batch_size = int(dut.BATCH_SIZE.value)
    act_width = int(dut.ACT_WIDTH.value)
    act_frac = int(dut.ACT_FRAC.value)
    weight_width = int(dut.WEIGHT_WIDTH.value)
    weight_frac = int(dut.WEIGHT_FRAC.value)
    grad_width = int(dut.GRAD_WIDTH.value)
    grad_frac = int(dut.GRAD_FRAC.value)
    acc_width = int(dut.ACC_WIDTH.value)
    acc_frac_fwd = int(dut.ACC_FRAC_FWD.value)
    acc_frac_bwd = int(dut.ACC_FRAC_BWD.value)
    opt_state_width = int(dut.OPT_STATE_WIDTH.value)
    opt_state_frac = int(dut.OPT_STATE_FRAC.value)
    loss_width = int(dut.LOSS_WIDTH.value)
    loss_frac = int(dut.LOSS_FRAC.value)
    use_bias = bool(int(dut.USE_BIAS.value))
    scale_2x = bool(int(dut.SCALE_2X.value))
    lr_shift = int(dut.LR_SHIFT.value.to_signed())
    momentum_shift = int(dut.MOMENTUM_SHIFT.value.to_signed())
    rm = int(dut.ROUND_MODE.value)
    rounding = "trunc" if rm == 0 else ("stochastic" if rm == 1 else "round_half_up")
    saturation = bool(int(dut.SATURATE.value))
    adapt_enable = bool(int(dut.ADAPT_ENABLE.value))
    replay_depth = int(dut.REPLAY_DEPTH.value)
    sample_width = int(dut.SAMPLE_WIDTH.value)
    lfsr_width = int(dut.LFSR_WIDTH.value)
    seed = int(dut.SEED.value)
    return MlpTrainerRef(
        num_layers=num_layers,
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        p_lanes=p_lanes,
        batch_size=batch_size,
        act_width=act_width,
        act_frac=act_frac,
        weight_width=weight_width,
        weight_frac=weight_frac,
        grad_width=grad_width,
        grad_frac=grad_frac,
        acc_width=acc_width,
        acc_frac_fwd=acc_frac_fwd,
        acc_frac_bwd=acc_frac_bwd,
        opt_state_width=opt_state_width,
        opt_state_frac=opt_state_frac,
        loss_width=loss_width,
        loss_frac=loss_frac,
        use_bias=use_bias,
        scale_2x=scale_2x,
        lr_shift=lr_shift,
        momentum_shift=momentum_shift,
        rounding=rounding,
        saturation=saturation,
        adapt_enable=adapt_enable,
        replay_depth=replay_depth,
        sample_width=sample_width,
        lfsr_width=lfsr_width,
        seed=seed,
    )


async def _write_weight(dut, ref: MlpTrainerRef, addr: int, val: int) -> None:
    ref.write_weight(addr, val)
    dut.w_wr_en.value = 1
    dut.w_wr_addr.value = addr
    dut.w_wr_data.value = _s2u(val, ref.weight_width)
    await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0


async def _read_weight(dut, ref: MlpTrainerRef, addr: int) -> int:
    dut.w_rd_en.value = 1
    dut.w_rd_addr.value = addr
    await RisingEdge(dut.clk)
    dut.w_rd_en.value = 0
    await RisingEdge(dut.clk)
    assert int(dut.w_rd_valid.value) == 1, f"w_rd_valid=0 for addr={addr}"
    return _u2s(int(dut.w_rd_data.value), ref.weight_width)


async def _write_bias(dut, ref: MlpTrainerRef, addr: int, val: int) -> None:
    ref.write_bias(addr, val)
    dut.b_wr_en.value = 1
    dut.b_wr_addr.value = addr
    dut.b_wr_data.value = _s2u(val, ref.weight_width)
    await RisingEdge(dut.clk)
    dut.b_wr_en.value = 0


async def _read_bias(dut, ref: MlpTrainerRef, addr: int) -> int:
    dut.b_rd_en.value = 1
    dut.b_rd_addr.value = addr
    await RisingEdge(dut.clk)
    dut.b_rd_en.value = 0
    await RisingEdge(dut.clk)
    assert int(dut.b_rd_valid.value) == 1, f"b_rd_valid=0 for addr={addr}"
    return _u2s(int(dut.b_rd_data.value), ref.weight_width)


async def _configure(
    dut,
    ref: MlpTrainerRef,
    *,
    freeze: bool,
    task_id: int,
    adapt_en: bool,
    replay_en: bool,
    use_momentum: bool,
) -> None:
    dut.cfg_valid.value = 1
    dut.freeze.value = int(freeze)
    dut.task_id.value = task_id & 0x3
    dut.adapt_en.value = int(adapt_en)
    dut.replay_en.value = int(replay_en)
    dut.use_momentum.value = int(use_momentum)
    for _ in range(100):
        await RisingEdge(dut.clk)
        if int(dut.cfg_ready.value) == 1:
            break
    else:
        raise TimeoutError("Timed out waiting for cfg_ready")
    dut.cfg_valid.value = 0
    for _ in range(20):
        await RisingEdge(dut.clk)
        if int(dut.cfg_ready.value) == 1:
            break
    else:
        raise TimeoutError("Timed out waiting for cfg_ready==1 (ST_IDLE) after configure")
    ref.configure(
        freeze=freeze,
        task_id=task_id,
        adapt_en=adapt_en,
        replay_en=replay_en,
        use_momentum=use_momentum,
    )


async def _run_pass(
    dut,
    ref: MlpTrainerRef,
    samples: list[tuple[list[int], list[int]]],
    *,
    backpressure: bool = False,
    rng: random.Random | None = None,
) -> tuple[list[list[int]], list[int]]:
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    preds_all: list[list[int]] = []
    losses_all: list[int] = []

    for x_vec, y_vec in samples:
        for xv in x_vec:
            dut.x_valid.value = 1
            dut.x_data.value = _s2u(xv, ref.act_width)
            for _ in range(5000):
                await RisingEdge(dut.clk)
                if int(dut.x_ready.value) == 1:
                    break
            else:
                raise TimeoutError("Timed out waiting for x_ready")
        dut.x_valid.value = 0

        for yv in y_vec:
            dut.y_valid.value = 1
            dut.y_data.value = _s2u(yv, ref.act_width)
            for _ in range(5000):
                await RisingEdge(dut.clk)
                if int(dut.y_ready.value) == 1:
                    break
            else:
                raise TimeoutError("Timed out waiting for y_ready")
        dut.y_valid.value = 0

        sample_preds: list[int] = []
        sample_loss: int | None = None
        for _ in range(5000):
            if backpressure and rng is not None:
                dut.pred_ready.value = rng.randint(0, 1)
                dut.loss_ready.value = rng.randint(0, 1)
            else:
                dut.pred_ready.value = 1
                dut.loss_ready.value = 1
            await RisingEdge(dut.clk)
            if int(dut.pred_valid.value) == 1 and int(dut.pred_ready.value) == 1:
                sample_preds.append(_u2s(int(dut.pred_data.value), ref.act_width))
            if int(dut.loss_valid.value) == 1 and int(dut.loss_ready.value) == 1:
                sample_loss = _u2s(int(dut.loss_data.value), ref.loss_width)
            if len(sample_preds) == ref.out_dim and sample_loss is not None:
                break
        assert len(sample_preds) == ref.out_dim, "Timed out waiting for pred beats"
        assert sample_loss is not None, "Timed out waiting for loss beat"
        preds_all.append(sample_preds)
        losses_all.append(sample_loss)

    dut.pred_ready.value = 1
    dut.loss_ready.value = 1
    done_seen = int(dut.done.value) == 1
    for _ in range(2000):
        if done_seen:
            break
        await RisingEdge(dut.clk)
        if int(dut.done.value) == 1:
            done_seen = True
            break
    assert done_seen, "Timed out waiting for done"
    await RisingEdge(dut.clk)
    return preds_all, losses_all


def _check_lfsr_states(dut, ref: MlpTrainerRef) -> None:
    mask = (1 << ref.lfsr_width) - 1
    assert int(dut.u_lfsr_fwd0.rand_out.value) == (ref.prng_fwd0.state & mask)
    if ref.num_layers == 2:
        assert int(dut.u_lfsr_fwd1.rand_out.value) == (ref.prng_fwd1.state & mask)
        assert int(dut.u_lfsr_bwd1.rand_out.value) == (ref.prng_bwd1.state & mask)
    assert int(dut.u_lfsr_loss.rand_out.value) == (ref.prng_loss.state & mask)
    assert int(dut.u_lfsr_bwd0.rand_out.value) == (ref.prng_bwd0.state & mask)
    assert int(dut.u_lfsr_mom.rand_out.value) == (ref.prng_mom.state & mask)
    assert int(dut.u_lfsr_sgd.rand_out.value) == (ref.prng_sgd.state & mask)


@cocotb.test()
async def test_directed_modes_and_flags(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    ref = _build_ref(dut)
    rng = random.Random(20261129)

    total_w = ref.out0 * ref.in_dim + (ref.out_dim * ref.hidden_dim if ref.num_layers == 2 else 0)
    total_b = ref.out0 + (ref.out_dim if ref.num_layers == 2 else 0)

    for addr in range(total_w):
        await _write_weight(dut, ref, addr, rng.randint(-512, 512))
    if ref.use_bias:
        for addr in range(total_b):
            await _write_bias(dut, ref, addr, rng.randint(-256, 256))

    # Verify host reads match initialized memory
    for addr in range(total_w):
        assert await _read_weight(dut, ref, addr) == ref.read_weight(addr)
    if ref.use_bias:
        for addr in range(total_b):
            assert await _read_bias(dut, ref, addr) == ref.read_bias(addr)

    # 1. Test freeze=1, task_id=0..3, replay_en=1, use_momentum=1, backpressure=True
    for tid in range(4):
        await _configure(
            dut, ref, freeze=(tid == 0), task_id=tid,
            adapt_en=False, replay_en=True, use_momentum=(tid % 2 == 1),
        )
        samples = [
            (
                [rng.randint(-1024, 1024) for _ in range(ref.in_dim)],
                [rng.randint(-1024, 1024) for _ in range(ref.out_dim)],
            )
            for _ in range(ref.batch_size)
        ]
        preds, losses = await _run_pass(dut, ref, samples, backpressure=True, rng=rng)
        res = ref.run_pass(samples)
        assert preds == res["preds"]
        assert losses == res["losses"]
        assert bool(int(dut.fwd_sat_flag.value)) == res["fwd_sat_flag"]
        assert bool(int(dut.bwd_sat_flag.value)) == res["bwd_sat_flag"]
        assert bool(int(dut.opt_sat_flag.value)) == res["opt_sat_flag"]
        assert bool(int(dut.replay_full_flag.value)) == res["replay_full_flag"]
        assert bool(int(dut.error.value)) == res["error"]
        _check_lfsr_states(dut, ref)

    # Check replay readback (deterministic addr=0)
    assert int(dut.rep_count.value) == ref.replay_buf.count
    if int(dut.rep_count.value) > 0:
        dut.rep_rd_req_valid.value = 1
        dut.rep_rd_addr.value = 0
        dut.rep_rd_rand.value = 0
        await RisingEdge(dut.clk)
        dut.rep_rd_req_valid.value = 0
        for _ in range(10):
            await RisingEdge(dut.clk)
            if int(dut.rep_rd_valid.value) == 1:
                break
        assert int(dut.rep_rd_valid.value) == 1
        assert int(dut.rep_rd_data.value) == ref.replay_buf.mem[0]

    # 2. Test saturation flags with extreme values
    for addr in range(total_w):
        await _write_weight(dut, ref, addr, (1 << (ref.weight_width - 1)) - 1)
    await _configure(
        dut, ref, freeze=False, task_id=0, adapt_en=True, replay_en=True, use_momentum=True
    )
    ext_samples = [
        (
            [(1 << (ref.act_width - 1)) - 1 for _ in range(ref.in_dim)],
            [-(1 << (ref.act_width - 1)) for _ in range(ref.out_dim)],
        )
        for _ in range(ref.batch_size)
    ]
    preds, losses = await _run_pass(dut, ref, ext_samples)
    res = ref.run_pass(ext_samples)
    assert preds == res["preds"]
    assert losses == res["losses"]
    assert bool(int(dut.fwd_sat_flag.value)) == res["fwd_sat_flag"]
    assert bool(int(dut.bwd_sat_flag.value)) == res["bwd_sat_flag"]
    assert bool(int(dut.opt_sat_flag.value)) == res["opt_sat_flag"]
    _check_lfsr_states(dut, ref)

    # 3. Test replay buffer fill & replay_full_flag
    while ref.replay_buf.count < ref.replay_depth:
        s = [([100] * ref.in_dim, [200] * ref.out_dim) for _ in range(ref.batch_size)]
        preds, losses = await _run_pass(dut, ref, s)
        res = ref.run_pass(s)
        assert preds == res["preds"] and losses == res["losses"]
    overflow_s = [([100] * ref.in_dim, [200] * ref.out_dim) for _ in range(ref.batch_size)]
    preds, losses = await _run_pass(dut, ref, overflow_s)
    res = ref.run_pass(overflow_s)
    assert res["replay_full_flag"] is True
    assert int(dut.replay_full_flag.value) == 1

    # 4. Test host memory errors: simultaneous wr+rd, out-of-range addr, write while busy
    dut.w_wr_en.value = 1
    dut.w_rd_en.value = 1
    dut.w_wr_addr.value = 0
    dut.w_rd_addr.value = 0
    await RisingEdge(dut.clk)
    dut.w_wr_en.value = 0
    dut.w_rd_en.value = 0
    await RisingEdge(dut.clk)
    assert int(dut.error.value) == 1

    if total_w < (1 << len(dut.w_wr_addr)):
        await _reset(dut)
        ref.reset()
        dut.w_wr_en.value = 1
        dut.w_wr_addr.value = total_w
        await RisingEdge(dut.clk)
        dut.w_wr_en.value = 0
        await RisingEdge(dut.clk)
        assert int(dut.error.value) == 1

    # Reset mid-pass recovery
    await _reset(dut)
    ref.reset()
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    dut.x_valid.value = 1
    dut.x_data.value = 123
    await RisingEdge(dut.clk)
    assert int(dut.busy.value) == 1
    await _reset(dut)
    assert int(dut.busy.value) == 0
    assert int(dut.done.value) == 0


@cocotb.test()
async def test_randomized_end_to_end(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    ref = _build_ref(dut)
    rng = random.Random(0x5A17_0000 + ref.num_layers * 100 + ref.batch_size)

    total_w = ref.out0 * ref.in_dim + (ref.out_dim * ref.hidden_dim if ref.num_layers == 2 else 0)
    total_b = ref.out0 + (ref.out_dim if ref.num_layers == 2 else 0)

    w_lo = -(1 << (ref.weight_width - 1))
    w_hi = (1 << (ref.weight_width - 1)) - 1
    a_lo = -(1 << (ref.act_width - 1))
    a_hi = (1 << (ref.act_width - 1)) - 1

    for addr in range(total_w):
        await _write_weight(dut, ref, addr, rng.randint(max(w_lo, -1024), min(w_hi, 1024)))
    if ref.use_bias:
        for addr in range(total_b):
            await _write_bias(dut, ref, addr, rng.randint(max(w_lo, -512), min(w_hi, 512)))

    n_passes = int(os.environ.get("FT_VEC_COUNT", "10000"))
    for idx in range(n_passes):
        if idx == 0 or rng.random() < 0.15:
            await _configure(
                dut,
                ref,
                freeze=rng.random() < 0.1,
                task_id=rng.randint(0, 3),
                adapt_en=rng.random() < 0.2,
                replay_en=rng.random() < 0.5,
                use_momentum=rng.random() < 0.6,
            )

        samples = [
            (
                [rng.randint(max(a_lo, -2048), min(a_hi, 2048)) for _ in range(ref.in_dim)],
                [rng.randint(max(a_lo, -2048), min(a_hi, 2048)) for _ in range(ref.out_dim)],
            )
            for _ in range(ref.batch_size)
        ]

        preds, losses = await _run_pass(dut, ref, samples)
        res = ref.run_pass(samples)

        assert preds == res["preds"], f"pass={idx} pred mismatch: rtl={preds} ref={res['preds']}"
        assert losses == res["losses"], (
            f"pass={idx} loss mismatch: rtl={losses} ref={res['losses']}"
        )
        assert bool(int(dut.fwd_sat_flag.value)) == res["fwd_sat_flag"], f"pass={idx} fwd_sat"
        assert bool(int(dut.bwd_sat_flag.value)) == res["bwd_sat_flag"], f"pass={idx} bwd_sat"
        assert bool(int(dut.opt_sat_flag.value)) == res["opt_sat_flag"], f"pass={idx} opt_sat"
        assert bool(int(dut.replay_full_flag.value)) == res["replay_full_flag"], (
            f"pass={idx} replay_full"
        )
        assert bool(int(dut.error.value)) == res["error"], f"pass={idx} error"

        if idx < 5:
            _check_lfsr_states(dut, ref)
            for aw in range(total_w):
                rtl_w = await _read_weight(dut, ref, aw)
                ref_w = ref.read_weight(aw)
                assert rtl_w == ref_w, f"pass={idx} w[{aw}] rtl={rtl_w} ref={ref_w}"
            if ref.use_bias:
                for ab in range(total_b):
                    rtl_b = await _read_bias(dut, ref, ab)
                    ref_b = ref.read_bias(ab)
                    assert rtl_b == ref_b, f"pass={idx} b[{ab}] rtl={rtl_b} ref={ref_b}"
        elif idx % 200 == 0 or idx == n_passes - 1:
            _check_lfsr_states(dut, ref)
            addr_w = rng.randrange(total_w)
            assert await _read_weight(dut, ref, addr_w) == ref.read_weight(addr_w), (
                f"pass={idx} weight[{addr_w}] mismatch"
            )
            if ref.use_bias:
                addr_b = rng.randrange(total_b)
                assert await _read_bias(dut, ref, addr_b) == ref.read_bias(addr_b), (
                    f"pass={idx} bias[{addr_b}] mismatch"
                )
