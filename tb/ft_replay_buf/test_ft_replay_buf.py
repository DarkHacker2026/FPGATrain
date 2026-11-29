# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_replay_buf.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.reference import ReplayBufferRef


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.wr_valid.value = 0
    dut.wr_data.value = 0
    dut.rd_req_valid.value = 0
    dut.rd_addr.value = 0
    dut.rd_rand.value = 0
    dut.rd_ready.value = 1
    dut.count_ready.value = 1
    dut.clear.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _step_buf(
    dut,
    ref: ReplayBufferRef,
    *,
    wr_valid: bool = False,
    wr_data: int = 0,
    rd_req_valid: bool = False,
    rd_addr: int = 0,
    rd_rand: bool = False,
    rd_ready: bool = True,
    clear: bool = False,
) -> tuple[bool, int]:
    dut.wr_valid.value = int(wr_valid)
    dut.wr_data.value = wr_data & ((1 << ref.sample_width) - 1)
    dut.rd_req_valid.value = int(rd_req_valid)
    dut.rd_addr.value = rd_addr
    dut.rd_rand.value = int(rd_rand)
    dut.rd_ready.value = int(rd_ready)
    dut.clear.value = int(clear)

    await ReadOnly()
    wr_acc = int(dut.wr_valid.value) == 1 and int(dut.wr_ready.value) == 1
    rd_acc = int(dut.rd_req_valid.value) == 1 and int(dut.rd_req_ready.value) == 1

    exp_rd_v, exp_rd_d, exp_cnt, exp_full, exp_empty = ref.step(
        wr_valid=wr_acc,
        wr_data=wr_data,
        rd_req_valid=rd_acc,
        rd_addr=rd_addr,
        rd_rand=rd_rand,
        clear=clear,
    )

    await RisingEdge(dut.clk)
    dut.wr_valid.value = 0
    dut.rd_req_valid.value = 0
    dut.clear.value = 0
    await ReadOnly()

    assert int(dut.count.value) == exp_cnt, f"count mismatch: {int(dut.count.value)} != {exp_cnt}"
    assert bool(int(dut.full.value)) is exp_full
    assert bool(int(dut.empty.value)) is exp_empty
    if exp_rd_v:
        assert int(dut.rd_valid.value) == 1
        assert int(dut.rd_data.value) == exp_rd_d, (
            f"rd_data mismatch: {int(dut.rd_data.value)} != {exp_rd_d}"
        )

    await Timer(1, unit="ns")
    return exp_rd_v, exp_rd_d


@cocotb.test()
async def test_replay_buf_directed_and_random(dut) -> None:
    """Verify circular overwrite, read-first collision, LFSR sampling, clear, and 10k ops."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    depth = int(dut.DEPTH.value)
    sw = int(dut.SAMPLE_WIDTH.value)
    lfsr_w = int(dut.LFSR_WIDTH.value)
    seed = int(dut.SEED.value)

    ref = ReplayBufferRef(depth=depth, sample_width=sw, lfsr_width=lfsr_w, seed=seed)
    await _reset(dut)

    # Directed 1: Random read rejected while empty -> 0 LFSR words consumed
    before = ref.prng.words_consumed
    await _step_buf(dut, ref, rd_req_valid=True, rd_rand=True)
    assert ref.prng.words_consumed == before

    # Directed 2: Fill to full + explicit read + random read (1 LFSR word)
    for k in range(depth):
        await _step_buf(dut, ref, wr_valid=True, wr_data=100 + k)
    assert bool(int(dut.full.value)) is True

    before = ref.prng.words_consumed
    await _step_buf(dut, ref, rd_req_valid=True, rd_addr=0, rd_rand=False)
    assert ref.prng.words_consumed == before

    await _step_buf(dut, ref, rd_req_valid=True, rd_rand=True)
    assert ref.prng.words_consumed == before + 1

    # Directed 3: Read/write same-address collision (read-first returns old data) + overwrite
    await _step_buf(
        dut, ref, wr_valid=True, wr_data=999, rd_req_valid=True, rd_addr=0, rd_rand=False
    )

    # Directed 4: Backpressure on rd_ready=0 blocks new rd_req_ready
    dut.rd_ready.value = 0
    await _step_buf(dut, ref, rd_req_valid=True, rd_addr=1, rd_ready=False)
    await ReadOnly()
    assert int(dut.rd_valid.value) == 1 and int(dut.rd_req_ready.value) == 0
    await Timer(1, unit="ns")
    dut.rd_ready.value = 1
    await RisingEdge(dut.clk)

    # Directed 5: Clear resets count/flags
    await _step_buf(dut, ref, clear=True)
    assert bool(int(dut.empty.value)) is True and int(dut.count.value) == 0

    # 10,000 randomized operations
    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + depth * 17 + sw * 7 + lfsr_w)
    mask = (1 << sw) - 1
    for i in range(n_rand):
        do_clr = (i % 500 == 499)
        do_wr = rng.random() < 0.6
        do_rd = rng.random() < 0.6
        rd_rand = rng.random() < 0.5
        rd_ready = not (i % 11 == 0)
        await _step_buf(
            dut,
            ref,
            wr_valid=do_wr,
            wr_data=rng.randint(0, mask),
            rd_req_valid=do_rd,
            rd_addr=rng.randrange(depth),
            rd_rand=rd_rand,
            rd_ready=rd_ready,
            clear=do_clr,
        )
