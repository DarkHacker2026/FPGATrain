# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_lfsr.v."""

from __future__ import annotations

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from fpgatrain.quant import LfsrPrng


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.seed_load.value = 0
    dut.seed_val.value = 0
    dut.word_ready.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()


@cocotb.test()
async def test_lfsr_sequence_and_edge_cases(dut) -> None:
    """Verify exact Python/RTL match, 0-seed fallback, backpressure, and 10k sequence."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    width = int(dut.LFSR_WIDTH.value)
    seed = int(dut.SEED.value) & ((1 << width) - 1)
    prng = LfsrPrng(width=width, seed=seed)

    await _reset(dut)
    assert int(dut.word_valid.value) == 1, "word_valid must be 1 outside reset"
    assert int(dut.rand_out.value) == prng.state, "0-cycle latency first word mismatch"

    # 1. Exact 16-word sequence
    await RisingEdge(dut.clk)
    dut.word_ready.value = 1
    for step in range(16):
        await ReadOnly()
        got = int(dut.rand_out.value)
        exp = prng.next_word()
        assert got == exp, f"16-word mismatch at step {step}: got={got:#x} exp={exp:#x}"
        await RisingEdge(dut.clk)

    # Hold word_ready=0 for 5 cycles -> state must remain frozen
    dut.word_ready.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()
    frozen_val = int(dut.rand_out.value)
    for _ in range(5):
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.rand_out.value) == frozen_val, "LFSR advanced while word_ready=0"

    # 2. Seed load with zero falls back to 1 (even during word_ready=0)
    await RisingEdge(dut.clk)
    dut.seed_load.value = 1
    dut.seed_val.value = 0
    await RisingEdge(dut.clk)
    dut.seed_load.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.rand_out.value) == 1, "Zero seed_load must fall back to 1"

    # 3. Reset during backpressure restores SAFE_SEED (1 if SEED==0)
    await RisingEdge(dut.clk)
    dut.word_ready.value = 0
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.word_valid.value) == 0, "word_valid must be 0 during reset"
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()
    prng.reset()
    assert int(dut.rand_out.value) == prng.state, "Reset during backpressure failed"

    # 4. Exact 10,000-word sequence against Python LfsrPrng
    await RisingEdge(dut.clk)
    dut.word_ready.value = 1
    mismatches = 0
    for _ in range(10000):
        await ReadOnly()
        got = int(dut.rand_out.value)
        exp = prng.next_word()
        if got != exp:
            mismatches += 1
            break
        await RisingEdge(dut.clk)
    assert mismatches == 0, "10,000-word LFSR mismatch"


@cocotb.test()
async def test_lfsr_directed_reset_and_stall(dut) -> None:
    """Verify LFSR holds state during stalls (word_ready==0) and resets cleanly."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    width = int(dut.LFSR_WIDTH.value)
    seed_param = int(dut.SEED.value)
    prng = LfsrPrng(width=width, seed=seed_param)

    dut.rst.value = 1
    dut.seed_load.value = 0
    dut.seed_val.value = 0
    dut.word_ready.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.word_valid.value) == 0
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    await ReadOnly()

    held_val = int(dut.rand_out.value)
    assert held_val == prng.state

    # Stall for 8 cycles: rand_out must not advance
    for _ in range(8):
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.rand_out.value) == held_val

    # Resume and verify next 16 words match Python LfsrPrng
    await RisingEdge(dut.clk)
    dut.word_ready.value = 1
    for _ in range(16):
        await ReadOnly()
        assert int(dut.rand_out.value) == prng.next_word()
        await RisingEdge(dut.clk)
