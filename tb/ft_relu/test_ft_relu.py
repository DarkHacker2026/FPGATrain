# SPDX-License-Identifier: Apache-2.0
"""cocotb verification suite for rtl/ft_relu.v."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from fpgatrain.reference import relu


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _to_unsigned(val: int, width: int) -> int:
    return val & ((1 << width) - 1)


async def _reset(dut) -> None:
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.out_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def _push_relu(
    dut,
    *,
    x: int,
    width: int,
    stall_in: int = 0,
    stall_out: int = 0,
) -> int:
    for _ in range(stall_in):
        dut.in_valid.value = 0
        await RisingEdge(dut.clk)

    dut.in_valid.value = 1
    dut.in_data.value = _to_unsigned(x, width)
    dut.out_ready.value = 0 if stall_out > 0 else 1

    while True:
        await ReadOnly()
        hs = int(dut.in_valid.value) == 1 and int(dut.in_ready.value) == 1
        await RisingEdge(dut.clk)
        if hs:
            break

    dut.in_valid.value = 0
    rem = stall_out
    while True:
        dut.out_ready.value = 0 if rem > 0 else 1
        await ReadOnly()
        ov = int(dut.out_valid.value) == 1
        if ov and rem == 0:
            out_s = _to_signed(int(dut.out_data.value), width)
            await RisingEdge(dut.clk)
            return out_s
        await RisingEdge(dut.clk)
        if ov and rem > 0:
            rem -= 1


@cocotb.test()
async def test_relu_directed_and_random(dut) -> None:
    """Verify ReLU directed edge cases, reset, backpressure, and 10,000 random vectors."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    width = int(dut.DATA_WIDTH.value)
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1

    await _reset(dut)

    # Directed cases: min, -1, 0, +1, max, with backpressure
    directed = [lo, -1, 0, 1, hi, -42, 42]
    for idx, x in enumerate(directed):
        got = await _push_relu(dut, x=x, width=width, stall_out=2 if idx % 2 == 1 else 0)
        exp = relu([x])[0]
        assert got == exp, f"directed mismatch x={x}: got={got}, exp={exp}"

    # Verify backpressure holds out_valid=1 and in_ready=0 while out_ready=0
    dut.out_ready.value = 0
    dut.in_valid.value = 1
    dut.in_data.value = _to_unsigned(hi, width)
    await RisingEdge(dut.clk)  # accepted into output register
    dut.in_valid.value = 0
    await ReadOnly()
    assert int(dut.out_valid.value) == 1
    assert int(dut.in_ready.value) == 0
    assert _to_signed(int(dut.out_data.value), width) == hi
    await Timer(1, unit="ns")

    # Reset during flight clears out_valid
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await ReadOnly()
    assert int(dut.out_valid.value) == 0
    assert int(dut.in_ready.value) == 1
    await Timer(1, unit="ns")

    # 10,000 randomized comparisons with random input/output backpressure
    n_rand = int(os.environ.get("FT_VEC_COUNT", "10000"))
    rng = random.Random(20261129 + width * 101)
    for i in range(n_rand):
        x = rng.randint(lo, hi)
        s_in = 1 if (i % 7 == 0) else 0
        s_out = 1 if (i % 5 == 0) else 0
        got = await _push_relu(dut, x=x, width=width, stall_in=s_in, stall_out=s_out)
        exp = relu([x])[0]
        assert got == exp, f"rand mismatch idx={i} x={x}: got={got}, exp={exp}"
