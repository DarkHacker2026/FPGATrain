# Copyright (c) 2026 FPGATrain contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer


def _build_frame(cmd: int, payload: bytes = b"") -> bytes:
    ln = len(payload)
    body = bytes([cmd, (ln >> 8) & 0xFF, ln & 0xFF]) + payload
    chk = 0
    for b in body:
        chk ^= b
    return b"\xA5" + body + bytes([chk])


async def _uart_send_byte(dut, byte: int, bit_ns: float) -> None:
    dut.uart_rx.value = 0
    await Timer(bit_ns, unit="ns", round_mode="round")
    for i in range(8):
        dut.uart_rx.value = (byte >> i) & 1
        await Timer(bit_ns, unit="ns", round_mode="round")
    dut.uart_rx.value = 1
    await Timer(bit_ns, unit="ns", round_mode="round")


async def _uart_send_frame(dut, frame: bytes, bit_ns: float) -> None:
    for b in frame:
        await _uart_send_byte(dut, b, bit_ns)


async def _uart_recv_byte(dut, bit_ns: float, timeout_bits: int = 2000) -> int:
    for _ in range(timeout_bits * 10):
        if int(dut.uart_tx.value) == 0:
            break
        await Timer(bit_ns / 10.0, unit="ns", round_mode="round")
    else:
        raise TimeoutError("Timed out waiting for UART TX start bit")

    await Timer(bit_ns * 1.5, unit="ns", round_mode="round")
    val = 0
    for i in range(8):
        val |= (int(dut.uart_tx.value) & 1) << i
        await Timer(bit_ns, unit="ns", round_mode="round")
    assert int(dut.uart_tx.value) == 1, "UART TX stop bit was not 1"
    return val


async def _uart_recv_frame(dut, bit_ns: float) -> bytes:
    sync = await _uart_recv_byte(dut, bit_ns)
    assert sync == 0xA5, f"Expected sync 0xA5, got 0x{sync:02x}"
    cmd = await _uart_recv_byte(dut, bit_ns)
    lhi = await _uart_recv_byte(dut, bit_ns)
    llo = await _uart_recv_byte(dut, bit_ns)
    ln = (lhi << 8) | llo
    pay = bytes([await _uart_recv_byte(dut, bit_ns) for _ in range(ln)])
    chk = await _uart_recv_byte(dut, bit_ns)
    exp = cmd ^ lhi ^ llo
    for b in pay:
        exp ^= b
    assert chk == exp, f"Response checksum mismatch: got 0x{chk:02x}, expected 0x{exp:02x}"
    return bytes([sync, cmd, lhi, llo]) + pay + bytes([chk])


@cocotb.test()
async def test_board_reset_and_uart_parser(dut) -> None:
    """Verify reset synchronizer, UART RX/TX (+/-2% baud), glitch/framing, and parser cases."""
    baud = int(os.environ.get("FT_BOARD_BAUD", "3000000"))
    bit_ns = 1e9 / baud

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())  # type: ignore[arg-type]
    dut.rst_n.value = 0
    dut.uart_rx.value = 1

    for _ in range(5):
        await RisingEdge(dut.clk)
        assert int(dut.led.value) & 1 == 0, "mmcm_locked should be 0 during reset"
        assert int(dut.sys_rst_n.value) == 0, "sys_rst_n must stay 0 during reset"

    dut.rst_n.value = 1
    for _ in range(15):
        await RisingEdge(dut.clk)
        if (int(dut.led.value) & 1) == 1 and int(dut.sys_rst_n.value) == 1:
            break
    else:
        raise AssertionError("mmcm_locked / sys_rst_n did not release cleanly")

    # 1. Glitch rejection (< 0.5 bit time low pulse)
    dut.uart_rx.value = 0
    await Timer(bit_ns * 0.2, unit="ns", round_mode="round")
    dut.uart_rx.value = 1
    await Timer(bit_ns * 2.0, unit="ns", round_mode="round")
    assert (int(dut.led.value) >> 2) & 1 == 0, "Glitch should not trigger error LED"

    # 2. Valid PING at +2% baud rate
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, _build_frame(0x01), bit_ns * 0.98)
    rsp = await rx_task
    assert rsp[1] == 0x81 and rsp[4] == 0xAA, f"Unexpected PING rsp: {rsp.hex()}"

    # 3. Valid GET_STATUS at -2% baud rate
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, _build_frame(0x08), bit_ns * 1.02)
    rsp = await rx_task
    assert rsp[1] == 0x88 and (rsp[4] & 1) == 1, f"Unexpected GET_STATUS rsp: {rsp.hex()}"

    # 4. Unknown command (0x7E) -> NACK (0x02)
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, _build_frame(0x7E, b"\x00\x00"), bit_ns)
    rsp = await rx_task
    assert rsp[1] == 0xFF and rsp[4] == 0x02, f"Expected NACK(0x02), got {rsp.hex()}"

    # 5. Bad checksum -> NACK (0x03)
    bad_chk = bytearray(_build_frame(0x01))
    bad_chk[-1] ^= 0xFF
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, bytes(bad_chk), bit_ns)
    rsp = await rx_task
    assert rsp[1] == 0xFF and rsp[4] == 0x03, f"Expected NACK(0x03), got {rsp.hex()}"

    # 6. Bad length (len = 100 > MAX_PAYLOAD=64) -> NACK (0x04)
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, bytes([0xA5, 0x01, 0x00, 100]), bit_ns)
    rsp = await rx_task
    assert rsp[1] == 0xFF and rsp[4] == 0x04, f"Expected NACK(0x04), got {rsp.hex()}"

    # 7. Truncated frame / timeout -> NACK (0x05)
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, bytes([0xA5, 0x01]), bit_ns)
    rsp = await rx_task
    assert rsp[1] == 0xFF and rsp[4] == 0x05, f"Expected NACK(0x05), got {rsp.hex()}"

    # 8. Back-to-back frames
    rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, _build_frame(0x01), bit_ns)
    rsp1 = await rx_task
    rx_task2 = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, _build_frame(0x08), bit_ns)
    rsp2 = await rx_task2
    assert rsp1[1] == 0x81 and rsp2[1] == 0x88

    # 9. Framing error (stop bit = 0)
    dut.uart_rx.value = 0
    await Timer(bit_ns, unit="ns", round_mode="round")
    for _ in range(8):
        dut.uart_rx.value = 1
        await Timer(bit_ns, unit="ns", round_mode="round")
    dut.uart_rx.value = 0  # bad stop bit
    await Timer(bit_ns, unit="ns", round_mode="round")
    dut.uart_rx.value = 1
    await Timer(bit_ns * 2.0, unit="ns", round_mode="round")
    assert (int(dut.led.value) >> 2) & 1 == 1, "Framing error should set error LED"


@cocotb.test()
async def test_board_trainer_integration(dut) -> None:
    """Verify weight/bias RW, RUN_FORWARD, RUN_TRAIN_STEP, lock release, reset, and 1k parity."""
    import random
    import struct

    from fpgatrain import MLPConfig, SimulatedRuntime

    baud = int(os.environ.get("FT_BOARD_BAUD", "3000000"))
    if baud != 3000000:
        return  # Run 1,000-step integration at 3 Mbaud for fast simulation
    bit_ns = 1e9 / baud

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())  # type: ignore[arg-type]
    dut.rst_n.value = 0
    dut.uart_rx.value = 1
    await Timer(50, unit="ns")
    dut.rst_n.value = 1
    for _ in range(15):
        await RisingEdge(dut.clk)
        if (int(dut.led.value) & 1) == 1 and int(dut.sys_rst_n.value) == 1:
            break

    # Board is built with USE_MOMENTUM=0 (plain SGD), so the reference must match; momentum is not covered by this board test.
    cfg = MLPConfig(num_layers=2, in_dim=4, hidden_dim=4, out_dim=3, batch_size=1, use_momentum=False)
    rng = random.Random(20261203)
    flat_w = [rng.randint(-128, 127) for _ in range(28)]
    flat_b = [rng.randint(-64, 63) for _ in range(7)]

    async def send_cmd(cmd: int, payload: bytes = b"") -> bytes:
        rx_task = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
        await _uart_send_frame(dut, _build_frame(cmd, payload), bit_ns)
        return await rx_task

    # 1. Write weights (28 words in 2 chunks of 14) & readback
    for off in (0, 14):
        w_bytes = b"".join(struct.pack(">h", v) for v in flat_w[off : off + 14])
        pay = struct.pack(">H", off) + w_bytes
        rsp = await send_cmd(0x02, pay)
        assert rsp[1] == 0x82
    rd_w: list[int] = []
    for off in (0, 14):
        rsp = await send_cmd(0x03, struct.pack(">HH", off, 14))
        assert rsp[1] == 0x83
        rd_w.extend(struct.unpack(">14h", rsp[4:32]))
    assert rd_w == flat_w, f"Weight readback mismatch: {rd_w} != {flat_w}"

    # 2. Write biases (7 words) & readback
    pay_b = struct.pack(">H", 0) + b"".join(struct.pack(">h", v) for v in flat_b)
    rsp = await send_cmd(0x04, pay_b)
    assert rsp[1] == 0x84
    rsp = await send_cmd(0x05, struct.pack(">HH", 0, 7))
    assert rsp[1] == 0x85
    rd_b = list(struct.unpack(">7h", rsp[4:18]))
    assert rd_b == flat_b, f"Bias readback mismatch: {rd_b} != {flat_b}"

    # 3. Bad checksum on WRITE_WEIGHTS -> NACK(0x03), host_lock released, memory unchanged
    bad = bytearray(_build_frame(0x02, struct.pack(">Hh", 0, 999)))
    bad[-1] ^= 0xFF
    rx_t = cocotb.start_soon(_uart_recv_frame(dut, bit_ns))
    await _uart_send_frame(dut, bytes(bad), bit_ns)
    rsp = await rx_t
    assert rsp[1] == 0xFF and rsp[4] == 0x03
    assert int(dut.host_lock.value) == 0
    rsp = await send_cmd(0x03, struct.pack(">HH", 0, 1))
    assert struct.unpack(">h", rsp[4:6])[0] == flat_w[0]

    # 4. Reset mid-transfer recovers cleanly
    await _uart_send_frame(dut, bytes([0xA5, 0x02, 0x00]), bit_ns)
    dut.rst_n.value = 0
    await Timer(50, unit="ns")
    dut.rst_n.value = 1
    for _ in range(15):
        await RisingEdge(dut.clk)
        if (int(dut.led.value) & 1) == 1 and int(dut.sys_rst_n.value) == 1:
            break
    rsp = await send_cmd(0x01)
    assert rsp[1] == 0x81 and rsp[4] == 0xAA

    # 5. RUN_FORWARD parity check, then 1,000 randomized RUN_TRAIN_STEP comparisons
    with SimulatedRuntime(cfg, backend="python") as rt_py:
        rt_py.load_weights(flat_w)
        rt_py.load_biases(flat_b)
        x0 = [rng.randint(-256, 255) for _ in range(cfg.in_dim)]
        py_pred = rt_py.predict(x0)
        rsp = await send_cmd(0x06, b"".join(struct.pack(">h", v) for v in x0))
        assert rsp[1] == 0x86
        rtl_pred = list(struct.unpack(">3h", rsp[4:10]))
        assert rtl_pred == py_pred, f"FWD mismatch: {rtl_pred} != {py_pred}"

        # Reset core & reload weights/biases so LFSR & momentum state match fresh Python runtime
        dut.rst_n.value = 0
        await Timer(50, unit="ns")
        dut.rst_n.value = 1
        for _ in range(15):
            await RisingEdge(dut.clk)
            if (int(dut.led.value) & 1) == 1 and int(dut.sys_rst_n.value) == 1:
                break
        for off in (0, 14):
            w_bytes = b"".join(struct.pack(">h", v) for v in flat_w[off : off + 14])
            pay = struct.pack(">H", off) + w_bytes
            assert (await send_cmd(0x02, pay))[1] == 0x82
        assert (await send_cmd(0x04, pay_b))[1] == 0x84

        for step in range(1000):
            x = [rng.randint(-256, 255) for _ in range(cfg.in_dim)]
            y = [rng.randint(-256, 255) for _ in range(cfg.out_dim)]
            r_py = rt_py.train(x, y)
            pay = b"".join(struct.pack(">h", v) for v in (x + y))
            rsp = await send_cmd(0x07, pay)
            assert rsp[1] == 0x87
            vals = list(struct.unpack(">4h", rsp[4:12]))
            exp_pred = r_py["predictions"][0]
            assert vals[:3] == exp_pred, f"step={step} TRAIN pred: {vals[:3]} != {exp_pred}"
            exp_loss = int(round(r_py["losses"][0] * 1024))
            assert vals[3] == exp_loss, f"step={step} TRAIN loss: {vals[3]} != {exp_loss}"
