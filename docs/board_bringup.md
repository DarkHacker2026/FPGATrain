# Phase 5: Board Bring-Up Plan (`xc7a100tcsg324-1`)

> **Disclaimer:** This document is a hardware bring-up plan. No board-measured results are claimed until real hardware has been programmed and tested.

## 1. Target Board & Hardware Interfaces

- **Target FPGA Part:** `xc7a100tcsg324-1`
- **Primary Target Board:** **Digilent Nexys A7-100T** (exact `xc7a100tcsg324-1` part; the Arty A7-100T uses `xc7a100ticsg324-1L` in the same `csg324` package).
- **Clock Source:** On-board 100 MHz crystal oscillator (`CLK100MHZ`, pin `E3`, `LVCMOS33`).
- **Reset Source:** Active-low push-button (`CPU_RESETN`, pin `C12`, `LVCMOS33`), debounced and synchronized to the locked system clock.
- **Host Interface Options:**
  - **Primary (Bring-Up):** On-board FT2232HQ USB-UART bridge (`UART_TXD_IN` / `C4`, `UART_RXD_OUT` / `D4`, `LVCMOS33`), 115200–921600+ baud, 8N1, simple framed packet protocol (write weight, write bias, write input/target, run forward/train, readback).
  - **Secondary (High-Throughput):** Pmod SPI slave or FT2232H synchronous FIFO / USB-SPI adapter if faster MNIST weight/sample streaming is required.
- **Status / Debug I/O:** On-board LEDs for `mmcm_locked`, `busy`, `fwd_sat`, `bwd_sat`, `opt_sat`, and a 1 Hz clock-heartbeat divider.

## 2. Staged Bring-Up Plan

1. **Top-Level Board Wrapper (`ft_board_top.v`):**
   - Instantiates an Artix-7 MMCM/PLL (`MMCME2_BASE` / Clocking Wizard) fed by `CLK100MHZ` (`E3`).
   - Holds `ft_mlp_trainer` in reset (`rst_n = 0`) until `mmcm_locked` is asserted and `CPU_RESETN` is released, using a 2-FF reset synchronizer.
   - Connects a lightweight UART/SPI command-parser FSM to `ft_mlp_trainer` host ports (`w_wr_*`, `w_rd_*`, `b_wr_*`, `b_rd_*`, `x_*`, `y_*`, `cmd_*`).
2. **Stage 5A — `small_regression` (`4->4->3`, `P=1`) at 100 MHz:**
   - Uses a 100 MHz MMCM output (matches verified Vivado `WNS = +0.039 ns`).
   - Run the smoke-test suite below over UART and verify bit-exactness against Python golden vectors (`build/golden/`).
3. **Stage 5B — `mnist_scale` (`784->128->10`, `P=1`) at <= 70 MHz:**
   - Uses a **70 MHz or lower** MMCM/PLL output (e.g., `66.67 MHz` or `70.0 MHz`), matching the characterized `~70.8 MHz` Fmax (`WNS = -4.107 ns` at 100 MHz).
   - Keep `100 MHz` in Vivado OOC reports as the honest unmet target; do not add false paths or multicycle constraints.
4. **Hardware Smoke Tests (Compared Against Python Golden Vectors):**
   - **Weight & Bias Load + Readback:** Write known weights/biases, read back via `w_rd_*` / `b_rd_*`, and verify 100% match.
   - **Forward Pass:** Load input `x`, issue `CMD_FWD`, and compare predicted logits against Python golden vectors.
   - **Single Training Step:** Load `(x, y)`, issue `CMD_TRAIN`, read back updated weights/biases and saturation/loss flags, and compare bit-for-bit against Python golden vectors.

## 3. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Host Bandwidth for MNIST** | `mnist_scale` has `101,632` 16-bit weights (~203 KB). At 115200 baud, a full load takes ~18 s; 10,000 samples would take minutes. | Use 921600+ baud UART for bring-up, or move to Pmod SPI / USB-FIFO for bulk MNIST runs. |
| **BRAM Utilization (`135/135`)** | `mnist_scale` uses 100% of `xc7a100t` BRAMs, leaving 0 BRAMs for large host-interface FIFOs. | Keep the UART/SPI command bridge register-based (1-word holding registers + backpressure), using LUT/FFs only. |
| **Clock-Domain Interface** | Crossing between `CLK100MHZ` and a 70 MHz MMCM clock or asynchronous UART RX/TX can cause metastability. | Run both `ft_mlp_trainer` and the UART/SPI bridge on the single MMCM-generated `clk`, with a 2-FF synchronizer on `UART_RX` and `CPU_RESETN`. |
| **Reset Behavior** | Releasing reset before `mmcm_locked` or asynchronously can corrupt FSMs and BRAM state. | Gate `rst_n` with `mmcm_locked & cpu_resetn_sync` and release synchronously on `clk` posedge. |
