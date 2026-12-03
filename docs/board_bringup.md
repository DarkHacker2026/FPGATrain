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

## Step 1 wrapper

> **Disclaimer:** Simulation and Vivado synthesis estimates only; no hardware-measured board results are claimed.

### Protocol

- **Framing:** `[SYNC 0xA5][CMD][LEN_HI][LEN_LO][PAYLOAD...][CHECKSUM]`, where `CHECKSUM` is the byte-wise XOR of `CMD`, `LEN_HI`, `LEN_LO`, and all `PAYLOAD` bytes.
- **Implemented Commands:**
  - `0x01` (`PING`) -> responds `[0xA5][0x81][0x00][0x01][0xAA][CHK]`.
  - `0x08` (`GET_STATUS`) -> responds `[0xA5][0x88][0x00][0x01][status][CHK]` (`status[0]=mmcm_locked`, `status[1]=rx_act`, `status[2]=err_sticky`).
  - `0x02..0x07` (`WRITE_WEIGHTS`, `READ_WEIGHTS`, `WRITE_BIAS`, `READ_BIAS`, `RUN_FORWARD`, `RUN_TRAIN_STEP`) -> `NACK` (`0xFF`, `ERR_UNSUPPORTED = 0x01`).
  - Error codes: `0x02` unknown command, `0x03` bad checksum, `0x04` bad length (`> 64`), `0x05` timeout.

### Pin Table (Digilent Nexys A7-100T, `xc7a100tcsg324-1`)

Source: `Nexys-A7-100T-Master.xdc` & Digilent Nexys A7 Reference Manual.

| Port | Pin | I/O Standard | Function |
|---|---|---|---|
| `clk` | `E3` | `LVCMOS33` | 100 MHz system clock (MRCC, Bank 35) |
| `rst_n` | `C12` | `LVCMOS33` | Active-low `CPU_RESETN` button |
| `uart_rx` | `C4` | `LVCMOS33` | `UART_TXD_IN` (FT2232HQ -> FPGA) |
| `uart_tx` | `D4` | `LVCMOS33` | `UART_RXD_OUT` (FPGA -> FT2232HQ) |
| `led[0]` | `H17` | `LVCMOS33` | `LD0` (`mmcm_locked`) |
| `led[1]` | `K15` | `LVCMOS33` | `LD1` (`rx_act` toggle) |
| `led[2]` | `J13` | `LVCMOS33` | `LD2` (`err_sticky`) |

### Simulation & Vivado Synthesis Results

- **Cocotb (`tests/cocotb/board/test_ft_board_top.py`):** Passed at both `115,200` and `3,000,000` baud with `+/-2%` baud-rate tolerance, covering reset-synchronizer lock gating, glitch rejection, framing error, valid `PING`/`GET_STATUS`, unsupported command `NACK`, bad checksum, bad length, truncated frame timeout, and back-to-back frames.
- **Vivado 2025.2 Synthesis (`ft_board_top`, `xc7a100tcsg324-1`, 100 MHz):** `186` LUTs (`0.29%`), `164` FFs (`0.13%`), `0` BRAMs (`0.00%`), `WNS = +4.237 ns`.

## Step 2 integration (`small_regression` core + UART)

> **Disclaimer:** Simulation and Vivado implementation estimates only; no hardware-measured board results are claimed.

### Payload Formats (Big-Endian 16-Bit)

All 16-bit addresses, counts, and signed fixed-point elements (`Q6.10`) are transmitted big-endian (`HI` byte first, `LO` byte second). Checksum is byte-wise XOR of `[CMD, LEN_HI, LEN_LO, PAYLOAD...]`.

- **`WRITE_WEIGHTS` (`0x02`):** `[ADDR_HI, ADDR_LO, W0_HI, W0_LO, ...]` (`LEN = 2 + 2*N`, `N >= 1`) -> ACK `[0xA5, 0x82, 0x00, 0x00, 0x82]`.
- **`READ_WEIGHTS` (`0x03`):** `[ADDR_HI, ADDR_LO, CNT_HI, CNT_LO]` (`LEN = 4`) -> `[0xA5, 0x83, LEN_HI, LEN_LO, W0_HI, W0_LO, ..., CHK]`.
- **`WRITE_BIAS` (`0x04`):** `[ADDR_HI, ADDR_LO, B0_HI, B0_LO, ...]` (`LEN = 2 + 2*N`, `N >= 1`) -> ACK `[0xA5, 0x84, 0x00, 0x00, 0x84]`.
- **`READ_BIAS` (`0x05`):** `[ADDR_HI, ADDR_LO, CNT_HI, CNT_LO]` (`LEN = 4`) -> `[0xA5, 0x85, LEN_HI, LEN_LO, B0_HI, B0_LO, ..., CHK]`.
- **`RUN_FORWARD` (`0x06`):** `[X0_HI, X0_LO, ...]` (`LEN = 2 * IN_DIM`) -> `[0xA5, 0x86, LEN_HI, LEN_LO, P0_HI, P0_LO, ..., CHK]`.
- **`RUN_TRAIN_STEP` (`0x07`):** `[X0..X_{IN-1}, Y0..Y_{OUT-1}]` (`LEN = 2 * (IN_DIM + OUT_DIM)`) -> `[0xA5, 0x87, LEN_HI, LEN_LO, P0..P_{OUT-1}, LOSS_HI, LOSS_LO, CHK]`.
- **`GET_STATUS` (`0x08`):** `LEN = 0` -> `[0xA5, 0x88, 0x00, 0x01, status, CHK]` (`{core_error, opt_sat, bwd_sat, fwd_sat, done_sticky, core_busy, err_sticky, mmcm_locked}`).
- **Errors (`NACK = 0xFF`):** `0x02` unknown cmd, `0x03` bad checksum, `0x04` bad length, `0x05` timeout, `0x06` core busy. `host_lock` is held across memory transfers and released on completion, error, or timeout; on bad checksum/length, no writes are committed to `u_trainer`.

### Vivado 2025.2 Implementation (`ft_board_top`, `xc7a100tcsg324-1`, 100 MHz)

- **Post-Route Utilization:** `6,625` LUTs (`10.45%`), `3,869` FFs (`3.05%`), `0` BRAMs (`0.00%`), `7` DSPs (`2.92%`).
- **Post-Route Timing:** `WNS = -0.191 ns` (`TNS = -1.099 ns`, `12` failing endpoints, `WHS = +0.008 ns`).
