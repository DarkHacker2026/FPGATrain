# FPGATrain

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSES/LICENSE-Apache-2.0.txt)
[![Hardware License: CERN-OHL-P-2.0](https://img.shields.io/badge/Hardware%20License-CERN--OHL--P--2.0-green.svg)](LICENSES/LICENSE-CERN-OHL-P-2.0.txt)
[![Status: v0.1.0-rc1](https://img.shields.io/badge/Status-v0.1.0--rc1-brightgreen.svg)](docs/roadmap.md)

**FPGATrain** is an open-source, Python-first toolkit and reusable Verilog-2001 RTL library for **bit-exact, parameterizable, low-precision on-chip neural-network training and continual adaptation on FPGAs**.

---

## The Problem

Existing FPGA ML toolflows (`hls4ml`, `FINN`, etc.) focus almost exclusively on **inference**. On-chip **training** requires backpropagation, weight-gradient accumulation, optimizer state updates, stochastic rounding, and overflow/saturation control—where small rounding or bit-width mismatches between Python prototypes and RTL silently break convergence.

## The Solution

FPGATrain pairs a **pure-integer, two's-complement Python reference** with **16 parameterized Verilog-2001 RTL modules** (`ft_lfsr` through `ft_mlp_trainer`) under a **0-mismatch verification contract** in `cocotb` and Verilator. No FPGA board or vendor synthesis tool is required for the default Python or Verilator simulation workflows.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/DarkHacker2026/FPGATrain.git
cd FPGATrain
pip install -e .
fpgatrain --version
```

### 2. Run Training & Benchmarks (CLI)

```bash
fpgatrain train --config examples/small_mlp.json --output results.json --steps 5
fpgatrain benchmark --config examples/small_mlp.json --output benchmark.json
```

### 3. Run Training & Prediction (Python Runtime)

```python
from fpgatrain import MLPConfig, SimulatedRuntime

cfg = MLPConfig()  # Promoted v0.1 16-bit fixed-point stochastic-rounding default

with SimulatedRuntime(cfg, backend="python") as rt:  # or backend="verilator"
    x = [40, -20, 60, -30]
    y = [80, -40, 20]
    pred = rt.predict(x)
    res = rt.train(x, y)
    print(res["backend"], res["predictions"], res["losses"], res["flags"])
```

---

## Terminal Demo

```text
$ fpgatrain --version
fpgatrain 0.1.0rc1

$ fpgatrain train --config examples/small_mlp.json --output results.json --steps 5
Training complete: steps=5 final_loss=0.000000 sat_count=0 zero_upd_rate=0.0000 -> results.json

$ fpgatrain benchmark --config examples/small_mlp.json --output benchmark.json
Benchmark complete: 748.50 samples/sec (1.34 ms/step, total 0.0267s, cycles/pass=668) -> benchmark.json
```

---

## Verification Status

| Check | Status | Scope |
|---|---|---|
| `pytest` suite | **56 passed** | Public API, CLI, fixed-point, stochastic rounding, runtime, benchmarks, FuseSoC |
| `cocotb` + Verilator 5.054 | **0 mismatches** | All 16 RTL modules (`ft_lfsr` .. `ft_mlp_trainer`) |
| Randomized runtime comparisons | **1,000 Python + 1,000 Verilator** | 0 mismatches (`SimulatedRuntime` vs `MlpTrainerRef`) |
| Verilator `-Wall` lint | **0 warnings/errors** | All 16 RTL modules |
| Benchmark matrix | **72 / 72 BitExact = PASS** | `NUM_LAYERS in {1,2} x B in {1,2,4} x P in {1,2,4} x MOM x REP` |
| Static checks | **PASS** | `mypy` (49 files), `ruff`, `check_docs.py`, `check_licenses.py` |

---

## Benchmark Summary (Verilator 5.054 + Python 3.12)

> **Scale & Provenance Note:** The 72-configuration matrix below uses tiny **4-wide layers** (`4->4` and `4->4->4`), and the `100 MHz` throughput numbers are **cycle-count projections** (not place-and-route Fmax). The `784-64-10` MNIST accuracy result (`94.61%` in [`docs/results.md`](docs/results.md)) is **Python-reference only**; see [What Is Verified / What Is Not Verified](#what-is-verified--what-is-not-verified) for RTL verification scope.

Selected points from the 72-configuration sweep ([full table](docs/artifacts/phase3/benchmark_summary.md) | [JSON](docs/artifacts/phase3/benchmark_matrix.json)):

| Config (`4->4` / `4->4->4`) | Cycles/Pass | Cycles/Sample | Cyc/ParamUpd | Projected Pred/s @ 100 MHz | Sim Pred/s (Verilator) | On-Chip (B) | Bit-Exact |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `L1_B1_P1_mom0_rep0` | 264 | 264.0 | 13.20 | 378,788 | 9,472.1 | 127 | PASS |
| `L1_B1_P4_mom0_rep0` | 240 | 240.0 | 12.00 | 416,667 | 9,741.2 | 127 | PASS |
| `L2_B1_P1_mom0_rep0` | 478 | 478.0 | 11.95 | 209,205 | 5,425.8 | 222 | PASS |
| `L2_B1_P4_mom0_rep0` | 430 | 430.0 | 10.75 | 232,558 | 5,574.3 | 222 | PASS |
| `L2_B4_P4_mom1_rep1` | 2,839 | 709.8 | 17.74 | 140,894 | 3,499.8 | 222 | PASS |

---

## Architecture

```mermaid
flowchart LR
    subgraph PY["Python Toolkit (src/fpgatrain + model/)"]
        direction TB
        CLI["CLI & Public API\n(cli.py, api.py, config.py)"]
        RT["SimulatedRuntime\n(python | verilator)"]
        REF["MlpTrainerRef\n(Bit-Exact Fixed-Point)"]
        BENCH["Benchmark & Parity\n(benchmarks.py, 56 tests)"]
        CLI --> RT --> REF
        BENCH --> REF
    end

    subgraph RTL["Verilog-2001 Core (rtl/ft_mlp_trainer.v)"]
        direction TB
        CTRL["Control & Continual Learning\n(ft_train_ctrl, ft_task_gate, ft_replay_buf)"]
        FWD["Forward & Loss\n(ft_dense_fwd + acc_pipe_reg, ft_relu, ft_loss_grad)"]
        BWD["Backward & Optimizer\n(ft_dense_bwd + tile_base_q/gout_rd_q, ft_sgd_update)"]
        MEM["On-Chip BRAM (135/135 @ mnist_scale)\n(u_w_shadow_ram 7-bank + w_sh_rdata_r, u_vw_ram)"]
        PRNG["7x Isolated 16-bit LFSRs\n(ft_lfsr, ft_stoch_round, ft_pow2_scale)"]
        CTRL --> FWD --> BWD
        MEM --> FWD
        MEM --> BWD
        BWD --> MEM
        PRNG -.-> FWD
        PRNG -.-> BWD
    end

    subgraph BRD["Nexys A7-100T Wrapper (rtl/board/)"]
        direction TB
        CLK["ft_clk_gen & ft_reset_sync\n(100 MHz MMCM)"]
        UART["UART PHY & Parser\n(ft_uart_rx/tx, ft_cmd_parser)"]
        TOP["ft_board_top (USE_MOMENTUM=0)\nsmall: +0.040 ns @ 100 MHz | mnist: -0.846 ns (~92.2 MHz)"]
        CLK --> TOP
        UART <--> TOP
    end

    RT -->|"Verilator C++ / cocotb"| RTL
    BENCH -.->|"0-mismatch parity (4x4x3 to 784x128x10)"| BWD
    TOP <-->|"Host W/B + 1k-step UART parity"| CTRL
```

---

## What Is Verified / What Is Not Verified

### Verified in `v0.1.0-rc1`
- Bit-exact integer fixed-point arithmetic across Python (`MlpTrainerRef`) and all 16 Verilog-2001 RTL modules (`cocotb` + Verilator 5.054, 0 mismatches).
- End-to-end `ft_mlp_trainer` across `NUM_LAYERS in {1, 2}`, `BATCH_SIZE in {1, 2, 4}`, `P in {1, 2, 4}`, `USE_BIAS in {0, 1}`, `USE_MOMENTUM in {0, 1}`, and `REPLAY_EN in {0, 1}`.
- FuseSoC core (`fpgatrain:lib:ft_cores:0.1.0`) `lint` and `sim` targets under Verilator without board-specific dependencies.
- `pip install .`, `pip install -e .`, `fpgatrain` CLI, and `SimulatedRuntime` (`python` and `verilator` backends).

### Intentionally Not Verified / Deferred Beyond `v0.1`
- **FPGA hardware deployment (`backend="fpga"`):** Raises `NotImplementedError` in `v0.1`. Physical board UART/AXI drivers, Vivado/Yosys synthesis LUT/FF/BRAM/DSP reports, Fmax timing closure, and board power/energy measurements are scheduled for Phases 4–6.

---

## FuseSoC Integration

```bash
fusesoc --cores-root . core show fpgatrain:lib:ft_cores
fusesoc --cores-root . run --target=lint fpgatrain:lib:ft_cores
fusesoc --cores-root . run --target=sim fpgatrain:lib:ft_cores
```

---

## Vivado synthesis results

- **Target FPGA:** AMD Artix-7 (`xc7a100tcsg324-1`, `Vivado v.2025.2`, `100 MHz` generic clock)
- **`small_regression` (`4->4->3`):** `IMPLEMENTED (Vivado)` — `2,298` LUTs (`3.62%`), `2,597` FFs (`2.05%`), `8` DSPs (`3.33%`), `0` BRAM, `WNS = +0.039 ns` (meets `100 MHz`), `0.112 W` estimated power.
- **`mnist_scale` (`784->128->10`):** `IMPLEMENTED (Vivado)` — `135/135` BRAM (`100.00%`), `WNS = -0.846 ns` (`TNS = -60.893 ns`) at `100 MHz` (`~92.2 MHz` est. Fmax on `xc7a100tcsg324-1`, Vivado reports only; 100 MHz not met).
- **Details:** See [`docs/vivado_results.md`](docs/vivado_results.md) and [`reports/vivado/summary.md`](reports/vivado/summary.md). These are Vivado estimates, not measured board performance.

---

## Roadmap & Community

- **Roadmap:** See [`docs/roadmap.md`](docs/roadmap.md) for v0.1 through Phase 4+ FPGA hardware runtime & board synthesis milestones.
- **GitHub Discussions:** Questions, ideas, and feature requests are welcome in [GitHub Discussions](https://github.com/DarkHacker2026/FPGATrain/discussions).
- **Documentation:** [Python API](docs/python_api.md) | [RTL Reference](docs/rtl_reference.md) | [Reproducibility](docs/reproducibility.md) | [Benchmarks](docs/benchmarks.md) | [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md) | [Changelog](CHANGELOG.md)
