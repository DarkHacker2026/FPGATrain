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
fpgatrain 0.1.0.dev0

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
flowchart TB
    subgraph SW["Python Toolkit (src/fpgatrain)"]
        API["Public API & CLI (api.py, cli.py)"]
        RT["Runtime Abstraction (SimulatedRuntime: python | verilator)"]
        REF["Bit-Exact Reference (MlpTrainerRef, fixed_point, stochastic)"]
        BENCH["Benchmark Harness (benchmarks.py)"]
    end

    subgraph HW["Verilog-2001 RTL (rtl/ & fpgatrain.core)"]
        TOP["ft_mlp_trainer"]
        CTRL["ft_train_ctrl + ft_task_gate + ft_precision_ctl + ft_replay_buf"]
        FWD["ft_dense_fwd (P lanes) + ft_relu + ft_fx_mac"]
        LOSS["ft_loss_grad"]
        BWD["ft_dense_bwd (P lanes) + ft_relu_grad"]
        OPT["ft_momentum + ft_sgd_update + ft_pow2_scale"]
        RNG["ft_lfsr + ft_stoch_round"]
    end

    API --> RT
    RT -->|"backend='python'"| REF
    RT -->|"backend='verilator'"| TOP
    BENCH --> REF
    BENCH --> TOP
    TOP --> CTRL
    TOP --> FWD
    TOP --> LOSS
    TOP --> BWD
    TOP --> OPT
    TOP --> RNG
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

## Roadmap & Community

- **Roadmap:** See [`docs/roadmap.md`](docs/roadmap.md) for v0.1 through Phase 4+ FPGA hardware runtime & board synthesis milestones.
- **GitHub Discussions:** Questions, ideas, and feature requests are welcome in [GitHub Discussions](https://github.com/DarkHacker2026/FPGATrain/discussions).
- **Documentation:** [Python API](docs/python_api.md) | [RTL Reference](docs/rtl_reference.md) | [Reproducibility](docs/reproducibility.md) | [Benchmarks](docs/benchmarks.md) | [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md) | [Changelog](CHANGELOG.md)
