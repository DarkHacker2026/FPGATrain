# FPGATrain

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSES/LICENSE-Apache-2.0.txt)
[![Hardware License: CERN-OHL-P-2.0](https://img.shields.io/badge/Hardware%20License-CERN--OHL--P--2.0-green.svg)](LICENSES/LICENSE-CERN-OHL-P-2.0.txt)
[![Status: Phase 0](https://img.shields.io/badge/Status-Phase%200%20Foundation-orange.svg)](docs/roadmap.md)

**FPGATrain** is an open-source, Python-first toolkit and reusable Verilog-2001 library for **bit-exact, parameterizable, low-precision on-chip neural-network training and continual adaptation on FPGAs**. Unlike inference-only FPGA toolflows, FPGATrain implements the complete training datapath—forward propagation, backpropagation, loss gradients, optimizer updates, hardware stochastic rounding, adaptive precision control, and replay/task gating—with a single bit-exact Python reference model verified step-for-step against RTL in `cocotb` and Verilator.

> **Current Status (Phase 0):** Repository foundation, fixed-point specification, LFSR/stochastic-rounding specification, packaging, and documentation are in place. Production Python arithmetic (Phase 1), RTL cores (Phase 2+), and benchmarks are not yet implemented.

---

## Installation

```bash
# User installation (once released to PyPI)
pip install fpgatrain

# Developer installation from source
git clone https://github.com/<your-org>/fpgatrain.git
cd fpgatrain
pip install -e ".[dev]"
```

Optional extras: `fpgatrain[verify]`, `fpgatrain[vivado]`, `fpgatrain[board]`, `fpgatrain[docs]`.

---

## Quickstart (10 Lines, Target API for v0.1.0)

```python
from fpgatrain import FixedPointConfig, MLP, train

cfg = FixedPointConfig(
    act_width=8, act_frac=4, weight_width=8, weight_frac=4,
    grad_width=12, grad_frac=8, accum_width=20, accum_frac=8,
    optimizer_state_width=16, optimizer_state_frac=8,
    rounding="stochastic", saturation=True, stochastic_seed=0xA5A5, stochastic_lfsr_width=16,
)
model = MLP(layers=[784, 64, 10], activation="relu", loss="softmax_cross_entropy", optimizer="sgd", config=cfg)
result = train(model, dataset="mnist", backend="simulation", steps=1000, batch_size=1, learning_rate=2**-8)
print(result.final_accuracy, result.bit_exact)
```

*(Note: Training API execution is scheduled for Phase 1/Phase 3; currently in Phase 0.)*

---

## Architecture

```text
Python API / CLI (fpgatrain)
  ├── quant/ & reference/   ── Bit-exact two's-complement Python reference
  ├── verify/               ── Golden vectors + cocotb / Verilator harness
  ├── build/ & runtime/     ── FuseSoC / Vivado / Yosys + UART host client
  └── bench/                ── Cycle, resource, and energy reporting
          │
          ▼  (0-mismatch contract: exact width, round-half-to-even, LFSR u < r)
Verilog-2001 RTL (rtl/ft_*.v, synchronous active-high rst)
  └── ft_mlp_trainer
       ├── ft_train_ctrl      (IDLE -> LOAD -> FWD -> LOSS -> BWD -> UPD -> TELEM -> DONE)
       ├── ft_dense_fwd/bwd   (P-parallel ft_fx_mac + inferred BRAM weights)
       ├── ft_relu / _grad
       ├── ft_loss_grad       (MSE exact; LUT/shift softmax cross-entropy)
       ├── ft_sgd_update      (+ optional ft_momentum)
       ├── ft_stoch_round     (+ ft_lfsr, multiword u < r)
       ├── ft_precision_ctl   (integer telemetry & dynamic shift/clip policy)
       └── ft_replay_buf / ft_task_gate (optional continual-learning primitives)
```

See [docs/architecture.md](docs/architecture.md) and [docs/fixed_point_spec.md](docs/fixed_point_spec.md).

---

## Features

| Capability | Details | Status |
|---|---|---|
| Bit-exact fixed-point arithmetic | Signed two's-complement, round-half-to-even, explicit saturation | Specified (Phase 0) |
| Hardware stochastic rounding | Multiword `u < r` LFSR comparator, deterministic seed & consumption | Specified (Phase 0) |
| Reusable Verilog-2001 RTL | `ft_` prefix, synchronous active-high `rst`, valid/ready handshakes, no vendor IP | Planned (Phase 2) |
| End-to-end training & verification | `cocotb` + Verilator bit-exact checks over 1,000+ steps | Planned (Phase 2–3) |
| Adaptive precision & continual learning | `ft_precision_ctl`, `ft_replay_buf`, `ft_task_gate` | Planned (Phase 5) |
| FuseSoC & board deployment | `fpgatrain.core` CAPI2 + UART runtime for Arty A7 | Planned (Phase 4) |

---

## Supported Boards

| Board | Target Part | Status |
|---|---|---|
| Digilent Arty A7-35T (primary) | `xc7a35ticsg324-1L` | `PENDING` (Phase 4) |
| Digilent Arty A7-100T | `xc7a100tcsg324-1` | `PENDING` (Phase 4) |
| Digilent Basys 3 (secondary) | `xc7a35tcpg236-1` | `PENDING` (Phase 4) |
| Simulation-only (Verilator / Icarus) | Host CPU | `PENDING` (Phase 2–3) |

---

## Verification Approach

- **Unit verification:** Every `rtl/ft_*.v` module requires a Python reference, golden vectors, directed edge cases (including `-13, s=2` stochastic rounding and half-to-even ties), randomized backpressure tests, and `cocotb` + Verilator checks with **0 mismatches**.
- **End-to-end verification:** `ft_mlp_trainer` verified for 1,000 bit-exact training steps on a downsized MNIST network (`64-16-10` or `196-32-10`), plus a shorter `784-64-10` scalability smoke run.
- **Representative Python accuracy benchmark:** $\ge 10{,}000$ MNIST training samples and all $10{,}000$ test samples before any `TARGET MET` claim.

---

## Benchmarks

All metrics remain `NOT MEASURED` / `PENDING` until Phases 1–6 execute:

| Backend / Target | Test Accuracy | Steps/s | LUTs / FFs / BRAM / DSP | Energy/Step | Provenance |
|---|---|---|---|---|---|
| Float32 Baseline (PyTorch/NumPy) | `NOT MEASURED` | `NOT MEASURED` | N/A | `NOT MEASURED` | `PENDING` |
| FPGATrain Fixed-Point Python | `NOT MEASURED` | `NOT MEASURED` | N/A | `NOT MEASURED` | `PENDING` |
| FPGATrain RTL Simulation (Verilator) | `NOT MEASURED` | `NOT MEASURED` | N/A | N/A | `PENDING` |
| Arty A7-35T Synthesis / Board | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `PENDING` |

---

## Limitations

- Phase 0 contains specifications, packaging, validation scripts, and CI only—no production training or RTL code is implemented yet.
- Softmax cross-entropy in RTL uses a bounded LUT/shift approximation rather than exact floating-point `exp`, and its exact error bound will be measured and documented in Phase 2.
- Vivado synthesis and physical board power measurements require external Vivado/hardware availability and will be explicitly labeled `NOT MEASURED` if unavailable.

---

## Licensing

FPGATrain uses a clear **dual-license structure**:
- **Apache License 2.0** (`LICENSES/LICENSE-Apache-2.0.txt`): All Python code (`src/`, `model/`), scripts (`scripts/`), tests (`tests/`, `tb/`), documentation (`docs/`), and non-HDL example files.
- **CERN-OHL-P-2.0** (`LICENSES/LICENSE-CERN-OHL-P-2.0.txt`): All Verilog RTL (`rtl/`), board constraints and HDL wrappers (`examples/**/*.v`, `examples/**/*.xdc`), and `fpgatrain.core`.

See [LICENSE](LICENSE) for full details.

---

## Citation

See [CITATION.cff](CITATION.cff).

## Contributing & Roadmap

- Contribution guide: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)
- Decision log: [docs/DECISIONS.md](docs/DECISIONS.md)
- Roadmap: [docs/roadmap.md](docs/roadmap.md)
