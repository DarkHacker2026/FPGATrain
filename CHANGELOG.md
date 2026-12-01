# SPDX-License-Identifier: Apache-2.0
# Changelog

All notable changes to **FPGATrain** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0-rc1] — Phase 3 Release Candidate

### Added
- **Hardware Runtime Abstraction (`src/fpgatrain/runtime.py`):** Added `Runtime` ABC and `SimulatedRuntime` supporting `backend="python"` (default) and `backend="verilator"` (persistent interactive Verilator simulation), with `backend="fpga"` raising `NotImplementedError` for v0.1.
- **Public Python API (`src/fpgatrain/api.py`) & CLI (`src/fpgatrain/cli.py`):** Exposed `FixedPointConfig`, `MLPConfig`, `TrainResult`, `train_mlp`, `evaluate_mlp`, `generate_rtl`, and `run_simulation`, plus `fpgatrain` CLI (`--version`, `train`, `evaluate`, `generate-rtl`, `simulate`, `benchmark`).
- **FuseSoC Integration (`fpgatrain.core`):** Board-agnostic FuseSoC core (`fpgatrain:lib:ft_cores:0.1.0`) exposing all 16 verified RTL modules + `ft_pkg.vh`, Verilator `lint`/`sim` targets, and optional generic `synth` target metadata.
- **Benchmark Harness (`src/fpgatrain/benchmarks.py`, `scripts/run_benchmarks.py`):** Deterministic cycle, throughput, and memory-footprint benchmark suite across the 72-point matrix (`NUM_LAYERS in {1,2}`, `BATCH_SIZE in {1,2,4}`, `P in {1,2,4}`, `USE_MOMENTUM in {0,1}`, `REPLAY_EN in {0,1}`).
- **Release Readiness Docs & Examples:** Added `CONTRIBUTING.md`, `SECURITY.md`, `docs/reproducibility.md`, `examples/configs/*.json`, and `examples/end_to_end_quickstart.py`.

### Fixed
- Fixed single-layer power-of-2 host weight/bias decode truncation in `rtl/ft_mlp_trainer.v` (`NUM_LAYERS=1` with `W0_DEPTH=16`).

### Previously Completed (Phases 0–2)
- **Phase 0:** Repository foundation, fixed-point & LFSR specifications, dual licensing (`Apache-2.0` + `CERN-OHL-P-2.0`), CI/Docker setup.
- **Phase 1 / 1c:** Pure-Python bit-exact fixed-point reference (`src/fpgatrain/reference/`), staged precision search, and MNIST validation (`94.61%` test accuracy on 10k subset).
- **Phase 2:** 16 Verilog-2001 RTL modules (`ft_lfsr` .. `ft_mlp_trainer`) verified bit-exact (`0` mismatches) against Python via `cocotb` + Verilator.
