# Python API Reference

> **Status:** `AVAILABLE (v0.1.0-rc1)` — Canonical implementation in [`src/fpgatrain/`](../src/fpgatrain/).

## 1. Public Exports (`fpgatrain`)

### Configuration & Results
- `FixedPointConfig` — Fixed-point widths, fractional bits, rounding (`"stochastic"`, `"nearest"`, `"truncate"`), saturation, and LFSR settings.
- `MLPConfig` — Complete trainer configuration defaulting to the promoted v0.1 hardware configuration (`NUM_LAYERS=2`, `IN_DIM=4`, `HIDDEN_DIM=4`, `OUT_DIM=3`, `P=1`, `BATCH_SIZE=1`, `16-bit` activations/weights/grad/loss, `LR_SHIFT=-7`, `MOMENTUM_SHIFT=1`, `SEED=0xA5A5`). Supports `.validate()`, `.to_dict()`, `.from_dict()`, `.to_json()`, `.from_json()`.
- `TrainResult` — Deterministic, JSON-serializable training output (`steps_run`, `final_loss`, `loss_history`, `sat_count`, `zero_updates`, `total_updates`, `weight_change_count`, `flags`, `weights`, `biases`, `backend`, `predictions`).

### High-Level Functions
- `train_mlp(config=None, dataset=None, steps=1, backend="reference", seed=None) -> TrainResult`
- `evaluate_mlp(config=None, weights=None, inputs=None, targets=None) -> dict`
- `generate_rtl(config=None, output_dir="rtl_gen") -> dict` — Exports all 17 RTL files, a configuration-bound `fpgatrain.core`, and `manifest.json` with SHA-256 checksums.
- `run_simulation(config=None, top="ft_mlp_trainer", test_module=None, vec_count=1, sim="verilator", build_dir=None) -> dict`

### Hardware Runtime Abstraction (`fpgatrain.runtime`)
- `Runtime` — Abstract base class defining `load_weights`, `load_biases`, `train`, `predict`, `reset`, and `close`.
- `SimulatedRuntime(config=None, backend="python", build_root=None)` — Simulator-first runtime:
  - `backend="python"` (default): Bit-exact Python fixed-point reference (`MlpTrainerRef`).
  - `backend="verilator"`: Persistent interactive Verilator RTL simulation of `ft_mlp_trainer`.
  - `backend="fpga"`: Raises `NotImplementedError` in v0.1.

### Benchmark Harness (`fpgatrain.benchmarks`)
- `BenchmarkCase`, `BenchmarkResult`, `default_matrix_cases`, `run_benchmark_case`, `run_benchmark_suite`, `format_benchmark_summary`, `strip_wall_clock_timing`.
