# Reproducibility Guide

FPGATrain is engineered for **bit-exact reproducibility** across Python reference execution, Verilator RTL simulation, and generated RTL bundles.

## 1. Deterministic Environment (Docker)

All verification, lint, and simulation results are reproducible using the pinned Docker environment:

```bash
docker build -t fpgatrain-verify .
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify make verify
```

## 2. Python Reference & Runtime Determinism

- Fixed-point arithmetic uses pure Python `int` two's-complement semantics (no `float` in the training datapath).
- Stochastic rounding uses explicit `ft_lfsr` PRNG streams seeded from `MLPConfig.seed` (`0xA5A5` default).
- Running `SimulatedRuntime(cfg, backend="python")` or `SimulatedRuntime(cfg, backend="verilator")` with the same `seed`, `weights`, `biases`, and `(x, y)` inputs produces bit-identical predictions, losses, flags, and updated weights.

## 3. Reproducible RTL Generation

```bash
fpgatrain generate-rtl --config examples/configs/v01_default.json --output rtl_out/
```

`generate_rtl()` writes all 17 RTL files, a configuration-bound `fpgatrain.core`, and `manifest.json` with SHA-256 checksums. Running it twice on the same configuration produces byte-for-byte identical outputs.

## 4. Benchmark Matrix Reproduction

```bash
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c \
  "PYTHONPATH=src python scripts/run_benchmarks.py --suite matrix --mode verilator --passes-ref 16 --passes-sim 16"
```

All non-timing fields in `docs/artifacts/phase3/benchmark_matrix.json` (cycle counts, parameter counts, on-chip memory bytes, predictions, losses, flags, and bit-exact checks) are deterministic across runs.
