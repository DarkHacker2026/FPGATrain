# FPGATrain Benchmarks (Phase 3 Part 2)

> **Status:** `SIMULATION` + `CPU MEASUREMENT` verified across all 72 parameter/policy sweep points (`BitExact = PASS` on all 72 cases). Synthesis/PnR (`POST-SYNTHESIS ESTIMATE`, `IMPLEMENTED ESTIMATE`) and board power/runtime (`BOARD MEASUREMENT`) remain `PENDING` until Hardware Runtime / Board Synthesis phases.

## 1. Benchmark Methodology & Harness

- **Module:** [`src/fpgatrain/benchmarks.py`](../src/fpgatrain/benchmarks.py)
- **Runner Script:** [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py)
- **CLI Integration:** `fpgatrain benchmark --config config.json --output results.json`
- **Matrix Scope (`72` configurations):**
  - `NUM_LAYERS in {1, 2}` (`4->4` for `L=1`, `4->4->4` for `L=2`, `USE_BIAS=1`, default v0.1 16-bit formats)
  - `BATCH_SIZE in {1, 2, 4}`
  - `P in {1, 2, 4}` (parallel MAC lanes per dense layer)
  - `USE_MOMENTUM in {0, 1}`
  - `REPLAY_EN in {0, 1}`
- **Reproducibility:** Removing transient host timing/allocator keys via `strip_wall_clock_timing()` leaves 100% deterministic JSON (seed `0xA5A5`, cycle counts, parameter counts, RTL byte footprints, projections, predictions, losses, flags, and bit-exact checks).

## 2. Summary of Measured Verilator RTL & Reference Results

Every measurement below carries provenance `SIMULATION (Verilator 5.054)` for cycle counts / Verilator throughput and `CPU MEASUREMENT (Python 3.12.3)` for Python reference runtime. Full 72-case outputs are archived in:
- Machine-readable JSON: [`benchmark_matrix.json`](artifacts/phase3/benchmark_matrix.json)
- Full 72-row table: [`benchmark_summary.md`](artifacts/phase3/benchmark_summary.md)

| Configuration (`4->4` / `4->4->4`) | Cycles/Pass | Cycles/Sample | Cycles/ParamUpd | Projected Pred/s @ 100 MHz | Sim Pred/s (Verilator CPU) | Ref Time (16 passes, s) | Sim Time (16 passes, s) | On-Chip Mem (B) | Bit-Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `L1_B1_P1_mom0_rep0` | 264 | 264.0 | 13.20 | 378,788 | 9,472.1 | 0.01402 | 0.00169 | 127 | PASS |
| `L1_B1_P4_mom0_rep0` | 240 | 240.0 | 12.00 | 416,667 | 9,741.2 | 0.01606 | 0.00164 | 127 | PASS |
| `L1_B1_P1_mom1_rep0` | 406 | 406.0 | 20.30 | 246,305 | 6,303.0 | 0.02912 | 0.00254 | 127 | PASS |
| `L1_B4_P4_mom1_rep1` | 1,519 | 379.8 | 18.99 | 263,331 | 7,247.4 | 0.07380 | 0.00883 | 127 | PASS |
| `L2_B1_P1_mom0_rep0` | 478 | 478.0 | 11.95 | 209,205 | 5,425.8 | 0.02463 | 0.00295 | 222 | PASS |
| `L2_B1_P4_mom0_rep0` | 430 | 430.0 | 10.75 | 232,558 | 5,574.3 | 0.02243 | 0.00287 | 222 | PASS |
| `L2_B1_P1_mom1_rep0` | 760 | 760.0 | 19.00 | 131,579 | 3,597.5 | 0.03178 | 0.00445 | 222 | PASS |
| `L2_B4_P4_mom1_rep1` | 2,839 | 709.8 | 17.74 | 140,894 | 3,499.8 | 0.14992 | 0.01829 | 222 | PASS |

## 3. Exact Reproduction Command

```bash
docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c \
  "PYTHONPATH=src python scripts/run_benchmarks.py --suite matrix --mode verilator --passes-ref 16 --passes-sim 16"
```

## 4. Free Open-Source Synthesis Flow (Yosys)

Run board-free synthesis (`synth_xilinx`, `synth_ice40`, or `synth_ecp5`) via:

```bash
bash scripts/run_yosys_synth.sh xilinx docs/artifacts/phase3
```

All resource outputs from this flow are strictly labeled **`SYNTHESIZED (Yosys), not place-and-route, not board-measured`**; Fmax and power remain `NOT MEASURED`.
