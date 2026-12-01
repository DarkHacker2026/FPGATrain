# FPGATrain Phase 1 Results

```text
PHASE 1 STATUS: COMPLETE
PHASE 1C STATUS: TARGET MET
Selection protocol: validation-only
Frozen test evaluation: one run on all 10,000 MNIST test images
Float32 comparator: 10,000-image SGD+momentum MSE baseline
Float32 baseline: 95.06%
Fixed-point result: 94.61%
Gap: 0.45 percentage points
Gate: within 1.00 percentage point
Result: TARGET MET
```

> **Note:** On the 10,000-image subset, `float32_sgd_mom_mse_subset` reaches `95.06%`. The separate full-dataset `58,000`-image `float32_adam_ce_full58k` baseline reaches `97.81%`.

## 1. Benchmark Configuration & Provenance

- **Model:** `784-64-10` MLP (`ReLU` hidden, `MSE` primary fixed-point loss)
- **Split (`seed=20261128`):** `10000` train / `2000` validation / `10000` test
- **MSE Target Scaling:** Normalized one-hot `1.0` quantized with saturation to `(act_width, act_frac)` (`min(1 << act_frac, 2^(act_width-1) - 1)`), negative = `0`.
- **Exact Reproduction Command:**
  ```bash
  python scripts/run_mnist_reference_benchmark.py --train-samples 10000 --validation-samples 2000 --test-samples 10000 --seed 20261128 --epochs 4 --batch-size 16
  ```

### Dataset Checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `test_images` | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
| `test_labels` | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |
| `train_images` | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
| `train_labels` | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |

## 2. Float32 Baselines (PyTorch CPU)

| Baseline | Optimizer | Loss | Train Samples | Val Acc | Test Acc (10k) | Provenance |
|---|---|---|---|---|---|---|
| `float32_sgd_mom_mse_subset` | `sgd` (lr=0.08, mom=0.9, wd=0.0001, drop=0.0, ep=30, bs=64) | `mse` | 10000 | 95.50% | 95.06% | `GPU MEASUREMENT (PyTorch Float32)` |
| `float32_adam_mse_subset` | `adam` (lr=0.002, mom=0.0, wd=0.0001, drop=0.0, ep=30, bs=64) | `mse` | 10000 | 94.90% | 95.06% | `GPU MEASUREMENT (PyTorch Float32)` |
| `float32_adamw_drop_ce_subset` | `adamw` (lr=0.003, mom=0.0, wd=0.0001, drop=0.15, ep=60, bs=64) | `ce` | 10000 | 95.60% | 96.66% | `GPU MEASUREMENT (PyTorch Float32)` |
| `float32_adam_ce_full58k` | `adam` (lr=0.002, mom=0.0, wd=0.0001, drop=0.0, ep=30, bs=64) | `ce` | 58000 | 98.00% | 97.81% | `GPU MEASUREMENT (PyTorch Float32)` |

## 3. Staged Fixed-Point Precision Sweep (Pure-Python Integer Reference)

Staged search (Stages A–F) rather than exhaustive 512-candidate cross-product.

| Stage | Candidate | W/F (act, w, grad, acc) | Rounding | Sat | LR Shift | Clip | Mom Shift | Val Acc | Test Acc | Sat Count | Zero-Upd Rate | Rationale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_width` | `w8_p0_stoch_sat1_lr-8` | `(8,4), (8,4), (10,5), (22,8)` | `stochastic` | `True` | `-8` | `None` | `None` | 63.50% | 64.05% | 0 | 99.99% | Stage A: baseline width sweep |
| `A_width` | `w10_p0_stoch_sat1_lr-8` | `(10,5), (10,5), (12,7), (26,10)` | `stochastic` | `True` | `-8` | `None` | `None` | 70.55% | 71.67% | 0 | 99.98% | Stage A: baseline width sweep |
| `A_width` | `w12_p0_stoch_sat1_lr-8` | `(12,6), (12,6), (14,8), (30,12)` | `stochastic` | `True` | `-8` | `None` | `None` | 78.05% | 77.54% | 0 | 99.95% | Stage A: baseline width sweep |
| `A_width` | `w16_p0_stoch_sat1_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `stochastic` | `True` | `-8` | `None` | `None` | 82.05% | 82.90% | 0 | 99.80% | Stage A: baseline width sweep |
| `B_round_sat` | `w16_p0_nearest_sat1_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `nearest` | `True` | `-8` | `None` | `None` | 6.70% | 6.76% | 0 | 100.00% | Stage B: rounding=nearest, saturation=True at width=16 |
| `B_round_sat` | `w16_p0_nearest_sat0_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `nearest` | `False` | `-8` | `None` | `None` | 6.70% | 6.76% | 0 | 100.00% | Stage B: rounding=nearest, saturation=False at width=16 |
| `B_round_sat` | `w16_p0_stochastic_sat1_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `stochastic` | `True` | `-8` | `None` | `None` | 82.05% | 82.90% | 0 | 99.80% | Stage B: rounding=stochastic, saturation=True at width=16 |
| `B_round_sat` | `w16_p0_stochastic_sat0_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `stochastic` | `False` | `-8` | `None` | `None` | 82.05% | 82.90% | 0 | 99.80% | Stage B: rounding=stochastic, saturation=False at width=16 |
| `C_frac_profile` | `w16_p0_stochastic_sat1_lr-8` | `(16,8), (16,8), (18,10), (38,16)` | `stochastic` | `True` | `-8` | `None` | `None` | 82.05% | 82.90% | 0 | 99.80% | Stage C: fraction profile 0 for width=16 |
| `C_frac_profile` | `w16_p1_stochastic_sat1_lr-8` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-8` | `None` | `None` | 83.85% | 84.51% | 0 | 99.15% | Stage C: fraction profile 1 for width=16 |
| `D_lr_shift` | `w16_stochastic_sat1_lr-6` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-6` | `None` | `None` | 91.00% | 90.16% | 0 | 97.69% | Stage D: lr_shift=-6 |
| `D_lr_shift` | `w16_stochastic_sat1_lr-7` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-7` | `None` | `None` | 87.60% | 88.22% | 0 | 98.60% | Stage D: lr_shift=-7 |
| `D_lr_shift` | `w16_stochastic_sat1_lr-8` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-8` | `None` | `None` | 83.85% | 84.51% | 0 | 99.15% | Stage D: lr_shift=-8 |
| `D_lr_shift` | `w16_stochastic_sat1_lr-9` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-9` | `None` | `None` | 77.15% | 77.86% | 0 | 99.50% | Stage D: lr_shift=-9 |
| `E_grad_clip` | `w16_stochastic_sat1_lr-6_clipNone` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-6` | `None` | `None` | 91.00% | 90.16% | 0 | 97.69% | Stage E: grad_clip=None |
| `E_grad_clip` | `w16_stochastic_sat1_lr-6_clip4096` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-6` | `4096` | `None` | 91.00% | 90.16% | 0 | 97.69% | Stage E: grad_clip=4096 |
| `F_refinement` | `w16_stochastic_sat1_lr-6_clipNone_mom3_lr-6` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-6` | `None` | `3` | 93.05% | 92.33% | 445705 | 88.10% | Stage F: add hardware shift-momentum (1 - 2^-3 = 0.875) at lr=2^-6 |
| `F_refinement` | `w16_stochastic_sat1_lr-6_clipNone_mom3_lr-7` | `(16,10), (16,10), (18,12), (38,20)` | `stochastic` | `True` | `-7` | `None` | `3` | 93.10% | 92.72% | 327541 | 89.71% | Stage F: add hardware shift-momentum (1 - 2^-3 = 0.875) at lr=2^-7 |
| `F_refinement` | `w12_p0_stochastic_sat1_mom3_lr-6` | `(12,6), (12,6), (14,8), (30,12)` | `stochastic` | `True` | `-6` | `256` | `3` | 9.85% | 10.09% | 2166897 | 95.41% | Stage F: compact 12-bit hardware candidate with shift-momentum |

## 4. Selected Default Fixed-Point Configuration & Gap Analysis

- **Selected candidate:** `w16_stochastic_sat1_lr-6_clipNone_mom3_lr-7` (`stage=F_refinement`)
- **Test accuracy (10,000 images):** **92.72%** (val: 93.10%)
- **Gap to `Float32 SGD+momentum MSE` on 10000 train samples:** +2.34 percentage points
- **Gap to best `Float32` on 10000 train samples (`float32_adamw_drop_ce_subset`):** +3.94 percentage points
- **Saturation events:** `327541`
- **Zero-update rate:** `89.71%`

```python
config = FixedPointConfig(act_width=16, act_frac=10, weight_width=16, weight_frac=10, grad_width=18, grad_frac=12, accum_width=38, accum_frac=20, optimizer_state_width=22, optimizer_state_frac=14, rounding='stochastic', saturation=True, stochastic_seed=42405, stochastic_lfsr_width=16)
```

## 5. Artifacts

- Sweep CSV: [`artifacts/phase1/mnist_precision_sweep.csv`](artifacts/phase1/mnist_precision_sweep.csv)
- Sweep JSON: [`artifacts/phase1/mnist_precision_sweep.json`](artifacts/phase1/mnist_precision_sweep.json)
- Accuracy vs. Bit-Width Plot: [`artifacts/phase1/accuracy_vs_bitwidth.png`](artifacts/phase1/accuracy_vs_bitwidth.png)
- **Phase 1c Tuning & Validation-Only Confirmation (`TARGET MET` vs 10k Float32 SGD+mom MSE):** [`phase1c_results.md`](phase1c_results.md) — promoted v0.1 default (`w16_p1`, `lr_shift=-7`, `momentum_shift=1`, `target_shift=1`, `10` epochs, `bs=16`) achieves **`94.61%`** test accuracy (`+0.45 pp` gap to `95.06%`).

![Accuracy vs Bit Width](artifacts/phase1/accuracy_vs_bitwidth.png)

## 6. Phase 2 (Part 1) RTL & Co-Simulation Verification

- **Status:** `PHASE 2 PART 1 STATUS: VERIFIED VIA DOCKER` (`Commit: babe80a`)
- **Modules:** `ft_lfsr`, `ft_stoch_round`, `ft_fx_mac`
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12` (container `/usr/local/bin/python`)
- **Lint warnings/errors:** `0`
- **Cocotb mismatches:** `0`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify make verify`
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test result:** `PASS`
  - `ruff check .`: `All checks passed!`
  - `bash scripts/run_verilator_lint.sh`: `Verilator lint: 0 warnings/errors` (`ft_lfsr.v`, `ft_stoch_round.v`, `ft_fx_mac.v`)
  - `pytest`: `26 passed`
  - `cocotb` + Verilator (`scripts/run_cocotb.py --sim verilator --all`): `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` — `ft_lfsr` (6/6 configs, 10,000+ vectors each), `ft_stoch_round` (6/6 configs including `SHIFT=0` and `SHIFT=19, LFSR_WIDTH=8`, 10,000+ vectors each), `ft_fx_mac` (5/5 configs, 1,000–10,000 vectors each)
  - `mypy src tests scripts`: `Success: no issues found in 43 source files`
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=54, rtl=4): `PASS`

## 7. Phase 2 (Part 2) RTL & Co-Simulation Verification

- **Status:** `PASS` (`ft_dense_fwd`, `ft_relu`, `ft_relu_grad`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 6 RTL modules)
  - `pytest`: `27 passed` (including `tests/test_dense_p_equivalence.py` for `P=1,2,4`)
  - `mypy src tests scripts`: `Success: no issues found in 44 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)`
    - `ft_dense_fwd`: 5/5 configs (`P=1,2,4`, `IN_DIM=1/5/7/4`, `OUT_DIM=1/3/5/4`, `10,000+` outputs/config, `0` Python/RTL mismatches, `0` LFSR mismatches)
    - `ft_relu`: 3/3 configs (`DATA_WIDTH=8,16,20`, `10,000` vectors/config, `0` mismatches)
    - `ft_relu_grad`: 3/3 configs (`DATA_WIDTH=8,16,20`, `10,000` vectors/config, `0` mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=58, rtl=7): `PASS`

## 8. Phase 2 (Part 3a) — `ft_loss_grad` Verification

- **Status:** `PASS` (`ft_loss_grad`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 7 RTL modules including `ft_loss_grad.v`)
  - `pytest`: `27 passed in 5.21s`
  - `mypy src tests scripts`: `Success: no issues found in 44 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` — `ft_loss_grad` 5/5 configs (`SCALE_2X=0/1`, `ROUND_MODE=0/1/2`, `SATURATE=0/1`, `NUM_CLASSES=1/4/10`, `10,000+` class comparisons per config, lockstep pred/target stalls, `0` Python/RTL mismatches, `0` LFSR mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=59, rtl=8): `PASS`

## 9. Phase 2 (Part 3b) — `ft_dense_bwd` Verification

- **Status:** `PASS` (`ft_dense_bwd`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 8 RTL modules including `ft_dense_bwd.v`)
  - `pytest`: `28 passed in 5.47s` (including `P=1,2,4` backward equivalence in `tests/test_dense_p_equivalence.py`)
  - `mypy src tests scripts`: `Success: no issues found in 44 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` — `ft_dense_bwd` 5/5 configs (`P=1,2,4`, `IN_DIM=1,4,5,7`, `OUT_DIM=1,3,5`, `ROUND_MODE=0,1,2`, `SATURATE=0,1`, `10,000+` outputs/config, `error_o` simultaneous wr/rd, `busy=1` lock, `OUT_DIM*IN_DIM + IN_DIM` LFSR word count, `0` Python/RTL mismatches, `0` LFSR mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=60, rtl=9): `PASS`

## 10. Phase 2 (Part 3c) — `ft_pow2_scale`, `ft_sgd_update`, `ft_momentum` Verification

- **Status:** `PASS` (`PHASE 2 PART 3 COMPLETE` — `ft_pow2_scale`, `ft_sgd_update`, `ft_momentum`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 11 RTL modules)
  - `pytest`: `28 passed in 8.46s`
  - `mypy src tests scripts`: `Success: no issues found in 44 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` (all 11 RTL modules)
    - `ft_pow2_scale`: 4/4 configs (`10,000` vectors/config, `0` mismatches)
    - `ft_sgd_update`: 5/5 configs (`USE_MOMENTUM=0/1`, `LR_SHIFT=-10/-7/-4`, `ROUND_MODE=0/1/2`, `SATURATE=0/1`, `freeze=0/1`, `10,000` vectors/config, `0` mismatches)
    - `ft_momentum`: 4/4 configs (`MOMENTUM_SHIFT=1..4`, `LR_SHIFT=-10/-7/-4`, `ROUND_MODE=0/1/2`, `SATURATE=0/1`, `freeze=0/1`, 2-word stochastic sequence `decay` then `g_scale`, `10,000` vectors/config, `0` mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=63, rtl=12): `PASS`

## 11. Phase 2 (Part 4) — `ft_precision_ctl`, `ft_replay_buf`, `ft_task_gate` Verification

- **Status:** `PASS` (`PHASE 2 PART 4 COMPLETE`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 14 RTL modules)
  - `pytest`: `28 passed in 6.35s`
  - `mypy src tests scripts`: `Success: no issues found in 45 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` (all 14 RTL modules)
    - `ft_precision_ctl`: 3/3 configs (`ADAPT_ENABLE=0/1`, `HYSTERESIS_COOLDOWN=0/2`, `task_adapt` + LR priority, `error` & `policy_changed` 1-cycle pulses, `10,000` samples/config, `0` mismatches)
    - `ft_replay_buf`: 3/3 configs (`DEPTH=8/12/16`, `LFSR_WIDTH=8/16/24`, read-first collision, circular overwrite, `rd_rand=0/1` LFSR consumption, `clear`, `10,000` ops/config, `0` mismatches)
    - `ft_task_gate`: 3/3 configs (`NUM_LAYERS=2/3/4`, `LR_SHIFT_WIDTH=4/5`, binary `task_id=0..3`, signed `lr_offset` clamping, `policy_changed` pulse, `10,000` ops/config, `0` mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=67, rtl=15): `PASS`

## 12. Phase 2 (Part 5a) — `ft_train_ctrl` Verification

- **Status:** `PASS` (`ft_train_ctrl`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "make verify && PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 15 RTL modules including `ft_train_ctrl.v`)
  - `pytest`: `28 passed`
  - `mypy src tests scripts`: `Success: no issues found in 45 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` — `ft_train_ctrl` 4/4 configs (`NUM_LAYERS=1/2`, `BATCH_SIZE=1/2/4`, independent `cfg_valid`/`start`, `loss_data` replay with 0 LFSR words, sticky flags & clear, host memory lock & `error`, `10,000+` passes/config, `0` mismatches)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=68, rtl=16): `PASS`

## 13. Phase 2 (Part 5b) — `ft_mlp_trainer` Verification

- **Status:** `PASS` (`PHASE 2 COMPLETE — ALL 16 RTL MODULES VERIFIED VIA DOCKER`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:6010da8595871df443b6671b481bdd59e5d27a70e33822f73607d64b8998f595`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Commands:**
  - `docker build -t fpgatrain-verify .`
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify make lint`
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify make verify`
  - `docker run --rm -v "${PWD}:/work" -w /work fpgatrain-verify bash -c "PYTHONPATH=src python scripts/generate_golden_vectors.py && python -m mypy src tests scripts"`
- **Test summary:**
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 16 RTL modules including `ft_mlp_trainer.v`)
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` — all 16 RTL modules verified, including `ft_mlp_trainer` 5/5 configs (`NUM_LAYERS=1/2`, `BATCH_SIZE=1/2/4`, `P=1/2`, `USE_BIAS=0/1`, `ADAPT_ENABLE=0/1`, `10,000` randomized end-to-end passes per config + directed tests, `0` Python/RTL mismatches, `0` LFSR mismatches)
  - `pytest`, `mypy src tests scripts`, `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py`, `check_licenses.py`: `PASS`

## 14. Phase 3 (Part 1) — Public Python API and CLI Productization

- **Status:** `PASS` (`PHASE 3 PART 1 COMPLETE`)
- **Docker image:** `fpgatrain-verify`
- **Docker image digest:** `sha256:1a5e5073a774f0be09aec10afff43d35e42b8df129103c9d93705b32083be3c3`
- **Verilator version:** `Verilator 5.054 2026-11-01 rev v5.054`
- **cocotb version:** `2.1.0`
- **Python version:** `Python 3.12.12`
- **Public API exports:**
  - `FixedPointConfig`, `MLPConfig`, `TrainResult`, `train_mlp`, `evaluate_mlp`, `generate_rtl`, `run_simulation`
- **CLI commands implemented:**
  - `fpgatrain --version`, `fpgatrain train`, `fpgatrain evaluate`, `fpgatrain generate-rtl`, `fpgatrain simulate`, `fpgatrain benchmark`
- **Test summary:**
  - `pip install -e .`: `PASS`
  - `fpgatrain --version`: `PASS` (`fpgatrain 0.1.0.dev0`)
  - `ruff check .`: `All checks passed!`
  - `Verilator lint`: `0 warnings/errors` (all 16 RTL modules)
  - `pytest`: `42 passed in 20.80s` (public API imports, v0.1 default config, reference training/evaluation, RTL generation manifest, CLI help/commands, Verilator simulate, error handling, JSON schema validation, deterministic output)
  - `mypy src tests scripts`: `Success: no issues found in 45 source files`
  - `cocotb`: `ALL REQUESTED COCOTB SUITES PASSED (0 MISMATCHES)` (all 16 RTL modules)
  - `check_fixed_point_spec.py`, `check_lfsr_polynomial.py`, `check_docs.py` (15 docs), `check_licenses.py` (py=69, rtl=17): `PASS`

## 15. Phase 3 (Part 2) — FuseSoC Integration & Verilator Benchmark Suite

- **Status:** `PASS` (`PHASE 3 PART 2 COMPLETE`)
- **FuseSoC Core:** `fpgatrain.core` (`fpgatrain:lib:ft_cores:0.1.0`) exposes all 16 verified RTL modules + `ft_pkg.vh`, Verilator `lint`/`sim` targets, optional board-agnostic `synth` target metadata, and zero board-specific dependencies. `generate_rtl()` emits a reproducible configuration-bound `fpgatrain.core`.
- **RTL Verification Gap Resolved:** Fixed host weight/bias layer-0 decode truncation in `rtl/ft_mlp_trainer.v` (`NUM_LAYERS=1` with exact power-of-2 depth, e.g., `4x4=16` weights and `4` biases) via `generate` guard, eliminating Verilator `%Warning-UNSIGNED` and enabling `NUM_LAYERS=1, OUT_DIM=4` support.
- **Benchmark Harness:** `src/fpgatrain/benchmarks.py` and `scripts/run_benchmarks.py` executed all **72** sweep combinations (`NUM_LAYERS in {1, 2}`, `BATCH_SIZE in {1, 2, 4}`, `P in {1, 2, 4}`, `USE_MOMENTUM in {0, 1}`, `REPLAY_EN in {0, 1}`) under `Verilator 5.054` and Python `3.12.3` (`16` passes each), achieving **72/72 `BitExact = PASS`** (`0` mismatches).
  - Full data: [`artifacts/phase3/benchmark_matrix.json`](artifacts/phase3/benchmark_matrix.json) | [`artifacts/phase3/benchmark_summary.md`](artifacts/phase3/benchmark_summary.md)

## 16. Phase 3 — AMD Vivado Synthesis & Implementation Flow

- **Status:** `PENDING` (Vivado not installed in this environment; reproducible Tcl flow and report collector added under `scripts/vivado/`)
- **Target Part:** `xc7a100tcsg324-1` (`ft_mlp_trainer`, `small_regression` and `mnist_scale`)
- **Summary & Disclaimer:** [`vivado_results.md`](vivado_results.md)

*(All RTL synthesis, LUT/FF/BRAM/DSP, timing, and board energy numbers remain `NOT MEASURED` / `PENDING` until Phases 3–6.)*
