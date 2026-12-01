# Verification Strategy

> **Status:** `VERIFIED (Phases 1–2 + Phase 3 Parts 1–2)` — Full Docker-based verification using **Verilator 5.054** and **cocotb 2.1.0**, FuseSoC `lint`/`sim` targets, Python `pytest`/`mypy`/`ruff`, and deterministic spec/doc/license checks.

- **Primary Simulator & Linter:** Verilator (`fpgatrain-verify` Docker image + `scripts/run_verilator_lint.sh` + FuseSoC `lint` and `sim` targets).
- **Secondary Compatibility Target:** Icarus Verilog (`iverilog` / `vvp`).
- **Module & System Coverage:** All 16 RTL modules (`ft_lfsr`, `ft_stoch_round`, `ft_fx_mac`, `ft_relu`, `ft_relu_grad`, `ft_dense_fwd`, `ft_loss_grad`, `ft_dense_bwd`, `ft_pow2_scale`, `ft_momentum`, `ft_sgd_update`, `ft_precision_ctl`, `ft_replay_buf`, `ft_task_gate`, `ft_train_ctrl`, `ft_mlp_trainer`) verified bit-exact against `src/fpgatrain/reference/` via `cocotb` (`0 mismatches`).
- **FuseSoC Verification:** `fusesoc --cores-root . core show fpgatrain:lib:ft_cores`, `--target=lint`, and `--target=sim` validate without board-specific dependencies.
- **Benchmark Matrix Verification:** `scripts/run_benchmarks.py` checks cycle accounting and Python-vs-Verilator bit-exact equality across the 72-point matrix (`NUM_LAYERS in {1, 2}`, `BATCH_SIZE in {1, 2, 4}`, `P in {1, 2, 4}`, `USE_MOMENTUM in {0, 1}`, `REPLAY_EN in {0, 1}`).
