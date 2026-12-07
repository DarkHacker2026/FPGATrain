# Gate 0: `mnist_scale` Timing Path Analysis

Source: `reports/vivado/mnist_scale/impl_timing.rpt` (Vivado v2025.2, `xc7a100tcsg324-1`, 100 MHz / 10.000 ns target).
Note: `impl_timing.rpt` was generated with `-max_paths 1`, so only the worst setup path is recorded in the existing report.

## Worst Setup Path

| # | Slack | Logic Levels | Cell Types | Source -> Destination | Module / Cause |
|---:|---:|---:|---|---|---|
| 1 | -4.107 ns | 5 | `DSP48E1=1 LUT4=1 LUT6=3` | `gen_tw_rams[1].u_w_shadow_ram/mem_reg_1/CLKBWRCLK` -> `u_fwd0/acc_mem_reg[68][20]/D` | `u_w_shadow_ram` -> `u_fwd0` (BRAM read + 7:1 weight-bank mux + DSP48E1 MAC) |

## Analysis

- **Root cause:** In the 1-cycle synchronous-read schedule, the weight BRAM read (`gen_tw_rams[*].u_w_shadow_ram`), the 7:1 weight-bank mux (`LUT4`/`LUT6`), and the `u_fwd0` `DSP48E1` multiply-accumulate all sit in a single 10 ns clock period.
- **What a 1-stage pipeline cuts:** Registering the weight-bank mux output (or BRAM read data) before feeding `u_fwd0`/`u_fwd1`/`u_bwd1` splits `BRAM_clk_to_Q + 7:1_mux` from `DSP48E1_MAC + acc_mem_D`.
- **What it does not cut:** Pure `DSP48E1 -> acc_mem` or `LUT -> RAM` paths that do not cross the weight-bank read boundary.
- **Estimated achievable WNS (estimate only):** Splitting ~4–5 ns of BRAM clk-to-Q + routing + 7:1 mux delay from the DSP48E1 MAC path is estimated to recover ~4.5–5.5 ns, bringing `mnist_scale` WNS into positive territory (>= 0 ns at 100 MHz).

## Gate 4 Vivado Timing Results (`8a76cd1`, 100 MHz target)

| Config | WNS (ns) | Baseline WNS (ns) | TNS (ns) | WHS (ns) | Est. Fmax (MHz) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `small_regression` | +0.265 | +0.039 | 0.000 | +0.049 | ~102.7 | Meets 100 MHz |
| `mnist_scale` (`8a76cd1`) | -2.307 | -4.107 | -6281.726 | +0.085 | ~81.2 | Timing only; 16-bit truncation of `W0_DEPTH`/`TOTAL_W` (Verilator width warnings); no observable effect in 5-step `784x128x10` simulation |
| `mnist_scale` (`17148c6`) | -2.128 | -4.107 | -6366.571 | +0.027 | ~82.5 | `W0_DEPTH`/`TOTAL_W` 17-bit fix applied; 5-step `784x128x10` parity: 0 mismatches |
| `small_regression` (`d2a61b5`) | +0.177 | +0.039 | 0.000 | +0.049 | ~101.8 | Stage 2 `acc_pipe_reg`/`sat_pipe_reg` in `ft_dense_fwd`; meets 100 MHz |
| `mnist_scale` (`d2a61b5`) | -2.051 | -4.107 | -860.958 | +0.085 | ~83.0 | Stage 2 `acc_pipe_reg`/`sat_pipe_reg`; TNS reduced 86%; 5-step `784x128x10` parity: 0 mismatches |
| `small_regression` (`0768ac2`) | +0.445 | +0.039 | 0.000 | +0.038 | ~104.7 | Stage 3 `u_bwd0` `w_sh_rdata_r`; meets 100 MHz |
| `mnist_scale` (`0768ac2`) | -1.340 | -4.107 | -434.589 | +0.027 | ~88.2 | Stage 3 `u_bwd0` `w_sh_rdata_r`; TNS reduced 97.7% vs baseline; 5-step `784x128x10` parity: 0 mismatches |
| `small_regression` (`726efa7`) | +0.284 | +0.039 | 0.000 | +0.038 | ~102.9 | Stage 4 `u_bwd0` incremental address; meets 100 MHz |
| `mnist_scale` (`726efa7`) | -0.936 | -4.107 | -75.849 | +0.070 | ~91.4 | Stage 4 `u_bwd0` incremental address; TNS reduced 99.6% vs baseline; 5-step `784x128x10` parity: 0 mismatches |
| `small_regression` (`e7edcd8`) | +0.040 | +0.039 | 0.000 | +0.026 | ~100.4 | Stage 5 `u_bwd0` `gout_rd_q`; meets 100 MHz |
| `mnist_scale` (`e7edcd8`) | -0.846 | -4.107 | -60.893 | +0.055 | ~92.2 | Stage 5 `u_bwd0` `gout_rd_q`; TNS reduced 99.7% vs baseline; 5-step `784x128x10` parity: 0 mismatches |

### New Critical Path (`mnist_scale`, `-2.307 ns`)
- **Path:** `u_fwd0/out_idx_reg[1]_replica_1/C -> u_fwd0/acc_mem_reg[123][22]/D` (Logic Levels: 7, `DSP48E1=1 LUT4=1 LUT5=2 LUT6=3`).
- **Cause:** `u_fwd0` internal `out_idx` -> `acc_mem` read/accumulate -> `acc_mem/D` write-back in a single cycle.
- **Proposed next cut (not implemented):** Pipeline `u_fwd0`'s MAC/accumulate output before `acc_mem` write-back (or register `acc_mem` read data).


## Final Status (Simulation & Vivado Reports Only — No Hardware Measurements)
- **`small_regression`:** Meets 100 MHz (`WNS = +0.040 ns`, `TNS = 0.000 ns`).
- **`mnist_scale`:** **100 MHz target NOT met** (`WNS = -0.846 ns`, `TNS = -60.893 ns`, est. Fmax `~92.2 MHz`, down from `-4.107 ns` / `-18832.756 ns` baseline).
- **Verification:** `mypy` (31 files), `pytest` (56/56), `run_board_cocotb.py` (2/2, 1,000 steps), step-0 accept diff (35/35 accepts, biases `[11,11,0,6,18,3,42]`), and `784x128x10` 5-step parity (`0` prediction mismatches) all pass on `e7edcd8`.
- **`mnist_scale` at 90 MHz (`create_clock -period 11.111`):** `WNS = -0.614 ns`, `TNS = -15.962 ns`, `WHS = +0.050 ns`, est. Fmax `~85.3 MHz`.
- **Parity:** Full-state parity verified on `e7edcd8` (weights, biases, loss, predictions, 5 configs x 5 steps, `seed=123`); the baseline `d7c4eb1` shows identical results over those 5 steps (baseline difference not reproduced).
