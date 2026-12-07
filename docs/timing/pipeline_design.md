# Gate 1: 2-Cycle Weight-BRAM Read Pipeline Design

## 1. Overview
Registering the 7:1 weight-bank mux output (`w_sh_rdata_r`) adds 1 pipeline stage between `gen_tw_rams[*].u_w_shadow_ram` (`rd_data`) and the consumers (`u_fwd0`, `u_fwd1`, `u_bwd1`, `u_sgd_plain`, `u_sgd_mom`).

- **Previous read latency:** 1 cycle (`re` -> `u_w_shadow_ram` registered `rd_data` -> 7:1 mux -> `DSP48E1` MAC in same cycle).
- **New read latency:** 2 cycles:
  - **Cycle T:** Consumer / `DP_FWD0`/`DP_FWD1`/`DP_BWD1`/`DP_OPT` asserts `w_sh_re` + `w_sh_raddr` and latches `w_sh_bank_q`.
  - **Cycle T+1:** `u_w_shadow_ram` outputs `w_sh_rdata[gtb]`; the 7:1 mux selects `w_sh_rdata[w_sh_bank_q]` and registers it into `w_sh_rdata_r`.
  - **Cycle T+2:** `w_sh_rdata_r` is valid at `u_fwd0`/`u_fwd1`/`u_bwd1`/`u_sgd_*` inputs, giving `DSP48E1` a full 10 ns period.

## 2. Numerics & Handshake Impact
- **Numerics:** Unchanged. `ROUND_MODE`, `LR_SHIFT`, `SEED`, LFSR draw order, draw count (35 in `small_regression` step 0), and accept values remain bit-identical.
- **Valid/Ready:** Consumers wait 1 additional cycle (`dp_ram_wait` extended from 1-bit to 2-cycle wait or 2-state handshake) before asserting `in_valid` / advancing MAC index.
- **Python model:** `MlpTrainerRef` and `SimulatedRuntime` are cycle-accurate at transaction level (`start`/`done`, `valid`/`ready`) and have no hardcoded cycle-count expectation for `DP_FWD0`/`DP_FWD1`/`DP_BWD1`/`DP_OPT`.

## 3. Files to Change
- `rtl/ft_mlp_trainer.v`: Add `w_sh_rdata_r` pipeline register after the 7:1 `w_sh_rdata` mux and update the weight-read wait states in `DP_FWD0`, `DP_FWD1`, `DP_BWD1`, `DP_OPT`, and host `w_rd_en`.
