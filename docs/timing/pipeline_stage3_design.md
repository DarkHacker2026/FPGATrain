# Gate 1 (Stage 3): `u_bwd0` Backward Weight-Read Pipeline Design

## 1. Critical Path (`d2a61b5`, `mnist_scale`, WNS `-2.051 ns`, TNS `-860.958 ns`)
- **Worst path:** `gen_tw_rams[0].u_w_shadow_ram/mem_reg_3/CLKBWRCLK -> u_bwd0/sat_flag_reg/D` (6 logic levels: `DSP48E1=1 LUT3=1 LUT5=1 LUT6=3`).
- **Cause:** `u_bwd0` (`ft_dense_bwd`) still reads the unpipelined `w_sh_rdata_mux` (BRAM read + 7:1 mux + DSP48E1 + saturation in 1 cycle).

## 2. Proposed Cut
- **Register:** Reuse `w_sh_rdata_r` (already registered in `ft_mlp_trainer.v`) for `u_bwd0`'s `.ext_w_rdata(w_sh_rdata_r)` port, and add `parameter EXT_W_PIPE = 0` (set to `1` for `u_bwd0` when `P_BWD0 == 1`) in `ft_dense_bwd.v`.
- **Effect on latency:** +1 cycle per `ST_MAC` tile in `ft_dense_bwd` (`u_bwd0`).
- **Effect on accept order & LFSR:** None. `u_bwd0` does not consume `u_sgd_plain` LFSR draws; the 35-accept sequence in `DP_OPT` (`small_regression`) and LFSR draw order remain bit-identical.
- **Files to change:** `rtl/ft_dense_bwd.v`, `rtl/ft_mlp_trainer.v` (and `src/fpgatrain/rtl/`).
- **Estimated achievable WNS (estimate only):** Cutting `BRAM + 7:1 mux` from `u_bwd0` is estimated to recover ~2.0–2.5 ns, bringing `mnist_scale` WNS near or above `0 ns` at 100 MHz.
