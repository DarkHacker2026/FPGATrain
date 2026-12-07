# Gate 1 (Stage 5): `u_bwd0` `gout_mem` Registered Read Design

## 1. Critical Path (`726efa7`, `mnist_scale`, WNS `-0.936 ns`, TNS `-75.849 ns`)
- **Worst path:** `u_bwd0/tile_idx_reg[0]/C -> u_bwd0/lane_acc3_i_35_psdsp/D` (7 logic levels: `DSP48E1=1 LUT5=1 LUT6=2 MUXF7=2 MUXF8=1`).
- **Cause:** `tile_idx` indexes 128-deep `gout_mem` through a `MUXF7`/`MUXF8` mux tree directly into `DSP48E1` in `ft_dense_bwd`.

## 2. Proposed Cut
- **Register:** Add `reg signed [GRAD_OUT_WIDTH-1:0] gout_rd_q;` in `ft_dense_bwd.v` to register `gout_mem[next_tile_idx]` on the cycle before `ST_GIN_MAC` accumulates (reusing the existing `ext_pipe_wait` cycle when `P == 1 && EXT_W_PIPE != 0`).
- **Effect on latency:** **0** extra cycles.
- **Effect on accept order & LFSR:** None. Numerics, draw order, and 35-accept sequence remain bit-identical.
- **Files to change:** `rtl/ft_dense_bwd.v` (and `src/fpgatrain/rtl/ft_dense_bwd.v`).
- **Estimated achievable WNS (estimate only):** Splitting the `MUXF7`/`MUXF8` tree from `DSP48E1` is estimated to recover ~1.0–1.5 ns, bringing `mnist_scale` WNS >= `0 ns` at 100 MHz.
