# Gate 1 (Stage 4): `u_bwd0` Backward Address Path Design

## 1. Critical Path (`0768ac2`, `mnist_scale`, WNS `-1.340 ns`, TNS `-434.589 ns`)
- **Worst path:** `u_bwd0/tile_idx_reg[4]/C -> gen_tw_rams[2].u_w_shadow_ram/mem_reg_4/ADDRBWRADDR[4]` (5 logic levels: `DSP48E1=1 LUT2=1 LUT5=1 LUT6=2`).
- **Cause:** `ft_dense_bwd` computes `w_rd_addr = in_idx * OUT_DIM + tile_idx` combinationally using a `DSP48E1` multiplier, then drives the 7-bank `u_w_shadow_ram` `ADDRBWRADDR` in the same cycle.

## 2. Proposed Cut
- **Change:** Replace the combinational `in_idx * OUT_DIM` multiply in `ft_dense_bwd.v` with an incremental `in_base_q` register (`0` at reset/start of pass, `in_base_q <= in_base_q + OUT_DIM` when `in_idx` increments), so `w_rd_addr` is `in_base_q + tile_idx` (simple adder, no `DSP48E1` on the address path).
- **Effect on latency:** **0** extra cycles.
- **Effect on accept order & LFSR:** None. Numerics, draw order, and 35-accept sequence remain bit-identical.
- **Files to change:** `rtl/ft_dense_bwd.v` (and `src/fpgatrain/rtl/ft_dense_bwd.v`).
- **Estimated achievable WNS (estimate only):** Removing the `DSP48E1` multiply from the BRAM address path is estimated to recover ~1.5–2.0 ns, bringing `mnist_scale` WNS near or above `0 ns` at 100 MHz.
