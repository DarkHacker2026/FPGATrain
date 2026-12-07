# Gate 1 (Stage 2): `u_fwd0` Accumulator Write-Back Pipeline Design

## 1. Critical Path (`17148c6`, `mnist_scale`, WNS `-2.128 ns`, TNS `-6366.571 ns`)
- **Worst path:** `u_fwd0/out_idx_reg[1]_replica_1/C -> u_fwd0/acc_mem_reg[123][22]/D` (7 logic levels: `DSP48E1=1 LUT4=1 LUT5=2 LUT6=3`).
- **Cause:** Inside `ft_dense_fwd` (`u_fwd0`), `out_idx` indexes `acc_mem` (read) -> `DSP48E1` MAC -> `acc_mem` (write-back) in a single 10 ns cycle.

## 2. Proposed Cut
- **Register:** Insert a 1-cycle pipeline register (`acc_pipe_reg` / `sat_pipe_reg` + `acc_pipe_valid`) on the `lane_acc[P]` / `lane_sat[P]` output of the DSP48E1 MAC before writing `acc_mem[out_idx]`.
- **Effect on latency:** +1 cycle per `ST_MAC` tile/output neuron in `ft_dense_fwd` (`u_fwd0` / `u_fwd1`).
- **Effect on accept order & LFSR:** None. `ft_dense_fwd` does not consume `u_sgd_plain` LFSR draws during `ST_MAC`; the 35-accept sequence in `DP_OPT` (`small_regression`) and LFSR draw order remain bit-identical.
- **Files to change:** `rtl/ft_dense_fwd.v` (and `src/fpgatrain/rtl/ft_dense_fwd.v`).
- **Python/model changes:** None (transaction-level `valid`/`ready` and `start`/`done` handshakes).
- **Estimated achievable WNS (estimate only):** Splitting `DSP48E1` MAC from `acc_mem` write-back is estimated to recover ~2.3–2.8 ns, bringing `mnist_scale` WNS >= 0 ns at 100 MHz.
