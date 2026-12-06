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
