# Vivado Synthesis & Implementation Results

> **Disclaimer:** These are Vivado synthesis and implementation estimates. They do not constitute measured results from a programmed FPGA board.

- **Vivado Version:** `Vivado v.2025.2`
- **Target FPGA Part:** `xc7a100tcsg324-1`
- **Top Module:** `ft_mlp_trainer`
- **Generic Clock Constraint:** `10.000 ns` (`100 MHz`) on `clk` (no board XDC)

## Configuration Parameters

| Config | NUM_LAYERS | IN_DIM | HIDDEN_DIM | OUT_DIM | P | BATCH_SIZE | Fixed-Point |
|---|---:|---:|---:|---:|---:|---:|---|
| `small_regression` | 2 | 4 | 4 | 3 | 1 | 1 | `16-bit act/w/grad/loss, 38-bit acc` |
| `mnist_scale` | 2 | 784 | 128 | 10 | 1 | 1 | `16-bit act/w/grad/loss, 38-bit acc` |

## Synthesis Resource Estimates (`synth_design`)

| Config | Status | LUTs | FF | Slice | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| `small_regression` | `SYNTHESIZED (Vivado)` | 2357 (3.72%) | 2593 (2.04%) | N/A | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `SYNTHESIZED (Vivado)` | 33448 (52.76%) | 19336 (15.25%) | N/A | 128 (94.81%) | 10 (4.17%) |

## Post-Implementation Resource Estimates (`opt/place/route_design`)

| Config | Status | LUTs | FF | Slice | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| `small_regression` | `IMPLEMENTED (Vivado)` | 2297 (3.62%) | 2631 (2.07%) | 1098 | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `IMPLEMENTED (Vivado)` | 33463 (52.78%) | 19390 (15.29%) | 12980 | 128 (94.81%) | 10 (4.17%) |

## Timing Estimates (100 MHz Generic Clock)

| Config | WNS (ns) | WHS (ns) |
|---|---:|---:|
| `small_regression` | 0.247 | 0.028 |
| `mnist_scale` | -7.928 | 0.028 |

## Power Estimates (Vivado `report_power`)

| Config | Total On-Chip (W) | Dynamic (W) | Static (W) |
|---|---:|---:|---:|
| `small_regression` | 0.112 | 0.028 | 0.084 |
| `mnist_scale` | 0.274 | 0.183 | 0.090 |

## Raw Report Directories

- Small regression: `reports/vivado/small_regression/`
- MNIST-scale: `reports/vivado/mnist_scale/`

## Timing Analysis & Closure Plan

- **`small_regression`:** Meets 100 MHz timing (`WNS = +0.244 ns`, `TNS = 0.000 ns`, `WHS = 0.027 ns`) after pipelining `wg_prod_q` in `ft_dense_bwd.v` `ST_WG_REQ`.
- **`mnist_scale`:** Does not meet 100 MHz timing (`WNS = -7.928 ns`, `TNS = -245482.750 ns`, `WHS = 0.028 ns`). Per `reports/vivado/mnist_scale/impl_ram_utilization.rpt`, `u_vw_ram` (8 banks x 16,384 x 22 = 88 `RAMB36E1`) plus layer-1/datapath memories consume 128 of 135 available `RAMB36E1` blocks (94.81%) on `xc7a100tcsg324-1`, forcing `gen_tw_rams[0..7].u_w_shadow_ram` to spill into 15,468 distributed LUTRAMs (`RAM64M`/`RAM64X1D`, 81.41% of LUTRAMs). This creates a 9,592-fanout address net and `MUXF7`/`MUXF8` readback tree (76.821% routing delay). Closing timing for `mnist_scale` requires either targeting a larger-BRAM part (e.g., `xc7a200t` with 365 BRAMs so `u_w_shadow_ram` fits in BRAM) or lowering the `xc7a100t` clock target to ~55 MHz.
