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
| `small_regression` | `SYNTHESIZED (Vivado)` | 2348 (3.70%) | 2591 (2.04%) | N/A | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `SYNTHESIZED (Vivado)` | 33448 (52.76%) | 19336 (15.25%) | N/A | 128 (94.81%) | 10 (4.17%) |

## Post-Implementation Resource Estimates (`opt/place/route_design`)

| Config | Status | LUTs | FF | Slice | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| `small_regression` | `IMPLEMENTED (Vivado)` | 2282 (3.60%) | 2607 (2.06%) | 1248 | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `IMPLEMENTED (Vivado)` | 33463 (52.78%) | 19390 (15.29%) | 12980 | 128 (94.81%) | 10 (4.17%) |

## Timing Estimates (100 MHz Generic Clock)

| Config | WNS (ns) | WHS (ns) |
|---|---:|---:|
| `small_regression` | -1.831 | 0.027 |
| `mnist_scale` | -7.928 | 0.028 |

## Power Estimates (Vivado `report_power`)

| Config | Total On-Chip (W) | Dynamic (W) | Static (W) |
|---|---:|---:|---:|
| `small_regression` | 0.112 | 0.028 | 0.084 |
| `mnist_scale` | 0.274 | 0.183 | 0.090 |

## Raw Report Directories

- Small regression: `reports/vivado/small_regression/`
- MNIST-scale: `reports/vivado/mnist_scale/`
