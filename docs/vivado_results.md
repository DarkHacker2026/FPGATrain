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
| `small_regression` | `SYNTHESIZED (Vivado)` | 2844 (4.49%) | 3927 (3.10%) | N/A | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `SYNTHESIZED (Vivado)` | 156153 (246.30%) | 62183 (49.04%) | N/A | 130 (96.30%) | 10 (4.17%) |

## Post-Implementation Resource Estimates (`opt/place/route_design`)

| Config | Status | LUTs | FF | Slice | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| `small_regression` | `IMPLEMENTED (Vivado)` | 2789 (4.40%) | 4003 (3.16%) | 1698 | 0 (0.00%) | 8 (3.33%) |
| `mnist_scale` | `PENDING` | N/A (N/A) | N/A (N/A) | N/A | N/A (N/A) | N/A (N/A) |

## Timing Estimates (100 MHz Generic Clock)

| Config | WNS (ns) | WHS (ns) |
|---|---:|---:|
| `small_regression` | -2.252 | 0.027 |
| `mnist_scale` | -4.717 | 0.172 |

## Power Estimates (Vivado `report_power`)

| Config | Total On-Chip (W) | Dynamic (W) | Static (W) |
|---|---:|---:|---:|
| `small_regression` | 0.118 | 0.034 | 0.084 |
| `mnist_scale` | 0.639 | 0.547 | 0.092 |

## Raw Report Directories

- Small regression: `reports/vivado/small_regression/`
- MNIST-scale: `reports/vivado/mnist_scale/`
