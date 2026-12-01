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
| `small_regression` | `SYNTHESIZED (Vivado)` | 2585 (4.08%) | 3774 (2.98%) | N/A | 0 (0.00%) | 4 (1.67%) |
| `mnist_scale` | `SYNTHESIZED (Vivado)` | 148110 (233.61%) | 47248 (37.26%) | N/A | 0 (0.00%) | 4 (1.67%) |

## Post-Implementation Resource Estimates (`opt/place/route_design`)

| Config | Status | LUTs | FF | Slice | BRAM | DSP |
|---|---|---:|---:|---:|---:|---:|
| `small_regression` | `IMPLEMENTED (Vivado)` | 2533 (4.00%) | 3790 (2.99%) | 1500 | 0 (0.00%) | 4 (1.67%) |
| `mnist_scale` | `PENDING` | N/A (N/A) | N/A (N/A) | N/A | N/A (N/A) | N/A (N/A) |

## Timing Estimates (100 MHz Generic Clock)

| Config | WNS (ns) | WHS (ns) |
|---|---:|---:|
| `small_regression` | -1.988 | 0.035 |
| `mnist_scale` | -4.813 | 0.053 |

## Power Estimates (Vivado `report_power`)

| Config | Total On-Chip (W) | Dynamic (W) | Static (W) |
|---|---:|---:|---:|
| `small_regression` | 0.126 | 0.035 | 0.091 |
| `mnist_scale` | 0.340 | 0.248 | 0.092 |

## Raw Report Directories

- Small regression: `reports/vivado/small_regression/`
- MNIST-scale: `reports/vivado/mnist_scale/`
