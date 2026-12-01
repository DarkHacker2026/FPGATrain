# Vivado Synthesis & Implementation Flow

Non-interactive AMD Vivado flow for `ft_mlp_trainer` targeting Artix-7 (`xc7a100tcsg324-1` by default) without board-specific IP or programming steps.

## Usage

```bash
# 1. Small regression configuration (2-layer 4->4->3)
vivado -mode batch -source scripts/vivado/run_vivado_synth.tcl -tclargs small_regression xc7a100tcsg324-1 ft_mlp_trainer rtl reports/vivado/small_regression
vivado -mode batch -source scripts/vivado/run_vivado_impl.tcl  -tclargs small_regression xc7a100tcsg324-1 ft_mlp_trainer rtl reports/vivado/small_regression

# 2. MNIST-scale configuration (2-layer 784->128->10)
vivado -mode batch -source scripts/vivado/run_vivado_synth.tcl -tclargs mnist_scale xc7a100tcsg324-1 ft_mlp_trainer rtl reports/vivado/mnist_scale
vivado -mode batch -source scripts/vivado/run_vivado_impl.tcl  -tclargs mnist_scale xc7a100tcsg324-1 ft_mlp_trainer rtl reports/vivado/mnist_scale

# 3. Collect Markdown summaries
python scripts/vivado/collect_reports.py
```
