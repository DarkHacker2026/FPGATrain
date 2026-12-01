# SPDX-License-Identifier: Apache-2.0
# Non-interactive Vivado synthesis flow for ft_mlp_trainer (no board-specific IP).
#
# Usage:
#   vivado -mode batch -source scripts/vivado/run_vivado_synth.tcl \
#     -tclargs <cfg_name> <part> <top> <rtl_dir> <out_dir>
#
# Supported cfg_name presets:
#   small_regression : NUM_LAYERS=2 IN_DIM=4   HIDDEN_DIM=4   OUT_DIM=3  P=1 BATCH_SIZE=1
#   mnist_scale      : NUM_LAYERS=2 IN_DIM=784 HIDDEN_DIM=128 OUT_DIM=10 P=1 BATCH_SIZE=1

set cfg_name [expr {[llength $argv] >= 1 ? [lindex $argv 0] : "small_regression"}]
set part     [expr {[llength $argv] >= 2 ? [lindex $argv 1] : "xc7a100tcsg324-1"}]
set top      [expr {[llength $argv] >= 3 ? [lindex $argv 2] : "ft_mlp_trainer"}]
set rtl_dir  [expr {[llength $argv] >= 4 ? [lindex $argv 3] : "rtl"}]
set out_dir  [expr {[llength $argv] >= 5 ? [lindex $argv 4] : "reports/vivado/${cfg_name}"}]

file mkdir $out_dir

if {$cfg_name eq "small_regression"} {
    set p_in_dim 4
    set p_hid_dim 4
    set p_out_dim 3
} elseif {$cfg_name eq "mnist_scale"} {
    set p_in_dim 784
    set p_hid_dim 128
    set p_out_dim 10
} else {
    puts stderr "ERROR: Unknown cfg_name '$cfg_name'. Use 'small_regression' or 'mnist_scale'."
    exit 1
}

set generics [list \
    NUM_LAYERS=2 \
    IN_DIM=${p_in_dim} \
    HIDDEN_DIM=${p_hid_dim} \
    OUT_DIM=${p_out_dim} \
    P=1 \
    BATCH_SIZE=1 \
    ACT_WIDTH=16 ACT_FRAC=10 \
    WEIGHT_WIDTH=16 WEIGHT_FRAC=10 \
    GRAD_WIDTH=16 GRAD_FRAC=12 \
    ACC_WIDTH=38 ACC_FRAC_FWD=20 ACC_FRAC_BWD=22 \
    OPT_STATE_WIDTH=22 OPT_STATE_FRAC=14 \
    LOSS_WIDTH=16 LOSS_FRAC=10 \
    USE_BIAS=1 SCALE_2X=1 \
    LR_SHIFT=-7 MOMENTUM_SHIFT=1 \
    ROUND_MODE=1 SATURATE=1 ADAPT_ENABLE=0 \
    REPLAY_DEPTH=16 SAMPLE_WIDTH=16 LFSR_WIDTH=16 \
    SEED=42405 \
]

set rtl_files [list \
    "${rtl_dir}/ft_sync_ram.v" \
    "${rtl_dir}/ft_lfsr.v" \
    "${rtl_dir}/ft_stoch_round.v" \
    "${rtl_dir}/ft_fx_mac.v" \
    "${rtl_dir}/ft_dense_fwd.v" \
    "${rtl_dir}/ft_relu.v" \
    "${rtl_dir}/ft_loss_grad.v" \
    "${rtl_dir}/ft_dense_bwd.v" \
    "${rtl_dir}/ft_relu_grad.v" \
    "${rtl_dir}/ft_pow2_scale.v" \
    "${rtl_dir}/ft_momentum.v" \
    "${rtl_dir}/ft_sgd_update.v" \
    "${rtl_dir}/ft_precision_ctl.v" \
    "${rtl_dir}/ft_replay_buf.v" \
    "${rtl_dir}/ft_task_gate.v" \
    "${rtl_dir}/ft_train_ctrl.v" \
    "${rtl_dir}/ft_mlp_trainer.v" \
]

puts "INFO: Reading RTL from ${rtl_dir} for ${cfg_name} (${part}, top=${top})"
read_verilog $rtl_files

# Minimal generic 100 MHz clock constraint (10.0 ns period) for timing analysis
set xdc_tmp "${out_dir}/generic_clk.xdc"
set fp [open $xdc_tmp w]
puts $fp "create_clock -period 10.000 -name sys_clk \[get_ports clk\]"
close $fp
read_xdc $xdc_tmp

synth_design -top $top -part $part -include_dirs $rtl_dir -generic $generics -mode out_of_context

write_checkpoint -force "${out_dir}/post_synth.dcp"
report_utilization -file "${out_dir}/synth_utilization.rpt"
report_ram_utilization -file "${out_dir}/synth_ram_utilization.rpt"
report_timing_summary -file "${out_dir}/synth_timing.rpt"
report_power -file "${out_dir}/synth_power.rpt"

puts "INFO: Vivado synthesis complete for ${cfg_name} -> ${out_dir}"
