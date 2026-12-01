# SPDX-License-Identifier: Apache-2.0
# Non-interactive Vivado implementation (opt/place/route) flow for ft_mlp_trainer.
#
# Usage:
#   vivado -mode batch -source scripts/vivado/run_vivado_impl.tcl \
#     -tclargs <cfg_name> <part> <top> <rtl_dir> <out_dir>

set cfg_name [expr {[llength $argv] >= 1 ? [lindex $argv 0] : "small_regression"}]
set part     [expr {[llength $argv] >= 2 ? [lindex $argv 1] : "xc7a100tcsg324-1"}]
set top      [expr {[llength $argv] >= 3 ? [lindex $argv 2] : "ft_mlp_trainer"}]
set rtl_dir  [expr {[llength $argv] >= 4 ? [lindex $argv 3] : "rtl"}]
set out_dir  [expr {[llength $argv] >= 5 ? [lindex $argv 4] : "reports/vivado/${cfg_name}"}]

file mkdir $out_dir
set synth_dcp "${out_dir}/post_synth.dcp"

if {[file exists $synth_dcp]} {
    puts "INFO: Opening existing synthesized checkpoint: ${synth_dcp}"
    open_checkpoint $synth_dcp
} else {
    puts "INFO: No post_synth.dcp found; running synthesis first."
    source "[file dirname [info script]]/run_vivado_synth.tcl"
}

opt_design
place_design
route_design

write_checkpoint -force "${out_dir}/post_route.dcp"
report_utilization -file "${out_dir}/impl_utilization.rpt"
report_ram_utilization -file "${out_dir}/impl_ram_utilization.rpt"
report_timing_summary -file "${out_dir}/impl_timing.rpt"
report_power -file "${out_dir}/impl_power.rpt"

puts "INFO: Vivado implementation complete for ${cfg_name} -> ${out_dir}"
