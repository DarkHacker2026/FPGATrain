file mkdir reports/vivado/board_top
read_verilog [list \
    rtl/ft_sync_ram.v \
    rtl/ft_lfsr.v \
    rtl/ft_stoch_round.v \
    rtl/ft_fx_mac.v \
    rtl/ft_dense_fwd.v \
    rtl/ft_relu.v \
    rtl/ft_loss_grad.v \
    rtl/ft_dense_bwd.v \
    rtl/ft_relu_grad.v \
    rtl/ft_pow2_scale.v \
    rtl/ft_momentum.v \
    rtl/ft_sgd_update.v \
    rtl/ft_precision_ctl.v \
    rtl/ft_replay_buf.v \
    rtl/ft_task_gate.v \
    rtl/ft_train_ctrl.v \
    rtl/ft_mlp_trainer.v \
    rtl/board/ft_uart_rx.v \
    rtl/board/ft_uart_tx.v \
    rtl/board/ft_reset_sync.v \
    rtl/board/ft_clk_gen.v \
    rtl/board/ft_cmd_parser.v \
    rtl/board/ft_board_top.v \
]
read_xdc constraints/nexys_a7_100t.xdc
synth_design -top ft_board_top -part xc7a100tcsg324-1 -include_dirs rtl
report_utilization -file reports/vivado/board_top/synth_utilization.rpt
report_timing_summary -file reports/vivado/board_top/synth_timing.rpt
opt_design
place_design
route_design
report_utilization -file reports/vivado/board_top/impl_utilization.rpt
report_timing_summary -file reports/vivado/board_top/impl_timing.rpt
