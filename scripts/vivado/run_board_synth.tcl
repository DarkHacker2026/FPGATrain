file mkdir reports/vivado/board_top
read_verilog [list \
    rtl/board/ft_uart_rx.v \
    rtl/board/ft_uart_tx.v \
    rtl/board/ft_reset_sync.v \
    rtl/board/ft_clk_gen.v \
    rtl/board/ft_cmd_parser.v \
    rtl/board/ft_board_top.v \
]
read_xdc constraints/nexys_a7_100t.xdc
synth_design -top ft_board_top -part xc7a100tcsg324-1
report_utilization -file reports/vivado/board_top/synth_utilization.rpt
report_timing_summary -file reports/vivado/board_top/synth_timing.rpt
