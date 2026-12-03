## Nexys A7-100T (xc7a100tcsg324-1) Constraints for ft_board_top
## Source: Digilent Nexys-A7-100T-Master.xdc & Nexys A7 Reference Manual

## 100 MHz System Clock (Bank 35, MRCC)
set_property -dict { PACKAGE_PIN E3   IOSTANDARD LVCMOS33 } [get_ports { clk }];
create_clock -period 10.000 -name sys_clk_pin -waveform {0.000 5.000} -add [get_ports { clk }];

## CPU Reset Button (Active-Low)
set_property -dict { PACKAGE_PIN C12  IOSTANDARD LVCMOS33 } [get_ports { rst_n }];

## USB-UART (FT2232HQ)
set_property -dict { PACKAGE_PIN C4   IOSTANDARD LVCMOS33 } [get_ports { uart_rx }];
set_property -dict { PACKAGE_PIN D4   IOSTANDARD LVCMOS33 } [get_ports { uart_tx }];

## Status LEDs (LD0 = locked, LD1 = rx activity, LD2 = error)
set_property -dict { PACKAGE_PIN H17  IOSTANDARD LVCMOS33 } [get_ports { led[0] }];
set_property -dict { PACKAGE_PIN K15  IOSTANDARD LVCMOS33 } [get_ports { led[1] }];
set_property -dict { PACKAGE_PIN J13  IOSTANDARD LVCMOS33 } [get_ports { led[2] }];
