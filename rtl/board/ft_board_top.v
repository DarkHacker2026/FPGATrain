// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0
`timescale 1ns/1ps

module ft_board_top #(
    parameter integer OUT_MHZ        = 100,
    parameter integer BAUD           = 115200,
    parameter integer MAX_PAYLOAD    = 64,
    parameter integer TIMEOUT_CYCLES = 10000000
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire [2:0] led
);
    localparam integer CLK_HZ = OUT_MHZ * 1000000;

    wire sys_clk;
    wire mmcm_locked;
    wire sys_rst_n;

    wire       rx_valid;
    wire [7:0] rx_data;
    wire       framing_err;
    wire       tx_valid;
    wire [7:0] tx_data;
    wire       tx_ready;
    wire       err_pulse;

    reg        rx_act_r;
    reg        err_sticky_r;

    ft_clk_gen #(
        .OUT_MHZ (OUT_MHZ)
    ) u_clk_gen (
        .clk_in  (clk),
        .rst_n   (rst_n),
        .clk_out (sys_clk),
        .locked  (mmcm_locked)
    );

    ft_reset_sync u_reset_sync (
        .clk         (sys_clk),
        .ext_rst_n   (rst_n),
        .mmcm_locked (mmcm_locked),
        .rst_n_sync  (sys_rst_n)
    );

    ft_uart_rx #(
        .CLK_HZ (CLK_HZ),
        .BAUD   (BAUD)
    ) u_uart_rx (
        .clk         (sys_clk),
        .rst_n       (sys_rst_n),
        .rx_serial   (uart_rx),
        .rx_valid    (rx_valid),
        .rx_data     (rx_data),
        .framing_err (framing_err)
    );

    ft_uart_tx #(
        .CLK_HZ (CLK_HZ),
        .BAUD   (BAUD)
    ) u_uart_tx (
        .clk       (sys_clk),
        .rst_n     (sys_rst_n),
        .tx_valid  (tx_valid),
        .tx_data   (tx_data),
        .tx_ready  (tx_ready),
        .tx_serial (uart_tx)
    );

    ft_cmd_parser #(
        .MAX_PAYLOAD    (MAX_PAYLOAD),
        .TIMEOUT_CYCLES (TIMEOUT_CYCLES)
    ) u_cmd_parser (
        .clk         (sys_clk),
        .rst_n       (sys_rst_n),
        .rx_valid    (rx_valid),
        .rx_data     (rx_data),
        .framing_err (framing_err),
        .tx_valid    (tx_valid),
        .tx_data     (tx_data),
        .tx_ready    (tx_ready),
        .status_in   ({5'd0, err_sticky_r, rx_act_r, mmcm_locked}),
        .err_pulse   (err_pulse)
    );

    always @(posedge sys_clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            rx_act_r     <= 1'b0;
            err_sticky_r <= 1'b0;
        end else begin
            if (rx_valid) begin
                rx_act_r <= ~rx_act_r;
            end
            if (err_pulse) begin
                err_sticky_r <= 1'b1;
            end
        end
    end

    assign led = {err_sticky_r, rx_act_r, mmcm_locked};
endmodule
