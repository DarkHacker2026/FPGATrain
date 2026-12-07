// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_uart_rx #(
    parameter integer CLK_HZ = 100000000,
    parameter integer BAUD   = 115200
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rx_serial,
    output reg        rx_valid,
    output reg  [7:0] rx_data,
    output reg        framing_err
);
    localparam integer CLKS_PER_BIT = (CLK_HZ + (BAUD / 2)) / BAUD;
    localparam integer HALF_BIT     = CLKS_PER_BIT / 2;
    localparam integer CNT_W        = (CLKS_PER_BIT <= 1) ? 1 : $clog2(CLKS_PER_BIT + 1);

    localparam [1:0] ST_IDLE  = 2'd0;
    localparam [1:0] ST_START = 2'd1;
    localparam [1:0] ST_DATA  = 2'd2;
    localparam [1:0] ST_STOP  = 2'd3;

    reg             rx_sync_0;
    reg             rx_sync_1;
    reg [1:0]       state;
    reg [CNT_W-1:0] clk_cnt;
    reg [2:0]       bit_idx;
    reg [7:0]       shift_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync_0   <= 1'b1;
            rx_sync_1   <= 1'b1;
            state       <= ST_IDLE;
            clk_cnt     <= {CNT_W{1'b0}};
            bit_idx     <= 3'd0;
            shift_reg   <= 8'd0;
            rx_valid    <= 1'b0;
            rx_data     <= 8'd0;
            framing_err <= 1'b0;
        end else begin
            rx_sync_0   <= rx_serial;
            rx_sync_1   <= rx_sync_0;
            rx_valid    <= 1'b0;
            framing_err <= 1'b0;

            case (state)
                ST_IDLE: begin
                    clk_cnt <= {CNT_W{1'b0}};
                    bit_idx <= 3'd0;
                    if (rx_sync_1 == 1'b0) begin
                        state <= ST_START;
                    end
                end

                ST_START: begin
                    if (clk_cnt == HALF_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt <= {CNT_W{1'b0}};
                        if (rx_sync_1 == 1'b0) begin
                            state <= ST_DATA;
                        end else begin
                            state <= ST_IDLE;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + {{(CNT_W-1){1'b0}}, 1'b1};
                    end
                end

                ST_DATA: begin
                    if (clk_cnt == CLKS_PER_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt            <= {CNT_W{1'b0}};
                        shift_reg[bit_idx] <= rx_sync_1;
                        if (bit_idx == 3'd7) begin
                            state <= ST_STOP;
                        end else begin
                            bit_idx <= bit_idx + 3'd1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + {{(CNT_W-1){1'b0}}, 1'b1};
                    end
                end

                ST_STOP: begin
                    if (clk_cnt == CLKS_PER_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt <= {CNT_W{1'b0}};
                        state   <= ST_IDLE;
                        if (rx_sync_1 == 1'b1) begin
                            rx_valid <= 1'b1;
                            rx_data  <= shift_reg;
                        end else begin
                            framing_err <= 1'b1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + {{(CNT_W-1){1'b0}}, 1'b1};
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
