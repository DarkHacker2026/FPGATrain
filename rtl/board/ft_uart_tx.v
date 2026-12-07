// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_uart_tx #(
    parameter integer CLK_HZ = 100000000,
    parameter integer BAUD   = 115200
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       tx_valid,
    input  wire [7:0] tx_data,
    output wire       tx_ready,
    output reg        tx_serial
);
    localparam integer CLKS_PER_BIT = (CLK_HZ + (BAUD / 2)) / BAUD;
    localparam integer CNT_W        = (CLKS_PER_BIT <= 1) ? 1 : $clog2(CLKS_PER_BIT + 1);

    localparam [1:0] ST_IDLE  = 2'd0;
    localparam [1:0] ST_START = 2'd1;
    localparam [1:0] ST_DATA  = 2'd2;
    localparam [1:0] ST_STOP  = 2'd3;

    reg [1:0]       state;
    reg [CNT_W-1:0] clk_cnt;
    reg [2:0]       bit_idx;
    reg [7:0]       data_reg;

    assign tx_ready = (state == ST_IDLE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= ST_IDLE;
            clk_cnt   <= {CNT_W{1'b0}};
            bit_idx   <= 3'd0;
            data_reg  <= 8'd0;
            tx_serial <= 1'b1;
        end else begin
            case (state)
                ST_IDLE: begin
                    tx_serial <= 1'b1;
                    clk_cnt   <= {CNT_W{1'b0}};
                    bit_idx   <= 3'd0;
                    if (tx_valid) begin
                        data_reg <= tx_data;
                        state    <= ST_START;
                    end
                end

                ST_START: begin
                    tx_serial <= 1'b0;
                    if (clk_cnt == CLKS_PER_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt <= {CNT_W{1'b0}};
                        state   <= ST_DATA;
                    end else begin
                        clk_cnt <= clk_cnt + {{(CNT_W-1){1'b0}}, 1'b1};
                    end
                end

                ST_DATA: begin
                    tx_serial <= data_reg[bit_idx];
                    if (clk_cnt == CLKS_PER_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt <= {CNT_W{1'b0}};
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
                    tx_serial <= 1'b1;
                    if (clk_cnt == CLKS_PER_BIT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}) begin
                        clk_cnt <= {CNT_W{1'b0}};
                        state   <= ST_IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + {{(CNT_W-1){1'b0}}, 1'b1};
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
