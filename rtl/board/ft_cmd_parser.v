// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0
`timescale 1ns/1ps

module ft_cmd_parser #(
    parameter integer MAX_PAYLOAD    = 64,
    parameter integer TIMEOUT_CYCLES = 10000000
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rx_valid,
    input  wire [7:0] rx_data,
    input  wire       framing_err,
    output reg        tx_valid,
    output reg  [7:0] tx_data,
    input  wire       tx_ready,
    input  wire [7:0] status_in,
    output reg        err_pulse
);
    localparam [7:0] SYNC_BYTE          = 8'hA5;
    localparam [7:0] CMD_PING           = 8'h01;
    localparam [7:0] CMD_WRITE_WEIGHTS  = 8'h02;
    /* verilator lint_off UNUSEDPARAM */
    localparam [7:0] CMD_READ_WEIGHTS   = 8'h03;
    localparam [7:0] CMD_WRITE_BIAS     = 8'h04;
    localparam [7:0] CMD_READ_BIAS      = 8'h05;
    localparam [7:0] CMD_RUN_FORWARD    = 8'h06;
    /* verilator lint_on UNUSEDPARAM */
    localparam [7:0] CMD_RUN_TRAIN_STEP = 8'h07;
    localparam [7:0] CMD_GET_STATUS     = 8'h08;

    localparam [7:0] RSP_NACK           = 8'hFF;
    localparam [7:0] ERR_UNSUPPORTED    = 8'h01;
    localparam [7:0] ERR_UNKNOWN_CMD    = 8'h02;
    localparam [7:0] ERR_CHECKSUM       = 8'h03;
    localparam [7:0] ERR_BAD_LEN        = 8'h04;
    localparam [7:0] ERR_TIMEOUT        = 8'h05;

    localparam [2:0] ST_SYNC    = 3'd0;
    localparam [2:0] ST_CMD     = 3'd1;
    localparam [2:0] ST_LEN_HI  = 3'd2;
    localparam [2:0] ST_LEN_LO  = 3'd3;
    localparam [2:0] ST_PAYLOAD = 3'd4;
    localparam [2:0] ST_CHK     = 3'd5;
    localparam [2:0] ST_EXEC    = 3'd6;
    localparam [2:0] ST_SEND    = 3'd7;

    reg [2:0]  state;
    reg [7:0]  cmd_reg;
    reg [15:0] len_reg;
    reg [15:0] pay_cnt;
    reg [7:0]  chk_acc;
    reg [31:0] timeout_cnt;

    reg [7:0]  rsp_buf [0:5];
    reg [2:0]  rsp_len;
    reg [2:0]  rsp_idx;

    wire [7:0] ping_rsp_cmd = CMD_PING | 8'h80;
    wire [7:0] stat_rsp_cmd = CMD_GET_STATUS | 8'h80;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_SYNC;
            cmd_reg     <= 8'd0;
            len_reg     <= 16'd0;
            pay_cnt     <= 16'd0;
            chk_acc     <= 8'd0;
            timeout_cnt <= 32'd0;
            tx_valid    <= 1'b0;
            tx_data     <= 8'd0;
            err_pulse   <= 1'b0;
            rsp_len     <= 3'd0;
            rsp_idx     <= 3'd0;
            rsp_buf[0]  <= 8'd0;
            rsp_buf[1]  <= 8'd0;
            rsp_buf[2]  <= 8'd0;
            rsp_buf[3]  <= 8'd0;
            rsp_buf[4]  <= 8'd0;
            rsp_buf[5]  <= 8'd0;
        end else begin
            err_pulse <= 1'b0;

            if (framing_err) begin
                err_pulse <= 1'b1;
            end

            case (state)
                ST_SYNC: begin
                    tx_valid    <= 1'b0;
                    timeout_cnt <= 32'd0;
                    if (rx_valid && (rx_data == SYNC_BYTE)) begin
                        chk_acc <= 8'd0;
                        state   <= ST_CMD;
                    end
                end

                ST_CMD: begin
                    if (rx_valid) begin
                        cmd_reg     <= rx_data;
                        chk_acc     <= rx_data;
                        timeout_cnt <= 32'd0;
                        state       <= ST_LEN_HI;
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 3'd6;
                        rsp_idx    <= 3'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_LEN_HI: begin
                    if (rx_valid) begin
                        len_reg[15:8] <= rx_data;
                        chk_acc       <= chk_acc ^ rx_data;
                        timeout_cnt   <= 32'd0;
                        state         <= ST_LEN_LO;
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 3'd6;
                        rsp_idx    <= 3'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_LEN_LO: begin
                    if (rx_valid) begin
                        len_reg[7:0] <= rx_data;
                        chk_acc      <= chk_acc ^ rx_data;
                        pay_cnt      <= 16'd0;
                        timeout_cnt  <= 32'd0;
                        if ({len_reg[15:8], rx_data} > MAX_PAYLOAD[15:0]) begin
                            err_pulse  <= 1'b1;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 3'd6;
                            rsp_idx    <= 3'd0;
                            state      <= ST_SEND;
                        end else if ({len_reg[15:8], rx_data} == 16'd0) begin
                            state <= ST_CHK;
                        end else begin
                            state <= ST_PAYLOAD;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 3'd6;
                        rsp_idx    <= 3'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_PAYLOAD: begin
                    if (rx_valid) begin
                        chk_acc     <= chk_acc ^ rx_data;
                        timeout_cnt <= 32'd0;
                        if (pay_cnt + 16'd1 >= len_reg) begin
                            state <= ST_CHK;
                        end else begin
                            pay_cnt <= pay_cnt + 16'd1;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 3'd6;
                        rsp_idx    <= 3'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_CHK: begin
                    if (rx_valid) begin
                        timeout_cnt <= 32'd0;
                        if (rx_data != chk_acc) begin
                            err_pulse  <= 1'b1;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_CHECKSUM;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_CHECKSUM;
                            rsp_len    <= 3'd6;
                            rsp_idx    <= 3'd0;
                            state      <= ST_SEND;
                        end else begin
                            state <= ST_EXEC;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 3'd6;
                        rsp_idx    <= 3'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_EXEC: begin
                    rsp_idx <= 3'd0;
                    if (cmd_reg == CMD_PING) begin
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= ping_rsp_cmd;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= 8'hAA;
                        rsp_buf[5] <= ping_rsp_cmd ^ 8'h00 ^ 8'h01 ^ 8'hAA;
                        rsp_len    <= 3'd6;
                    end else if (cmd_reg == CMD_GET_STATUS) begin
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= stat_rsp_cmd;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= status_in;
                        rsp_buf[5] <= stat_rsp_cmd ^ 8'h00 ^ 8'h01 ^ status_in;
                        rsp_len    <= 3'd6;
                    end else if (cmd_reg >= CMD_WRITE_WEIGHTS && cmd_reg <= CMD_RUN_TRAIN_STEP) begin
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_UNSUPPORTED;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_UNSUPPORTED;
                        rsp_len    <= 3'd6;
                    end else begin
                        err_pulse  <= 1'b1;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_UNKNOWN_CMD;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_UNKNOWN_CMD;
                        rsp_len    <= 3'd6;
                    end
                    state <= ST_SEND;
                end

                ST_SEND: begin
                    if (!tx_valid) begin
                        if (tx_ready) begin
                            tx_valid <= 1'b1;
                            tx_data  <= rsp_buf[rsp_idx];
                        end
                    end else begin
                        tx_valid <= 1'b0;
                        if (rsp_idx + 3'd1 >= rsp_len) begin
                            state <= ST_SYNC;
                        end else begin
                            rsp_idx <= rsp_idx + 3'd1;
                        end
                    end
                end

                default: state <= ST_SYNC;
            endcase
        end
    end
endmodule
