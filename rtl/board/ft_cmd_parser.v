// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_cmd_parser #(
    parameter integer IN_DIM         = 4,
    parameter integer OUT_DIM        = 3,
    parameter integer W_ADDR_W       = 5,
    parameter integer B_ADDR_W       = 3,
    parameter integer MAX_PAYLOAD    = 64,
    parameter integer TIMEOUT_CYCLES = 10000000
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                rx_valid,
    input  wire [7:0]          rx_data,
    input  wire                framing_err,
    output reg                 tx_valid,
    output reg  [7:0]          tx_data,
    input  wire                tx_ready,
    input  wire [7:0]          status_in,
    output reg                 err_pulse,
    output reg                 host_lock,

    // Core control & status
    output reg                 core_start,
    output reg                 core_freeze,
    input  wire                core_busy,
    input  wire                core_done,

    // Core streaming I/O
    output reg                 x_valid,
    input  wire                x_ready,
    output reg  [15:0]         x_data,
    output reg                 y_valid,
    input  wire                y_ready,
    output reg  [15:0]         y_data,
    input  wire                pred_valid,
    output wire                pred_ready,
    input  wire [15:0]         pred_data,
    input  wire                loss_valid,
    output wire                loss_ready,
    input  wire [15:0]         loss_data,

    // Core host memory ports
    output reg                 w_wr_en,
    output reg  [W_ADDR_W-1:0] w_wr_addr,
    output reg  [15:0]         w_wr_data,
    output reg                 w_rd_en,
    output reg  [W_ADDR_W-1:0] w_rd_addr,
    input  wire [15:0]         w_rd_data,
    input  wire                w_rd_valid,

    output reg                 b_wr_en,
    output reg  [B_ADDR_W-1:0] b_wr_addr,
    output reg  [15:0]         b_wr_data,
    output reg                 b_rd_en,
    output reg  [B_ADDR_W-1:0] b_rd_addr,
    input  wire [15:0]         b_rd_data,
    input  wire                b_rd_valid
);
    localparam [7:0] SYNC_BYTE          = 8'hA5;
    localparam [7:0] CMD_PING           = 8'h01;
    localparam [7:0] CMD_WRITE_WEIGHTS  = 8'h02;
    localparam [7:0] CMD_READ_WEIGHTS   = 8'h03;
    localparam [7:0] CMD_WRITE_BIAS     = 8'h04;
    localparam [7:0] CMD_READ_BIAS      = 8'h05;
    localparam [7:0] CMD_RUN_FORWARD    = 8'h06;
    localparam [7:0] CMD_RUN_TRAIN_STEP = 8'h07;
    localparam [7:0] CMD_GET_STATUS     = 8'h08;

    localparam [7:0] RSP_NACK           = 8'hFF;
    localparam [7:0] ERR_UNKNOWN_CMD    = 8'h02;
    localparam [7:0] ERR_CHECKSUM       = 8'h03;
    localparam [7:0] ERR_BAD_LEN        = 8'h04;
    localparam [7:0] ERR_TIMEOUT        = 8'h05;
    localparam [7:0] ERR_BUSY           = 8'h06;

    localparam [3:0] ST_SYNC      = 4'd0;
    localparam [3:0] ST_CMD       = 4'd1;
    localparam [3:0] ST_LEN_HI    = 4'd2;
    localparam [3:0] ST_LEN_LO    = 4'd3;
    localparam [3:0] ST_PAYLOAD   = 4'd4;
    localparam [3:0] ST_CHK       = 4'd5;
    localparam [3:0] ST_EXEC      = 4'd6;
    localparam [3:0] ST_MEM_RD    = 4'd7;
    localparam [3:0] ST_CORE_FEED = 4'd8;
    localparam [3:0] ST_CORE_WAIT = 4'd9;
    localparam [3:0] ST_SEND      = 4'd10;

    localparam integer MAX_RSP = 4 + MAX_PAYLOAD + 1;

    reg [3:0]  state;
    reg [7:0]  cmd_reg;
    reg [15:0] len_reg;
    reg [15:0] pay_cnt;
    reg [7:0]  chk_acc;
    reg [31:0] timeout_cnt;

    reg [15:0] cur_addr;
    reg [15:0] rd_cnt;
    reg        rd_wait;

    reg [7:0]  pay_buf [0:MAX_PAYLOAD-1];
    reg [7:0]  rsp_buf [0:MAX_RSP-1];
    reg [7:0]  rsp_len;
    reg [7:0]  rsp_idx;
    reg [7:0]  rsp_chk;

    reg [7:0]  feed_idx;
    reg [7:0]  pred_cnt;
    reg [15:0] loss_reg;

    assign pred_ready = (state == ST_CORE_WAIT || state == ST_CORE_FEED);
    assign loss_ready = (state == ST_CORE_WAIT || state == ST_CORE_FEED);

    integer i;

    /* verilator lint_off WIDTHTRUNC */
    /* verilator lint_off WIDTHEXPAND */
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
            host_lock   <= 1'b0;
            core_start  <= 1'b0;
            core_freeze <= 1'b0;
            x_valid     <= 1'b0;
            x_data      <= 16'd0;
            y_valid     <= 1'b0;
            y_data      <= 16'd0;
            w_wr_en     <= 1'b0;
            w_wr_addr   <= {W_ADDR_W{1'b0}};
            w_wr_data   <= 16'd0;
            w_rd_en     <= 1'b0;
            w_rd_addr   <= {W_ADDR_W{1'b0}};
            b_wr_en     <= 1'b0;
            b_wr_addr   <= {B_ADDR_W{1'b0}};
            b_wr_data   <= 16'd0;
            b_rd_en     <= 1'b0;
            b_rd_addr   <= {B_ADDR_W{1'b0}};
            cur_addr    <= 16'd0;
            rd_cnt      <= 16'd0;
            rd_wait     <= 1'b0;
            rsp_len     <= 8'd0;
            rsp_idx     <= 8'd0;
            rsp_chk     <= 8'd0;
            feed_idx    <= 8'd0;
            pred_cnt    <= 8'd0;
            loss_reg    <= 16'd0;
            for (i = 0; i < MAX_PAYLOAD; i = i + 1) pay_buf[i] <= 8'd0;
            for (i = 0; i < MAX_RSP; i = i + 1) rsp_buf[i] <= 8'd0;
        end else begin
            err_pulse  <= 1'b0;
            core_start <= 1'b0;
            w_wr_en    <= 1'b0;
            w_rd_en    <= 1'b0;
            b_wr_en    <= 1'b0;
            b_rd_en    <= 1'b0;

            if (framing_err) begin
                err_pulse <= 1'b1;
            end

            case (state)
                ST_SYNC: begin
                    tx_valid    <= 1'b0;
                    host_lock   <= 1'b0;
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
                        if (rx_data == CMD_WRITE_WEIGHTS || rx_data == CMD_READ_WEIGHTS ||
                            rx_data == CMD_WRITE_BIAS    || rx_data == CMD_READ_BIAS) begin
                            host_lock <= 1'b1;
                        end
                        state <= ST_LEN_HI;
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 8'd6;
                        rsp_idx    <= 8'd0;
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
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 8'd6;
                        rsp_idx    <= 8'd0;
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
                            host_lock  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 8'd6;
                            rsp_idx    <= 8'd0;
                            state      <= ST_SEND;
                        end else if ({len_reg[15:8], rx_data} == 16'd0) begin
                            state <= ST_CHK;
                        end else begin
                            state <= ST_PAYLOAD;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 8'd6;
                        rsp_idx    <= 8'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_PAYLOAD: begin
                    if (rx_valid) begin
                        pay_buf[pay_cnt[5:0]] <= rx_data;
                        chk_acc               <= chk_acc ^ rx_data;
                        timeout_cnt           <= 32'd0;
                        if (pay_cnt + 16'd1 >= len_reg) begin
                            state <= ST_CHK;
                        end else begin
                            pay_cnt <= pay_cnt + 16'd1;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 8'd6;
                        rsp_idx    <= 8'd0;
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
                            host_lock  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_CHECKSUM;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_CHECKSUM;
                            rsp_len    <= 8'd6;
                            rsp_idx    <= 8'd0;
                            state      <= ST_SEND;
                        end else begin
                            state <= ST_EXEC;
                        end
                    end else if (timeout_cnt >= TIMEOUT_CYCLES - 1) begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_TIMEOUT;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_TIMEOUT;
                        rsp_len    <= 8'd6;
                        rsp_idx    <= 8'd0;
                        state      <= ST_SEND;
                    end else begin
                        timeout_cnt <= timeout_cnt + 32'd1;
                    end
                end

                ST_EXEC: begin
                    rsp_idx <= 8'd0;
                    if (cmd_reg == CMD_PING) begin
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= CMD_PING | 8'h80;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= 8'hAA;
                        rsp_buf[5] <= (CMD_PING | 8'h80) ^ 8'h00 ^ 8'h01 ^ 8'hAA;
                        rsp_len    <= 8'd6;
                        state      <= ST_SEND;
                    end else if (cmd_reg == CMD_GET_STATUS) begin
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= CMD_GET_STATUS | 8'h80;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= status_in;
                        rsp_buf[5] <= (CMD_GET_STATUS | 8'h80) ^ 8'h00 ^ 8'h01 ^ status_in;
                        rsp_len    <= 8'd6;
                        state      <= ST_SEND;
                    end else if (core_busy) begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_BUSY;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BUSY;
                        rsp_len    <= 8'd6;
                        state      <= ST_SEND;
                    end else if (cmd_reg == CMD_WRITE_WEIGHTS || cmd_reg == CMD_WRITE_BIAS) begin
                        if (len_reg < 16'd4 || (len_reg[0] != 1'b0)) begin
                            err_pulse  <= 1'b1;
                            host_lock  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 8'd6;
                            state      <= ST_SEND;
                        end else begin
                            cur_addr <= {pay_buf[0], pay_buf[1]};
                            pay_cnt  <= 16'd2;
                            state    <= ST_MEM_RD;
                        end
                    end else if (cmd_reg == CMD_READ_WEIGHTS || cmd_reg == CMD_READ_BIAS) begin
                        if (len_reg != 16'd4) begin
                            err_pulse  <= 1'b1;
                            host_lock  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 8'd6;
                            state      <= ST_SEND;
                        end else begin
                            cur_addr <= {pay_buf[0], pay_buf[1]};
                            rd_cnt   <= {pay_buf[2], pay_buf[3]};
                            rd_wait  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= cmd_reg | 8'h80;
                            rsp_buf[2] <= pay_buf[2] >> 7;
                            rsp_buf[3] <= {pay_buf[3][6:0], 1'b0};
                            rsp_chk    <= (cmd_reg | 8'h80) ^ (pay_buf[2] >> 7) ^ {pay_buf[3][6:0], 1'b0};
                            rsp_len    <= 8'd4;
                            state      <= ST_MEM_RD;
                        end
                    end else if (cmd_reg == CMD_RUN_FORWARD) begin
                        if (len_reg != (IN_DIM[15:0] << 1)) begin
                            err_pulse  <= 1'b1;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 8'd6;
                            state      <= ST_SEND;
                        end else begin
                            core_start  <= 1'b1;
                            core_freeze <= 1'b1;
                            feed_idx    <= 8'd0;
                            pred_cnt    <= 8'd0;
                            x_valid     <= 1'b1;
                            x_data      <= {pay_buf[0], pay_buf[1]};
                            y_valid     <= 1'b1;
                            y_data      <= 16'd0;
                            state       <= ST_CORE_FEED;
                        end
                    end else if (cmd_reg == CMD_RUN_TRAIN_STEP) begin
                        if (len_reg != ((IN_DIM[15:0] + OUT_DIM[15:0]) << 1)) begin
                            err_pulse  <= 1'b1;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= RSP_NACK;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h01;
                            rsp_buf[4] <= ERR_BAD_LEN;
                            rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_BAD_LEN;
                            rsp_len    <= 8'd6;
                            state      <= ST_SEND;
                        end else begin
                            core_start  <= 1'b1;
                            core_freeze <= 1'b0;
                            feed_idx    <= 8'd0;
                            pred_cnt    <= 8'd0;
                            x_valid     <= 1'b1;
                            x_data      <= {pay_buf[0], pay_buf[1]};
                            y_valid     <= 1'b1;
                            y_data      <= {pay_buf[IN_DIM*2], pay_buf[IN_DIM*2 + 1]};
                            state       <= ST_CORE_FEED;
                        end
                    end else begin
                        err_pulse  <= 1'b1;
                        host_lock  <= 1'b0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= RSP_NACK;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= 8'h01;
                        rsp_buf[4] <= ERR_UNKNOWN_CMD;
                        rsp_buf[5] <= RSP_NACK ^ 8'h00 ^ 8'h01 ^ ERR_UNKNOWN_CMD;
                        rsp_len    <= 8'd6;
                        state      <= ST_SEND;
                    end
                end

                ST_MEM_RD: begin
                    if (cmd_reg == CMD_WRITE_WEIGHTS || cmd_reg == CMD_WRITE_BIAS) begin
                        if (pay_cnt >= len_reg) begin
                            host_lock  <= 1'b0;
                            rsp_buf[0] <= SYNC_BYTE;
                            rsp_buf[1] <= cmd_reg | 8'h80;
                            rsp_buf[2] <= 8'h00;
                            rsp_buf[3] <= 8'h00;
                            rsp_buf[4] <= (cmd_reg | 8'h80);
                            rsp_len    <= 8'd5;
                            state      <= ST_SEND;
                        end else begin
                            if (cmd_reg == CMD_WRITE_WEIGHTS) begin
                                w_wr_en   <= 1'b1;
                                w_wr_addr <= cur_addr[W_ADDR_W-1:0];
                                w_wr_data <= {pay_buf[pay_cnt[5:0]], pay_buf[pay_cnt[5:0] + 6'd1]};
                            end else begin
                                b_wr_en   <= 1'b1;
                                b_wr_addr <= cur_addr[B_ADDR_W-1:0];
                                b_wr_data <= {pay_buf[pay_cnt[5:0]], pay_buf[pay_cnt[5:0] + 6'd1]};
                            end
                            cur_addr <= cur_addr + 16'd1;
                            pay_cnt  <= pay_cnt + 16'd2;
                        end
                    end else begin
                        if (rd_cnt == 16'd0) begin
                            host_lock        <= 1'b0;
                            rsp_buf[rsp_len] <= rsp_chk;
                            rsp_len          <= rsp_len + 8'd1;
                            state            <= ST_SEND;
                        end else if (!rd_wait) begin
                            if (cmd_reg == CMD_READ_WEIGHTS) begin
                                w_rd_en   <= 1'b1;
                                w_rd_addr <= cur_addr[W_ADDR_W-1:0];
                            end else begin
                                b_rd_en   <= 1'b1;
                                b_rd_addr <= cur_addr[B_ADDR_W-1:0];
                            end
                            rd_wait <= 1'b1;
                        end else if ((cmd_reg == CMD_READ_WEIGHTS && w_rd_valid) ||
                                     (cmd_reg == CMD_READ_BIAS    && b_rd_valid)) begin
                            rd_wait <= 1'b0;
                            cur_addr <= cur_addr + 16'd1;
                            rd_cnt   <= rd_cnt - 16'd1;
                            if (cmd_reg == CMD_READ_WEIGHTS) begin
                                rsp_buf[rsp_len]        <= w_rd_data[15:8];
                                rsp_buf[rsp_len + 8'd1] <= w_rd_data[7:0];
                                rsp_chk                 <= rsp_chk ^ w_rd_data[15:8] ^ w_rd_data[7:0];
                            end else begin
                                rsp_buf[rsp_len]        <= b_rd_data[15:8];
                                rsp_buf[rsp_len + 8'd1] <= b_rd_data[7:0];
                                rsp_chk                 <= rsp_chk ^ b_rd_data[15:8] ^ b_rd_data[7:0];
                            end
                            rsp_len <= rsp_len + 8'd2;
                        end
                    end
                end

                ST_CORE_FEED: begin
                    if (x_valid && x_ready) begin
                        if (feed_idx + 8'd1 >= IN_DIM[7:0]) begin
                            x_valid <= 1'b0;
                        end else begin
                            feed_idx <= feed_idx + 8'd1;
                            x_data   <= {pay_buf[(feed_idx + 8'd1) * 2], pay_buf[(feed_idx + 8'd1) * 2 + 1]};
                        end
                    end
                    if (y_valid && y_ready) begin
                        if (pred_cnt + 8'd1 >= OUT_DIM[7:0]) begin
                            y_valid <= 1'b0;
                        end else begin
                            pred_cnt <= pred_cnt + 8'd1;
                            if (cmd_reg == CMD_RUN_TRAIN_STEP) begin
                                y_data <= {pay_buf[(IN_DIM + pred_cnt + 1) * 2], pay_buf[(IN_DIM + pred_cnt + 1) * 2 + 1]};
                            end
                        end
                    end
                    if ((!x_valid || (x_valid && x_ready && (feed_idx + 8'd1 >= IN_DIM[7:0]))) &&
                        (!y_valid || (y_valid && y_ready && (pred_cnt + 8'd1 >= OUT_DIM[7:0])))) begin
                        pred_cnt <= 8'd0;
                        rsp_buf[0] <= SYNC_BYTE;
                        rsp_buf[1] <= cmd_reg | 8'h80;
                        rsp_buf[2] <= 8'h00;
                        rsp_buf[3] <= (cmd_reg == CMD_RUN_TRAIN_STEP) ? ((OUT_DIM[7:0] + 8'd1) << 1) : (OUT_DIM[7:0] << 1);
                        rsp_chk    <= (cmd_reg | 8'h80) ^ ((cmd_reg == CMD_RUN_TRAIN_STEP) ? ((OUT_DIM[7:0] + 8'd1) << 1) : (OUT_DIM[7:0] << 1));
                        rsp_len    <= 8'd4;
                        state      <= ST_CORE_WAIT;
                    end
                end

                ST_CORE_WAIT: begin
                    if (pred_valid) begin
                        rsp_buf[rsp_len]        <= pred_data[15:8];
                        rsp_buf[rsp_len + 8'd1] <= pred_data[7:0];
                        rsp_chk                 <= rsp_chk ^ pred_data[15:8] ^ pred_data[7:0];
                        rsp_len                 <= rsp_len + 8'd2;
                    end
                    if (loss_valid) begin
                        loss_reg <= loss_data;
                    end
                    if (core_done) begin
                        if (cmd_reg == CMD_RUN_TRAIN_STEP) begin
                            rsp_buf[rsp_len]        <= loss_reg[15:8];
                            rsp_buf[rsp_len + 8'd1] <= loss_reg[7:0];
                            rsp_buf[rsp_len + 8'd2] <= rsp_chk ^ loss_reg[15:8] ^ loss_reg[7:0];
                            rsp_len                 <= rsp_len + 8'd3;
                        end else begin
                            rsp_buf[rsp_len] <= rsp_chk;
                            rsp_len          <= rsp_len + 8'd1;
                        end
                        state <= ST_SEND;
                    end
                end

                ST_SEND: begin
                    if (!tx_valid) begin
                        if (tx_ready) begin
                            tx_valid <= 1'b1;
                            tx_data  <= rsp_buf[rsp_idx];
                        end
                    end else begin
                        tx_valid <= 1'b0;
                        if (rsp_idx + 8'd1 >= rsp_len) begin
                            state <= ST_SYNC;
                        end else begin
                            rsp_idx <= rsp_idx + 8'd1;
                        end
                    end
                end

                default: state <= ST_SYNC;
            endcase
        end
    end
    /* verilator lint_on WIDTHEXPAND */
    /* verilator lint_on WIDTHTRUNC */
endmodule
