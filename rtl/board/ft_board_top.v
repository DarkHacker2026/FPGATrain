// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_board_top #(
    parameter integer NUM_LAYERS     = 2,
    parameter integer IN_DIM         = 4,
    parameter integer HIDDEN_DIM     = 4,
    parameter integer OUT_DIM        = 3,
    parameter integer OUT_MHZ        = 100,
    parameter integer BAUD           = 115200,
    parameter integer USE_MOMENTUM   = 0,
    parameter integer MAX_PAYLOAD    = 32,
    parameter integer TIMEOUT_CYCLES = 10000000
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire [2:0] led
);
    localparam integer CLK_HZ   = OUT_MHZ * 1000000;
    localparam integer W0_DEPTH = (NUM_LAYERS == 2) ? (IN_DIM * HIDDEN_DIM) : (IN_DIM * OUT_DIM);
    localparam integer W1_DEPTH = (NUM_LAYERS == 2) ? (HIDDEN_DIM * OUT_DIM) : 0;
    localparam integer TOTAL_W  = W0_DEPTH + W1_DEPTH;
    localparam integer TOTAL_B  = (NUM_LAYERS == 2) ? (HIDDEN_DIM + OUT_DIM) : OUT_DIM;
    localparam integer W_ADDR_W = (TOTAL_W <= 1) ? 1 : $clog2(TOTAL_W);
    localparam integer B_ADDR_W = (TOTAL_B <= 1) ? 1 : $clog2(TOTAL_B);

    wire sys_clk;
    wire mmcm_locked;
    /* verilator lint_off SYNCASYNCNET */
    wire sys_rst_n;
    /* verilator lint_on SYNCASYNCNET */

    wire       rx_valid;
    wire [7:0] rx_data;
    wire       framing_err;
    wire       tx_valid;
    wire [7:0] tx_data;
    wire       tx_ready;
    wire       err_pulse;
    /* verilator lint_off UNUSEDSIGNAL */
    wire       host_lock;
    /* verilator lint_on UNUSEDSIGNAL */

    wire                core_start;
    wire                core_freeze;
    wire                core_busy;
    wire                core_done;
    wire                x_valid;
    wire                x_ready;
    wire [15:0]         x_data;
    wire                y_valid;
    wire                y_ready;
    wire [15:0]         y_data;
    wire                pred_valid;
    wire                pred_ready;
    wire [15:0]         pred_data;
    wire                loss_valid;
    wire                loss_ready;
    wire [15:0]         loss_data;
    wire                w_wr_en;
    wire [W_ADDR_W-1:0] w_wr_addr;
    wire [15:0]         w_wr_data;
    wire                w_rd_en;
    wire [W_ADDR_W-1:0] w_rd_addr;
    wire [15:0]         w_rd_data;
    wire                w_rd_valid;
    wire                b_wr_en;
    wire [B_ADDR_W-1:0] b_wr_addr;
    wire [15:0]         b_wr_data;
    wire                b_rd_en;
    wire [B_ADDR_W-1:0] b_rd_addr;
    wire [15:0]         b_rd_data;
    wire                b_rd_valid;
    wire                fwd_sat_flag;
    wire                bwd_sat_flag;
    wire                opt_sat_flag;
    wire                core_error;

    reg        rx_act_r;
    reg        err_sticky_r;
    reg        done_sticky_r;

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
        .IN_DIM         (IN_DIM),
        .OUT_DIM        (OUT_DIM),
        .W_ADDR_W       (W_ADDR_W),
        .B_ADDR_W       (B_ADDR_W),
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
        .status_in   ({core_error, opt_sat_flag, bwd_sat_flag, fwd_sat_flag, done_sticky_r, core_busy, err_sticky_r, mmcm_locked}),
        .err_pulse   (err_pulse),
        .host_lock   (host_lock),
        .core_start  (core_start),
        .core_freeze (core_freeze),
        .core_busy   (core_busy),
        .core_done   (core_done),
        .x_valid     (x_valid),
        .x_ready     (x_ready),
        .x_data      (x_data),
        .y_valid     (y_valid),
        .y_ready     (y_ready),
        .y_data      (y_data),
        .pred_valid  (pred_valid),
        .pred_ready  (pred_ready),
        .pred_data   (pred_data),
        .loss_valid  (loss_valid),
        .loss_ready  (loss_ready),
        .loss_data   (loss_data),
        .w_wr_en     (w_wr_en),
        .w_wr_addr   (w_wr_addr),
        .w_wr_data   (w_wr_data),
        .w_rd_en     (w_rd_en),
        .w_rd_addr   (w_rd_addr),
        .w_rd_data   (w_rd_data),
        .w_rd_valid  (w_rd_valid),
        .b_wr_en     (b_wr_en),
        .b_wr_addr   (b_wr_addr),
        .b_wr_data   (b_wr_data),
        .b_rd_en     (b_rd_en),
        .b_rd_addr   (b_rd_addr),
        .b_rd_data   (b_rd_data),
        .b_rd_valid  (b_rd_valid)
    );

    /* verilator lint_off PINCONNECTEMPTY */
    /* verilator lint_off PINMISSING */
    ft_mlp_trainer #(
        .NUM_LAYERS (NUM_LAYERS),
        .IN_DIM     (IN_DIM),
        .HIDDEN_DIM (HIDDEN_DIM),
        .OUT_DIM    (OUT_DIM),
        .P          (1),
        .BATCH_SIZE (1)
    ) u_trainer (
        .clk                  (sys_clk),
        .rst                  (~sys_rst_n),
        .start                (core_start),
        .busy                 (core_busy),
        .done                 (core_done),
        .freeze               (core_freeze),
        .task_id              (2'd0),
        .adapt_en             (1'b0),
        .replay_en            (1'b0),
        .use_momentum         (USE_MOMENTUM[0]),
        .cfg_valid            (1'b0),
        .cfg_ready            (),
        .x_valid              (x_valid),
        .x_ready              (x_ready),
        .x_data               (x_data),
        .y_valid              (y_valid),
        .y_ready              (y_ready),
        .y_data               (y_data),
        .pred_valid           (pred_valid),
        .pred_ready           (pred_ready),
        .pred_data            (pred_data),
        .loss_valid           (loss_valid),
        .loss_ready           (loss_ready),
        .loss_data            (loss_data),
        .w_wr_en              (w_wr_en),
        .w_wr_addr            (w_wr_addr),
        .w_wr_data            (w_wr_data),
        .w_rd_en              (w_rd_en),
        .w_rd_addr            (w_rd_addr),
        .w_rd_data            (w_rd_data),
        .w_rd_valid           (w_rd_valid),
        .b_wr_en              (b_wr_en),
        .b_wr_addr            (b_wr_addr),
        .b_wr_data            (b_wr_data),
        .b_rd_en              (b_rd_en),
        .b_rd_addr            (b_rd_addr),
        .b_rd_data            (b_rd_data),
        .b_rd_valid           (b_rd_valid),
        .rep_rd_req_valid     (1'b0),
        .rep_rd_req_ready     (),
        .rep_rd_addr          (5'd0),
        .rep_rd_rand          (1'b0),
        .rep_rd_valid         (),
        .rep_rd_ready         (1'b1),
        .rep_rd_data          (),
        .rep_count            (),
        .fwd_sat_flag         (fwd_sat_flag),
        .bwd_sat_flag         (bwd_sat_flag),
        .opt_sat_flag         (opt_sat_flag),
        .replay_full_flag     (),
        .policy_changed       (),
        .error                (core_error),
        .ext_mem_rd_req_ready (1'b0),
        .ext_mem_rd_data      (16'd0),
        .ext_mem_rd_valid     (1'b0),
        .ext_mem_wr_req_ready (1'b0)
    );
    /* verilator lint_on PINMISSING */
    /* verilator lint_on PINCONNECTEMPTY */

    always @(posedge sys_clk or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            rx_act_r      <= 1'b0;
            err_sticky_r  <= 1'b0;
            done_sticky_r <= 1'b0;
        end else begin
            if (rx_valid) begin
                rx_act_r <= ~rx_act_r;
            end
            if (err_pulse) begin
                err_sticky_r <= 1'b1;
            end
            if (core_start) begin
                done_sticky_r <= 1'b0;
            end else if (core_done) begin
                done_sticky_r <= 1'b1;
            end
        end
    end

    assign led = {err_sticky_r, rx_act_r, mmcm_locked};
endmodule
