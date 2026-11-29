// SPDX-License-Identifier: CERN-OHL-P-2.0
// Deterministic training pass scheduler coordinating forward, loss, backward,
// weight gradient, momentum, optimizer update, replay write, and precision policy.
// Contains zero datapath arithmetic and consumes zero LFSR words.

module ft_train_ctrl #(
    parameter NUM_LAYERS   = 2,
    parameter IN_DIM       = 4,
    parameter HIDDEN_DIM   = 4,
    parameter OUT_DIM      = 3,
    parameter BATCH_SIZE   = 1,
    parameter ACT_WIDTH    = 16,
    parameter WEIGHT_WIDTH = 16,
    parameter LOSS_WIDTH   = 16,
    parameter ADDR_WIDTH   = 6,
    /* verilator lint_off UNUSEDPARAM */
    parameter REPLAY_DEPTH = 16,
    parameter LFSR_WIDTH   = 16,
    parameter [31:0] SEED  = 32'h0000A5A5,
    /* verilator lint_on UNUSEDPARAM */
    parameter SAMPLE_WIDTH = 16
) (
    input  wire                     clk,
    input  wire                     rst,

    // Top-level control
    input  wire                     start,
    output wire                     busy,
    output reg                      done,

    input  wire                     freeze,
    input  wire [1:0]               task_id,
    input  wire                     adapt_en,
    input  wire                     replay_en,
    input  wire                     use_momentum,

    input  wire                     cfg_valid,
    output wire                     cfg_ready,

    // External data streams
    input  wire                     x_valid,
    output wire                     x_ready,
    input  wire [ACT_WIDTH-1:0]     x_data,

    input  wire                     y_valid,
    output wire                     y_ready,
    input  wire [ACT_WIDTH-1:0]     y_data,

    output wire                     pred_valid,
    input  wire                     pred_ready,
    output wire [ACT_WIDTH-1:0]     pred_data,

    output reg                      loss_valid,
    input  wire                     loss_ready,
    output reg  [LOSS_WIDTH-1:0]    loss_data,

    // Host weight-memory interface (locked while busy == 1)
    input  wire                     w_wr_en,
    input  wire [ADDR_WIDTH-1:0]    w_wr_addr,
    input  wire [WEIGHT_WIDTH-1:0]  w_wr_data,

    input  wire                     w_rd_en,
    input  wire [ADDR_WIDTH-1:0]    w_rd_addr,
    output wire [WEIGHT_WIDTH-1:0]  w_rd_data,
    output wire                     w_rd_valid,

    // Sticky status outputs (cleared at start of next accepted pass)
    output reg                      fwd_sat_flag,
    output reg                      bwd_sat_flag,
    output reg                      opt_sat_flag,
    output reg                      replay_full_flag,
    output reg                      policy_changed,
    output reg                      error,

    // Datapath / control submodule handshake ports
    output reg                      tg_cfg_valid,
    input  wire                     tg_cfg_ready,
    input  wire                     tg_policy_valid,
    output wire                     tg_policy_ready,
    input  wire                     tg_policy_changed,

    output wire                     dp_x_valid,
    input  wire                     dp_x_ready,
    output wire [ACT_WIDTH-1:0]     dp_x_data,
    output wire                     dp_y_valid,
    input  wire                     dp_y_ready,
    output wire [ACT_WIDTH-1:0]     dp_y_data,

    output reg                      fwd_start,
    input  wire                     fwd_done,
    input  wire                     fwd_in_sat,
    input  wire                     fwd_out_valid,
    output wire                     fwd_out_ready,
    input  wire [ACT_WIDTH-1:0]     fwd_out_data,

    output reg                      loss_start,
    input  wire                     loss_in_valid,
    output wire                     loss_in_ready,
    input  wire [LOSS_WIDTH-1:0]    loss_in_data,
    input  wire                     loss_in_sat,

    output reg                      bwd_start,
    input  wire                     bwd_done,
    input  wire                     bwd_in_sat,
    input  wire [15:0]              bwd_grad_abs_max,

    output reg                      wg_start,
    input  wire                     wg_done,
    input  wire                     wg_in_sat,

    output reg                      mom_start,
    input  wire                     mom_done,
    input  wire                     mom_in_sat,

    output reg                      opt_start,
    output reg                      opt_freeze,
    input  wire                     opt_done,
    input  wire                     opt_in_sat,
    input  wire [15:0]              opt_zero_upd_cnt,
    input  wire [15:0]              opt_w_chg_cnt,

    output wire                     rep_wr_valid,
    input  wire                     rep_wr_ready,
    output wire [SAMPLE_WIDTH-1:0]  rep_wr_data,
    input  wire                     rep_full,

    output reg                      pc_sample_valid,
    input  wire                     pc_sample_ready,
    output wire [15:0]              pc_loss_value,
    output reg  [15:0]              pc_grad_abs_max,
    output reg  [15:0]              pc_saturation_count,
    output reg  [15:0]              pc_zero_update_count,
    output reg  [15:0]              pc_weight_change_count,
    output wire                     pc_task_adapt,
    output wire [1:0]               pc_task_id,
    input  wire                     pc_policy_changed,
    input  wire                     pc_error,

    output wire                     dp_w_wr_en,
    output wire [ADDR_WIDTH-1:0]    dp_w_wr_addr,
    output wire [WEIGHT_WIDTH-1:0]  dp_w_wr_data,
    output wire                     dp_w_rd_en,
    output wire [ADDR_WIDTH-1:0]    dp_w_rd_addr,
    input  wire [WEIGHT_WIDTH-1:0]  dp_w_rd_data,
    input  wire                     dp_w_rd_valid
);

    localparam integer TOTAL_WEIGHTS = (NUM_LAYERS == 1)
        ? (OUT_DIM * IN_DIM)
        : (HIDDEN_DIM * IN_DIM + OUT_DIM * HIDDEN_DIM);
    localparam integer IN_CNT_W   = (IN_DIM <= 1)     ? 1 : $clog2(IN_DIM);
    localparam integer OUT_CNT_W  = (OUT_DIM <= 1)    ? 1 : $clog2(OUT_DIM);
    localparam integer BATCH_W    = (BATCH_SIZE <= 1) ? 1 : $clog2(BATCH_SIZE);

    localparam [3:0] ST_IDLE      = 4'd0;
    localparam [3:0] ST_CFG_WAIT  = 4'd1;
    localparam [3:0] ST_LOAD_X    = 4'd2;
    localparam [3:0] ST_LOAD_Y    = 4'd3;
    localparam [3:0] ST_FWD       = 4'd4;
    localparam [3:0] ST_EMIT_PRED = 4'd5;
    localparam [3:0] ST_LOSS      = 4'd6;
    localparam [3:0] ST_BWD       = 4'd7;
    localparam [3:0] ST_WG        = 4'd8;
    localparam [3:0] ST_MOM       = 4'd9;
    localparam [3:0] ST_OPT       = 4'd10;
    localparam [3:0] ST_REPLAY    = 4'd11;
    localparam [3:0] ST_POLICY    = 4'd12;
    localparam [3:0] ST_DONE      = 4'd13;

    reg [3:0] state;
    reg [IN_CNT_W-1:0]  x_cnt;
    reg [OUT_CNT_W-1:0] y_cnt;
    reg [OUT_CNT_W-1:0] pred_cnt;
    reg [BATCH_W-1:0]   batch_cnt;

    reg       cfg_freeze_q;
    reg [1:0] cfg_task_id_q;
    reg       cfg_adapt_en_q;
    reg       cfg_replay_en_q;
    reg       cfg_use_mom_q;
    reg [LOSS_WIDTH-1:0] loss_q;
    reg       loss_got_q;

    // -------------------------------------------------------------------------
    // Host weight-memory arbitration (locked while busy == 1)
    // -------------------------------------------------------------------------
    wire [31:0] wr_addr_32 = {{(32-ADDR_WIDTH){1'b0}}, w_wr_addr};
    wire [31:0] rd_addr_32 = {{(32-ADDR_WIDTH){1'b0}}, w_rd_addr};
    wire wr_oor = w_wr_en && (wr_addr_32 >= TOTAL_WEIGHTS);
    wire rd_oor = w_rd_en && (rd_addr_32 >= TOTAL_WEIGHTS);
    wire host_mem_err = (~busy) && ((w_wr_en && w_rd_en) || wr_oor || rd_oor);

    assign dp_w_wr_en   = (~busy) && w_wr_en && (~w_rd_en) && (~wr_oor);
    assign dp_w_wr_addr = w_wr_addr;
    assign dp_w_wr_data = w_wr_data;
    assign dp_w_rd_en   = (~busy) && w_rd_en && (~w_wr_en) && (~rd_oor);
    assign dp_w_rd_addr = w_rd_addr;
    assign w_rd_data    = dp_w_rd_data;
    assign w_rd_valid   = dp_w_rd_valid;

    // -------------------------------------------------------------------------
    // Pass-through streaming handshakes
    // -------------------------------------------------------------------------
    assign busy            = (state != ST_IDLE) && (state != ST_CFG_WAIT);
    assign cfg_ready       = (state == ST_IDLE);
    assign tg_policy_ready = (state == ST_CFG_WAIT);

    assign dp_x_valid    = (state == ST_LOAD_X) && x_valid;
    assign dp_x_data     = x_data;
    assign x_ready       = (state == ST_LOAD_X) && dp_x_ready;

    assign dp_y_valid    = (state == ST_LOAD_Y) && y_valid;
    assign dp_y_data     = y_data;
    assign y_ready       = (state == ST_LOAD_Y) && dp_y_ready;

    assign pred_valid    = (state == ST_EMIT_PRED) && fwd_out_valid;
    assign pred_data     = fwd_out_data;
    assign fwd_out_ready = (state == ST_EMIT_PRED) && pred_ready;

    assign loss_in_ready = (state == ST_LOSS) && (~loss_got_q);

    assign rep_wr_valid  = (state == ST_REPLAY) && cfg_replay_en_q && (~rep_full);
    assign rep_wr_data   = loss_q[SAMPLE_WIDTH-1:0];

    assign pc_loss_value = loss_q[15:0];
    assign pc_task_adapt = cfg_adapt_en_q;
    assign pc_task_id    = cfg_task_id_q;

    // -------------------------------------------------------------------------
    // Main 13-stage deterministic FSM
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            state                  <= ST_IDLE;
            done                   <= 1'b0;
            x_cnt                  <= {IN_CNT_W{1'b0}};
            y_cnt                  <= {OUT_CNT_W{1'b0}};
            pred_cnt               <= {OUT_CNT_W{1'b0}};
            batch_cnt              <= {BATCH_W{1'b0}};
            cfg_freeze_q           <= 1'b0;
            cfg_task_id_q          <= 2'd0;
            cfg_adapt_en_q         <= 1'b0;
            cfg_replay_en_q        <= 1'b0;
            cfg_use_mom_q          <= 1'b0;
            loss_q                 <= {LOSS_WIDTH{1'b0}};
            loss_got_q             <= 1'b0;
            loss_valid             <= 1'b0;
            loss_data              <= {LOSS_WIDTH{1'b0}};
            fwd_sat_flag           <= 1'b0;
            bwd_sat_flag           <= 1'b0;
            opt_sat_flag           <= 1'b0;
            replay_full_flag       <= 1'b0;
            policy_changed         <= 1'b0;
            error                  <= 1'b0;
            tg_cfg_valid           <= 1'b0;
            fwd_start              <= 1'b0;
            loss_start             <= 1'b0;
            bwd_start              <= 1'b0;
            wg_start               <= 1'b0;
            mom_start              <= 1'b0;
            opt_start              <= 1'b0;
            opt_freeze             <= 1'b0;
            pc_sample_valid        <= 1'b0;
            pc_grad_abs_max        <= 16'd0;
            pc_saturation_count    <= 16'd0;
            pc_zero_update_count   <= 16'd0;
            pc_weight_change_count <= 16'd0;
        end else begin
            done       <= 1'b0;
            fwd_start  <= 1'b0;
            loss_start <= 1'b0;
            bwd_start  <= 1'b0;
            wg_start   <= 1'b0;
            mom_start  <= 1'b0;
            opt_start  <= 1'b0;

            if (tg_cfg_valid && tg_cfg_ready) begin
                tg_cfg_valid <= 1'b0;
            end
            if (loss_valid && loss_ready) begin
                loss_valid <= 1'b0;
            end
            if (host_mem_err) begin
                error <= 1'b1;
            end else if (state == ST_IDLE) begin
                error <= 1'b0;
            end

            case (state)
                ST_IDLE: begin
                    if (cfg_valid && cfg_ready) begin
                        cfg_freeze_q    <= freeze;
                        cfg_task_id_q   <= task_id;
                        cfg_adapt_en_q  <= adapt_en;
                        cfg_replay_en_q <= replay_en;
                        cfg_use_mom_q   <= use_momentum;
                        tg_cfg_valid    <= 1'b1;
                        state           <= ST_CFG_WAIT;
                    end else if (start) begin
                        batch_cnt           <= {BATCH_W{1'b0}};
                        x_cnt               <= {IN_CNT_W{1'b0}};
                        fwd_sat_flag        <= 1'b0;
                        bwd_sat_flag        <= 1'b0;
                        opt_sat_flag        <= 1'b0;
                        replay_full_flag    <= 1'b0;
                        policy_changed      <= 1'b0;
                        error               <= host_mem_err;
                        pc_saturation_count <= 16'd0;
                        state               <= ST_LOAD_X;
                    end
                end

                ST_CFG_WAIT: begin
                    if (tg_policy_valid && tg_policy_ready) begin
                        if (tg_policy_changed) begin
                            policy_changed <= 1'b1;
                        end
                        state <= ST_IDLE;
                    end
                end

                ST_LOAD_X: begin
                    if (x_valid && x_ready) begin
                        if ({{(32-IN_CNT_W){1'b0}}, x_cnt} == (IN_DIM - 1)) begin
                            y_cnt <= {OUT_CNT_W{1'b0}};
                            state <= ST_LOAD_Y;
                        end else begin
                            x_cnt <= x_cnt + {{(IN_CNT_W-1){1'b0}}, 1'b1};
                        end
                    end
                end

                ST_LOAD_Y: begin
                    if (y_valid && y_ready) begin
                        if ({{(32-OUT_CNT_W){1'b0}}, y_cnt} == (OUT_DIM - 1)) begin
                            fwd_start <= 1'b1;
                            state     <= ST_FWD;
                        end else begin
                            y_cnt <= y_cnt + {{(OUT_CNT_W-1){1'b0}}, 1'b1};
                        end
                    end
                end

                ST_FWD: begin
                    if (fwd_done) begin
                        if (fwd_in_sat) begin
                            fwd_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                        pred_cnt <= {OUT_CNT_W{1'b0}};
                        state    <= ST_EMIT_PRED;
                    end
                end

                ST_EMIT_PRED: begin
                    if (pred_valid && pred_ready) begin
                        if ({{(32-OUT_CNT_W){1'b0}}, pred_cnt} == (OUT_DIM - 1)) begin
                            loss_start <= 1'b1;
                            loss_got_q <= 1'b0;
                            state      <= ST_LOSS;
                        end else begin
                            pred_cnt <= pred_cnt + {{(OUT_CNT_W-1){1'b0}}, 1'b1};
                        end
                    end
                end

                ST_LOSS: begin
                    if (loss_in_valid && loss_in_ready) begin
                        loss_q     <= loss_in_data;
                        loss_got_q <= 1'b1;
                        loss_valid <= 1'b1;
                        loss_data  <= loss_in_data;
                        if (loss_in_sat) begin
                            bwd_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                    end
                    if (loss_got_q && ((~loss_valid) || loss_ready)) begin
                        bwd_start <= 1'b1;
                        state     <= ST_BWD;
                    end
                end

                ST_BWD: begin
                    if (bwd_done) begin
                        pc_grad_abs_max <= bwd_grad_abs_max;
                        if (bwd_in_sat) begin
                            bwd_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                        wg_start <= 1'b1;
                        state    <= ST_WG;
                    end
                end

                ST_WG: begin
                    if (wg_done) begin
                        if (wg_in_sat) begin
                            bwd_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                        if (cfg_use_mom_q) begin
                            mom_start  <= 1'b1;
                            opt_freeze <= cfg_freeze_q;
                            state      <= ST_MOM;
                        end else begin
                            opt_start  <= 1'b1;
                            opt_freeze <= cfg_freeze_q;
                            state      <= ST_OPT;
                        end
                    end
                end

                ST_MOM: begin
                    if (mom_done) begin
                        if (mom_in_sat) begin
                            opt_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                        opt_start  <= 1'b1;
                        opt_freeze <= cfg_freeze_q;
                        state      <= ST_OPT;
                    end
                end

                ST_OPT: begin
                    if (opt_done) begin
                        pc_zero_update_count   <= opt_zero_upd_cnt;
                        pc_weight_change_count <= opt_w_chg_cnt;
                        if (opt_in_sat) begin
                            opt_sat_flag        <= 1'b1;
                            pc_saturation_count <= pc_saturation_count + 16'd1;
                        end
                        state <= ST_REPLAY;
                    end
                end

                ST_REPLAY: begin
                    if (!cfg_replay_en_q) begin
                        pc_sample_valid <= 1'b1;
                        state           <= ST_POLICY;
                    end else if (rep_full || (~rep_wr_ready)) begin
                        replay_full_flag <= 1'b1;
                        pc_sample_valid  <= 1'b1;
                        state            <= ST_POLICY;
                    end else begin
                        pc_sample_valid <= 1'b1;
                        state           <= ST_POLICY;
                    end
                end

                ST_POLICY: begin
                    if (pc_sample_valid && pc_sample_ready) begin
                        pc_sample_valid <= 1'b0;
                        if (pc_policy_changed) begin
                            policy_changed <= 1'b1;
                        end
                        if (pc_error) begin
                            error <= 1'b1;
                        end
                        if ({{(32-BATCH_W){1'b0}}, batch_cnt} == (BATCH_SIZE - 1)) begin
                            state <= ST_DONE;
                        end else begin
                            batch_cnt <= batch_cnt + {{(BATCH_W-1){1'b0}}, 1'b1};
                            x_cnt     <= {IN_CNT_W{1'b0}};
                            state     <= ST_LOAD_X;
                        end
                    end
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
