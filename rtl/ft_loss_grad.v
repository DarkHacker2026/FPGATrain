// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized MSE loss accumulator and per-class gradient generator.
//
// Loss convention:
//   LOSS_ACC_POLICY = "requantize_each_term"
//   loss = sum_c (pred[c] - target[c])^2 in (LOSS_WIDTH, LOSS_FRAC)
//   SCALE_2X = 1 : true MSE gradient 2 * (pred[c] - target[c])
//   SCALE_2X = 0 : half-MSE gradient (pred[c] - target[c])
//
// Lockstep input handshake:
//   A pred/target pair is accepted iff pred_valid && target_valid && pred_ready && target_ready.

`include "ft_pkg.vh"

module ft_loss_grad #(
    /* verilator lint_off UNUSEDPARAM */
    parameter NUM_CLASSES  = 10,
    /* verilator lint_on UNUSEDPARAM */
    parameter PRED_WIDTH   = 16,
    parameter PRED_FRAC    = 10,
    parameter TARGET_WIDTH = 16,
    parameter TARGET_FRAC  = 10,
    parameter GRAD_WIDTH   = 16,
    parameter GRAD_FRAC    = 12,
    parameter LOSS_WIDTH   = 38,
    parameter LOSS_FRAC    = 20,
    parameter SCALE_2X     = 1,
    parameter ROUND_MODE   = 1,
    parameter SATURATE     = 1,
    parameter LFSR_WIDTH   = 16
) (
    input  wire                    clk,
    input  wire                    rst,

    input  wire                    pred_valid,
    output wire                    pred_ready,
    input  wire [PRED_WIDTH-1:0]   pred_data,

    input  wire                    target_valid,
    output wire                    target_ready,
    input  wire [TARGET_WIDTH-1:0] target_data,

    input  wire                    last_pred,

    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                    rng_valid,
    output wire                    rng_ready,
    input  wire [LFSR_WIDTH-1:0]   lfsr_val,
    /* verilator lint_on UNUSEDSIGNAL */

    output reg                     grad_valid,
    input  wire                    grad_ready,
    output reg  [GRAD_WIDTH-1:0]   grad_data,

    output reg  [LOSS_WIDTH-1:0]   loss_data,
    output reg                     loss_valid,
    input  wire                    loss_ready,

    output reg                     sat_flag
);

    localparam integer ERR_FRAC   = (PRED_FRAC > TARGET_FRAC) ? PRED_FRAC : TARGET_FRAC;
    localparam integer SH_P       = ERR_FRAC - PRED_FRAC;
    localparam integer SH_T       = ERR_FRAC - TARGET_FRAC;
    localparam integer PRED_AL_W  = PRED_WIDTH + SH_P;
    localparam integer TARG_AL_W  = TARGET_WIDTH + SH_T;
    localparam integer ERR_W      = ((PRED_AL_W > TARG_AL_W) ? PRED_AL_W : TARG_AL_W) + 1;
    localparam integer SQ_W       = 2 * ERR_W;
    localparam integer SQ_FRAC    = 2 * ERR_FRAC;

    localparam integer SHIFT_R_LOSS = (SQ_FRAC > LOSS_FRAC) ? (SQ_FRAC - LOSS_FRAC) : 0;
    localparam integer SHIFT_L_LOSS = (LOSS_FRAC > SQ_FRAC) ? (LOSS_FRAC - SQ_FRAC) : 0;
    localparam integer LOSS_EXT_W   = ((SQ_W + SHIFT_L_LOSS) > LOSS_WIDTH ? (SQ_W + SHIFT_L_LOSS) : LOSS_WIDTH) + 2;

    localparam integer G_RAW_W      = ERR_W + ((SCALE_2X != 0) ? 1 : 0);
    localparam integer SHIFT_R_GRAD = (ERR_FRAC > GRAD_FRAC) ? (ERR_FRAC - GRAD_FRAC) : 0;
    localparam integer SHIFT_L_GRAD = (GRAD_FRAC > ERR_FRAC) ? (GRAD_FRAC - ERR_FRAC) : 0;
    localparam integer GRAD_EXT_W   = ((G_RAW_W + SHIFT_L_GRAD) > GRAD_WIDTH ? (G_RAW_W + SHIFT_L_GRAD) : GRAD_WIDTH) + 2;

    localparam [LOSS_WIDTH-1:0] MAX_LOSS = {1'b0, {(LOSS_WIDTH-1){1'b1}}};
    localparam [LOSS_WIDTH-1:0] MIN_LOSS = {1'b1, {(LOSS_WIDTH-1){1'b0}}};
    localparam [GRAD_WIDTH-1:0] MAX_GRAD = {1'b0, {(GRAD_WIDTH-1){1'b1}}};
    localparam [GRAD_WIDTH-1:0] MIN_GRAD = {1'b1, {(GRAD_WIDTH-1){1'b0}}};

    localparam [1:0] ST_IDLE     = 2'd0;
    localparam [1:0] ST_LOSS_REQ = 2'd1;
    localparam [1:0] ST_GRAD_REQ = 2'd2;
    localparam [1:0] ST_DRAIN    = 2'd3;

    reg [1:0] state;
    reg signed [ERR_W-1:0]      err_q;
    reg                         last_q;
    reg signed [LOSS_WIDTH-1:0] loss_acc;
    reg                         sat_sticky;

    wire pair_can_accept = (state == ST_IDLE) && (~grad_valid) && (~loss_valid);
    assign pred_ready    = pair_can_accept && target_valid;
    assign target_ready  = pair_can_accept && pred_valid;

    wire signed [ERR_W-1:0] pred_ext = $signed({{(ERR_W - PRED_WIDTH - SH_P){pred_data[PRED_WIDTH-1]}},
                                                pred_data, {SH_P{1'b0}}});
    wire signed [ERR_W-1:0] targ_ext = $signed({{(ERR_W - TARGET_WIDTH - SH_T){target_data[TARGET_WIDTH-1]}},
                                                target_data, {SH_T{1'b0}}});

    // -------------------------------------------------------------------------
    // Loss term requantization: (SQ_W, SQ_FRAC) -> (LOSS_WIDTH, LOSS_FRAC)
    // -------------------------------------------------------------------------
    reg                   loss_req_in_valid;
    wire                  loss_req_in_ready;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [SQ_W-1:0]       sq_u;
    /* verilator lint_on UNUSEDSIGNAL */
    wire                  loss_rng_ready;
    wire                  loss_req_out_valid;
    wire [LOSS_WIDTH-1:0] loss_req_out_data;
    wire                  loss_req_sat_flag;

    wire signed [SQ_W-1:0] sq_s = err_q * err_q;
    assign sq_u = sq_s;

    generate
        if (SHIFT_R_LOSS > 0) begin : gen_loss_round
            ft_stoch_round #(
                .IN_WIDTH(SQ_W),
                .OUT_WIDTH(LOSS_WIDTH),
                .SHIFT(SHIFT_R_LOSS),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_loss_round (
                .clk(clk),
                .rst(rst),
                .in_valid(loss_req_in_valid),
                .in_ready(loss_req_in_ready),
                .in_data(sq_u),
                .rng_valid(rng_valid && (state == ST_LOSS_REQ)),
                .rng_ready(loss_rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(loss_req_out_valid),
                .out_ready(1'b1),
                .out_data(loss_req_out_data),
                .sat_flag(loss_req_sat_flag)
            );
        end else begin : gen_loss_shift_l
            reg                  lv_q;
            reg [LOSS_WIDTH-1:0] ld_q;
            reg                  ls_q;
            wire signed [LOSS_EXT_W-1:0] l_ext = $signed({{(LOSS_EXT_W - SQ_W - SHIFT_L_LOSS){sq_s[SQ_W-1]}},
                                                          sq_s, {SHIFT_L_LOSS{1'b0}}});
            wire l_in_range = (&l_ext[LOSS_EXT_W-1:LOSS_WIDTH-1]) || (~|l_ext[LOSS_EXT_W-1:LOSS_WIDTH-1]);
            assign loss_rng_ready     = 1'b0;
            assign loss_req_in_ready  = ~lv_q;
            assign loss_req_out_valid = lv_q;
            assign loss_req_out_data  = ld_q;
            assign loss_req_sat_flag  = ls_q;

            always @(posedge clk) begin
                if (rst) begin
                    lv_q <= 1'b0;
                    ld_q <= {LOSS_WIDTH{1'b0}};
                    ls_q <= 1'b0;
                end else begin
                    lv_q <= 1'b0;
                    if (loss_req_in_valid && loss_req_in_ready) begin
                        lv_q <= 1'b1;
                        ls_q <= ~l_in_range;
                        if ((~l_in_range) && (SATURATE != 0)) begin
                            ld_q <= l_ext[LOSS_EXT_W-1] ? MIN_LOSS : MAX_LOSS;
                        end else begin
                            ld_q <= l_ext[LOSS_WIDTH-1:0];
                        end
                    end
                end
            end
        end
    endgenerate

    // Loss accumulator addition
    wire signed [LOSS_WIDTH+1:0] loss_sum_ext =
        {{2{loss_acc[LOSS_WIDTH-1]}}, loss_acc} +
        {{2{loss_req_out_data[LOSS_WIDTH-1]}}, $signed(loss_req_out_data)};
    wire loss_sum_in_range = (&loss_sum_ext[LOSS_WIDTH+1:LOSS_WIDTH-1]) ||
                             (~|loss_sum_ext[LOSS_WIDTH+1:LOSS_WIDTH-1]);
    wire signed [LOSS_WIDTH-1:0] loss_sum_next =
        ((~loss_sum_in_range) && (SATURATE != 0))
        ? (loss_sum_ext[LOSS_WIDTH+1] ? $signed(MIN_LOSS) : $signed(MAX_LOSS))
        : $signed(loss_sum_ext[LOSS_WIDTH-1:0]);
    wire loss_step_sat = loss_req_sat_flag || (~loss_sum_in_range);

    // -------------------------------------------------------------------------
    // Gradient requantization: (G_RAW_W, ERR_FRAC) -> (GRAD_WIDTH, GRAD_FRAC)
    // -------------------------------------------------------------------------
    reg                   grad_req_in_valid;
    wire                  grad_req_in_ready;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [G_RAW_W-1:0]    g_raw_u;
    /* verilator lint_on UNUSEDSIGNAL */
    wire                  grad_rng_ready;
    wire                  grad_req_out_valid;
    wire [GRAD_WIDTH-1:0] grad_req_out_data;
    wire                  grad_req_sat_flag;

    wire signed [G_RAW_W-1:0] g_raw_s;
    generate
        if (SCALE_2X != 0) begin : gen_scale_2x
            assign g_raw_s = $signed({err_q, 1'b0});
        end else begin : gen_scale_1x
            assign g_raw_s = err_q;
        end
    endgenerate
    assign g_raw_u = g_raw_s;

    generate
        if (SHIFT_R_GRAD > 0) begin : gen_grad_round
            ft_stoch_round #(
                .IN_WIDTH(G_RAW_W),
                .OUT_WIDTH(GRAD_WIDTH),
                .SHIFT(SHIFT_R_GRAD),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_grad_round (
                .clk(clk),
                .rst(rst),
                .in_valid(grad_req_in_valid),
                .in_ready(grad_req_in_ready),
                .in_data(g_raw_u),
                .rng_valid(rng_valid && (state == ST_GRAD_REQ)),
                .rng_ready(grad_rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(grad_req_out_valid),
                .out_ready(1'b1),
                .out_data(grad_req_out_data),
                .sat_flag(grad_req_sat_flag)
            );
        end else begin : gen_grad_shift_l
            reg                  gv_q;
            reg [GRAD_WIDTH-1:0] gd_q;
            reg                  gs_q;
            wire signed [GRAD_EXT_W-1:0] g_ext = $signed({{(GRAD_EXT_W - G_RAW_W - SHIFT_L_GRAD){g_raw_s[G_RAW_W-1]}},
                                                          g_raw_s, {SHIFT_L_GRAD{1'b0}}});
            wire g_in_range = (&g_ext[GRAD_EXT_W-1:GRAD_WIDTH-1]) || (~|g_ext[GRAD_EXT_W-1:GRAD_WIDTH-1]);
            assign grad_rng_ready     = 1'b0;
            assign grad_req_in_ready  = ~gv_q;
            assign grad_req_out_valid = gv_q;
            assign grad_req_out_data  = gd_q;
            assign grad_req_sat_flag  = gs_q;

            always @(posedge clk) begin
                if (rst) begin
                    gv_q <= 1'b0;
                    gd_q <= {GRAD_WIDTH{1'b0}};
                    gs_q <= 1'b0;
                end else begin
                    gv_q <= 1'b0;
                    if (grad_req_in_valid && grad_req_in_ready) begin
                        gv_q <= 1'b1;
                        gs_q <= ~g_in_range;
                        if ((~g_in_range) && (SATURATE != 0)) begin
                            gd_q <= g_ext[GRAD_EXT_W-1] ? MIN_GRAD : MAX_GRAD;
                        end else begin
                            gd_q <= g_ext[GRAD_WIDTH-1:0];
                        end
                    end
                end
            end
        end
    endgenerate

    assign rng_ready = (state == ST_LOSS_REQ) ? loss_rng_ready
                     : ((state == ST_GRAD_REQ) ? grad_rng_ready : 1'b0);

    // Unused ready wires from sub-requantizers (always ready in their respective states)
    /* verilator lint_off UNUSEDSIGNAL */
    wire _unused_ok = loss_req_in_ready && grad_req_in_ready;
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk) begin
        if (rst) begin
            state             <= ST_IDLE;
            err_q             <= {ERR_W{1'b0}};
            last_q            <= 1'b0;
            loss_acc          <= {LOSS_WIDTH{1'b0}};
            sat_sticky        <= 1'b0;
            loss_req_in_valid <= 1'b0;
            grad_req_in_valid <= 1'b0;
            grad_valid        <= 1'b0;
            grad_data         <= {GRAD_WIDTH{1'b0}};
            loss_valid        <= 1'b0;
            loss_data         <= {LOSS_WIDTH{1'b0}};
            sat_flag          <= 1'b0;
        end else begin
            loss_req_in_valid <= 1'b0;
            grad_req_in_valid <= 1'b0;

            if (grad_valid && grad_ready) begin
                grad_valid <= 1'b0;
            end
            if (loss_valid && loss_ready) begin
                loss_valid <= 1'b0;
            end

            case (state)
                ST_IDLE: begin
                    if (pred_valid && target_valid && pair_can_accept) begin
                        err_q             <= pred_ext - targ_ext;
                        last_q            <= last_pred;
                        loss_req_in_valid <= 1'b1;
                        state             <= ST_LOSS_REQ;
                    end
                end

                ST_LOSS_REQ: begin
                    if (loss_req_out_valid) begin
                        loss_acc          <= loss_sum_next;
                        sat_sticky        <= sat_sticky || loss_step_sat;
                        grad_req_in_valid <= 1'b1;
                        state             <= ST_GRAD_REQ;
                    end
                end

                ST_GRAD_REQ: begin
                    if (grad_req_out_valid) begin
                        grad_valid <= 1'b1;
                        grad_data  <= grad_req_out_data;
                        sat_sticky <= sat_sticky || grad_req_sat_flag;
                        sat_flag   <= sat_sticky || grad_req_sat_flag;
                        if (last_q) begin
                            loss_valid <= 1'b1;
                            loss_data  <= loss_acc;
                            state      <= ST_DRAIN;
                        end else begin
                            state      <= ST_IDLE;
                        end
                    end
                end

                ST_DRAIN: begin
                    if (((~grad_valid) || grad_ready) && ((~loss_valid) || loss_ready)) begin
                        loss_acc   <= {LOSS_WIDTH{1'b0}};
                        sat_sticky <= 1'b0;
                        sat_flag   <= 1'b0;
                        state      <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
