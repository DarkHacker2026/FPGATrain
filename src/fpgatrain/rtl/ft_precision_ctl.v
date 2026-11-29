// SPDX-License-Identifier: CERN-OHL-P-2.0
// Deterministic adaptive-precision telemetry controller (0 LFSR words consumed).
//
// lr_shift is unsigned negative-exponent magnitude (7 = 2^-7, 10 = 2^-10, 4 = 2^-4):
//   larger lr_shift magnitude = smaller learning rate.
//   smaller lr_shift magnitude = larger learning rate.
// task_adapt independently controls precision_profile, replay_enable, freeze_mask;
// LR adaptation independently controls lr_shift subject to HYSTERESIS_COOLDOWN.

module ft_precision_ctl #(
    parameter NUM_LAYERS          = 2,
    parameter ADAPT_ENABLE        = 1,
    parameter [3:0] BASE_LR_SHIFT = 4'd7,
    parameter [3:0] LR_SHIFT_MIN  = 4'd4,
    parameter [3:0] LR_SHIFT_MAX  = 4'd10,
    parameter BASE_ROUND_MODE     = 1,
    parameter [15:0] SAT_HIGH_THRESHOLD  = 16'd64,
    parameter [15:0] ZERO_HIGH_THRESHOLD = 16'd512,
    parameter LOSS_PATIENCE       = 3,
    parameter HYSTERESIS_COOLDOWN = 2
) (
    input  wire                  clk,
    input  wire                  rst,

    input  wire                  sample_valid,
    output wire                  sample_ready,

    input  wire [15:0]           loss_value,
    input  wire [15:0]           grad_abs_max,
    input  wire [15:0]           saturation_count,
    input  wire [15:0]           zero_update_count,
    input  wire [15:0]           weight_change_count,

    input  wire                  task_adapt,
    input  wire [1:0]            task_id,

    output reg  [3:0]            lr_shift,
    output reg                   rounding_mode,
    output reg  [NUM_LAYERS-1:0] freeze_mask,
    output reg  [1:0]            precision_profile,
    output reg                   replay_enable,
    output reg                   policy_changed,
    output reg                   error
);

    localparam integer CNT_W = 8;

    reg [15:0]      prev_loss;
    reg [CNT_W-1:0] loss_inc_cnt;
    reg [CNT_W-1:0] cooldown_cnt;

    assign sample_ready = ~rst;

    wire [CNT_W-1:0] next_loss_inc = (loss_value > prev_loss)
        ? ((loss_inc_cnt < LOSS_PATIENCE[CNT_W-1:0]) ? (loss_inc_cnt + {{(CNT_W-1){1'b0}}, 1'b1}) : loss_inc_cnt)
        : {CNT_W{1'b0}};

    reg [1:0]            cand_prof;
    reg                  cand_rep;
    reg [NUM_LAYERS-1:0] cand_freeze;
    reg [3:0]            cand_lr;
    reg [CNT_W-1:0]      next_cooldown;
    reg                  any_change;

    always @(*) begin
        cand_prof     = precision_profile;
        cand_rep      = replay_enable;
        cand_freeze   = freeze_mask;
        cand_lr       = lr_shift;
        next_cooldown = cooldown_cnt;
        any_change    = 1'b0;

        if (ADAPT_ENABLE != 0) begin
            if (task_adapt) begin
                cand_prof   = task_id;
                cand_rep    = (task_id != 2'd0);
                cand_freeze = (task_id >= 2'd2)
                    ? {{(NUM_LAYERS-1){1'b0}}, 1'b1}
                    : {NUM_LAYERS{1'b0}};
            end

            if (cooldown_cnt == {CNT_W{1'b0}}) begin
                if ((saturation_count > SAT_HIGH_THRESHOLD) ||
                    (next_loss_inc >= LOSS_PATIENCE[CNT_W-1:0])) begin
                    cand_lr       = (lr_shift < LR_SHIFT_MAX) ? (lr_shift + 4'd1) : LR_SHIFT_MAX;
                    next_cooldown = HYSTERESIS_COOLDOWN[CNT_W-1:0];
                end else if ((zero_update_count > ZERO_HIGH_THRESHOLD) &&
                             (weight_change_count < zero_update_count)) begin
                    cand_lr       = (lr_shift > LR_SHIFT_MIN) ? (lr_shift - 4'd1) : LR_SHIFT_MIN;
                    next_cooldown = HYSTERESIS_COOLDOWN[CNT_W-1:0];
                end
            end else begin
                next_cooldown = cooldown_cnt - {{(CNT_W-1){1'b0}}, 1'b1};
            end

            any_change = (cand_lr != lr_shift) ||
                         (cand_freeze != freeze_mask) ||
                         (cand_prof != precision_profile) ||
                         (cand_rep != replay_enable);
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            lr_shift          <= BASE_LR_SHIFT;
            rounding_mode     <= (BASE_ROUND_MODE != 0) ? 1'b1 : 1'b0;
            freeze_mask       <= {NUM_LAYERS{1'b0}};
            precision_profile <= 2'd0;
            replay_enable     <= 1'b0;
            policy_changed    <= 1'b0;
            error             <= 1'b0;
            prev_loss         <= 16'hFFFF;
            loss_inc_cnt      <= {CNT_W{1'b0}};
            cooldown_cnt      <= {CNT_W{1'b0}};
        end else begin
            policy_changed <= 1'b0;
            error          <= 1'b0;

            if (sample_valid && sample_ready) begin
                error        <= (grad_abs_max == 16'hFFFF);
                loss_inc_cnt <= next_loss_inc;
                prev_loss    <= loss_value;

                if (ADAPT_ENABLE != 0) begin
                    lr_shift          <= cand_lr;
                    freeze_mask       <= cand_freeze;
                    precision_profile <= cand_prof;
                    replay_enable     <= cand_rep;
                    cooldown_cnt      <= next_cooldown;
                    policy_changed    <= any_change;
                end
            end
        end
    end

endmodule
