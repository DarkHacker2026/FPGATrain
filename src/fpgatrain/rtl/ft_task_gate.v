// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized continual-learning task policy gate with elastic 1-entry output.
//
// Binary task_id[1:0]:
//   0: freeze=0, replay=0
//   1: freeze=0, replay=1
//   2: freeze layer 0, replay=1
//   3: freeze layer 0, replay=1
// Signed lr_offset: lr_shift = clamp(BASE_LR_SHIFT + $signed(lr_offset), LR_SHIFT_MIN, LR_SHIFT_MAX).

module ft_task_gate #(
    parameter NUM_LAYERS                       = 2,
    /* verilator lint_off UNUSEDPARAM */
    parameter NUM_TASKS                        = 4,
    /* verilator lint_on UNUSEDPARAM */
    parameter LR_SHIFT_WIDTH                   = 4,
    parameter integer BASE_LR_SHIFT            = 7,
    parameter integer LR_SHIFT_MIN             = 4,
    parameter integer LR_SHIFT_MAX             = 10
) (
    input  wire                      clk,
    input  wire                      rst,

    input  wire                      cfg_valid,
    output wire                      cfg_ready,
    input  wire [1:0]                task_id,
    input  wire                      adapt_en,
    input  wire [LR_SHIFT_WIDTH-1:0] lr_offset,
    input  wire [NUM_LAYERS-1:0]     freeze_mask_in,
    input  wire                      replay_en_in,

    output wire                      policy_valid,
    input  wire                      policy_ready,
    output reg  [NUM_LAYERS-1:0]     freeze_mask,
    output reg  [LR_SHIFT_WIDTH-1:0] lr_shift,
    output reg                       replay_enable,
    output reg                       policy_changed
);

    localparam integer EXT_W = LR_SHIFT_WIDTH + 2;

    reg policy_valid_q;

    assign policy_valid = policy_valid_q;
    assign cfg_ready    = (~policy_valid_q) || policy_ready;

    wire [NUM_LAYERS-1:0] prof_freeze = (task_id >= 2'd2)
        ? {{(NUM_LAYERS-1){1'b0}}, 1'b1}
        : {NUM_LAYERS{1'b0}};
    wire prof_replay = (task_id != 2'd0);

    localparam [LR_SHIFT_WIDTH-1:0] BASE_LR_W = BASE_LR_SHIFT[LR_SHIFT_WIDTH-1:0];
    localparam [LR_SHIFT_WIDTH-1:0] MIN_LR_W  = LR_SHIFT_MIN[LR_SHIFT_WIDTH-1:0];
    localparam [LR_SHIFT_WIDTH-1:0] MAX_LR_W  = LR_SHIFT_MAX[LR_SHIFT_WIDTH-1:0];

    wire signed [EXT_W-1:0] base_ext = $signed({2'b00, BASE_LR_W});
    wire signed [EXT_W-1:0] off_ext  = {{2{lr_offset[LR_SHIFT_WIDTH-1]}}, $signed(lr_offset)};
    wire signed [EXT_W-1:0] lr_cand  = base_ext + off_ext;
    wire signed [EXT_W-1:0] min_ext  = $signed({2'b00, MIN_LR_W});
    wire signed [EXT_W-1:0] max_ext  = $signed({2'b00, MAX_LR_W});

    wire [LR_SHIFT_WIDTH-1:0] lr_clamped = (lr_cand < min_ext) ? MIN_LR_W
        : ((lr_cand > max_ext) ? MAX_LR_W : lr_cand[LR_SHIFT_WIDTH-1:0]);

    wire [NUM_LAYERS-1:0]     cand_freeze = adapt_en ? (freeze_mask_in | prof_freeze) : {NUM_LAYERS{1'b0}};
    wire [LR_SHIFT_WIDTH-1:0] cand_lr     = adapt_en ? lr_clamped : BASE_LR_W;
    wire                      cand_replay = adapt_en ? (replay_en_in || prof_replay) : 1'b0;

    wire changed_w = (cand_freeze != freeze_mask) ||
                     (cand_lr != lr_shift) ||
                     (cand_replay != replay_enable);

    always @(posedge clk) begin
        if (rst) begin
            policy_valid_q <= 1'b0;
            freeze_mask    <= {NUM_LAYERS{1'b0}};
            lr_shift       <= BASE_LR_W;
            replay_enable  <= 1'b0;
            policy_changed <= 1'b0;
        end else begin
            if (cfg_valid && cfg_ready) begin
                policy_valid_q <= 1'b1;
                freeze_mask    <= cand_freeze;
                lr_shift       <= cand_lr;
                replay_enable  <= cand_replay;
                policy_changed <= changed_w;
            end else if (policy_valid_q && policy_ready) begin
                policy_valid_q <= 1'b0;
                policy_changed <= 1'b0;
            end
        end
    end

endmodule
