// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized SGD weight update unit supporting plain SGD (USE_MOMENTUM=0)
// and momentum-aware weight updates (USE_MOMENTUM=1).
//
// Freeze semantics: when freeze==1, weight_out = weight_in, sat_flag = 0, and
// 0 LFSR words are consumed.

`include "ft_pkg.vh"

module ft_sgd_update #(
    parameter WEIGHT_WIDTH    = 16,
    parameter WEIGHT_FRAC     = 10,
    parameter GRAD_WIDTH      = 16,
    parameter GRAD_FRAC       = 12,
    parameter OPT_STATE_WIDTH = 22,
    parameter OPT_STATE_FRAC  = 14,
    parameter LR_SHIFT        = -7,
    parameter USE_MOMENTUM    = 0,
    parameter ROUND_MODE      = 1,
    parameter SATURATE        = 1,
    parameter LFSR_WIDTH      = 16
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       in_valid,
    output wire                       in_ready,
    input  wire [WEIGHT_WIDTH-1:0]    weight_in,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [GRAD_WIDTH-1:0]      grad_in,
    input  wire [OPT_STATE_WIDTH-1:0] momentum_in,
    /* verilator lint_on UNUSEDSIGNAL */
    input  wire                       freeze,
    input  wire                       rng_valid,
    output wire                       rng_ready,
    input  wire [LFSR_WIDTH-1:0]      lfsr_val,
    output wire                       out_valid,
    input  wire                       out_ready,
    output reg  [WEIGHT_WIDTH-1:0]    weight_out,
    output reg                        sat_flag
);

    localparam integer SRC_W       = (USE_MOMENTUM != 0) ? OPT_STATE_WIDTH : GRAD_WIDTH;
    localparam integer SRC_F       = (USE_MOMENTUM != 0) ? OPT_STATE_FRAC  : GRAD_FRAC;
    localparam integer SCALE_S     = (USE_MOMENTUM != 0) ? 0               : LR_SHIFT;

    localparam [WEIGHT_WIDTH-1:0] MAX_W = {1'b0, {(WEIGHT_WIDTH-1){1'b1}}};
    localparam [WEIGHT_WIDTH-1:0] MIN_W = {1'b1, {(WEIGHT_WIDTH-1){1'b0}}};

    localparam [1:0] ST_IDLE   = 2'd0;
    localparam [1:0] ST_SCALE  = 2'd1;
    localparam [1:0] ST_OUT    = 2'd2;

    reg [1:0]               state;
    reg                     out_valid_q;
    reg [WEIGHT_WIDTH-1:0]  weight_q;

    wire [SRC_W-1:0]        src_data;
    generate
        if (USE_MOMENTUM != 0) begin : gen_mom_src
            assign src_data = momentum_in;
        end else begin : gen_grad_src
            assign src_data = grad_in;
        end
    endgenerate
    reg [SRC_W-1:0]         src_q;
    reg                     sc_in_valid;
    /* verilator lint_off UNUSEDSIGNAL */
    wire                    sc_in_ready;
    /* verilator lint_on UNUSEDSIGNAL */
    wire                    sc_out_valid;
    wire [WEIGHT_WIDTH-1:0] sc_out_data;
    wire                    sc_sat_flag;

    assign out_valid = out_valid_q;
    assign in_ready  = (state == ST_IDLE) && ((~out_valid_q) || out_ready);

    ft_pow2_scale #(
        .IN_WIDTH(SRC_W),
        .IN_FRAC(SRC_F),
        .OUT_WIDTH(WEIGHT_WIDTH),
        .OUT_FRAC(WEIGHT_FRAC),
        .SCALE_SHIFT(SCALE_S),
        .ROUND_MODE(ROUND_MODE),
        .SATURATE(SATURATE),
        .LFSR_WIDTH(LFSR_WIDTH)
    ) u_step_scale (
        .clk(clk),
        .rst(rst),
        .in_valid(sc_in_valid),
        .in_ready(sc_in_ready),
        .in_data(src_q),
        .rng_valid(rng_valid && (state == ST_SCALE)),
        .rng_ready(rng_ready),
        .lfsr_val(lfsr_val),
        .out_valid(sc_out_valid),
        .out_ready(1'b1),
        .out_data(sc_out_data),
        .sat_flag(sc_sat_flag)
    );

    wire signed [WEIGHT_WIDTH+1:0] w_diff_ext =
        {{2{weight_q[WEIGHT_WIDTH-1]}}, $signed(weight_q)} -
        {{2{sc_out_data[WEIGHT_WIDTH-1]}}, $signed(sc_out_data)};
    wire w_in_range = (&w_diff_ext[WEIGHT_WIDTH+1:WEIGHT_WIDTH-1]) ||
                      (~|w_diff_ext[WEIGHT_WIDTH+1:WEIGHT_WIDTH-1]);
    wire [WEIGHT_WIDTH-1:0] w_next = ((~w_in_range) && (SATURATE != 0))
        ? (w_diff_ext[WEIGHT_WIDTH+1] ? MIN_W : MAX_W)
        : w_diff_ext[WEIGHT_WIDTH-1:0];

    always @(posedge clk) begin
        if (rst) begin
            state       <= ST_IDLE;
            out_valid_q <= 1'b0;
            weight_out  <= {WEIGHT_WIDTH{1'b0}};
            sat_flag    <= 1'b0;
            weight_q    <= {WEIGHT_WIDTH{1'b0}};
            src_q       <= {SRC_W{1'b0}};
            sc_in_valid <= 1'b0;
        end else begin
            sc_in_valid <= 1'b0;

            if (out_valid_q && out_ready) begin
                out_valid_q <= 1'b0;
            end

            case (state)
                ST_IDLE: begin
                    if (in_valid && in_ready) begin
                        if (freeze) begin
                            out_valid_q <= 1'b1;
                            weight_out  <= weight_in;
                            sat_flag    <= 1'b0;
                        end else begin
                            weight_q    <= weight_in;
                            src_q       <= src_data;
                            sc_in_valid <= 1'b1;
                            state       <= ST_SCALE;
                        end
                    end
                end

                ST_SCALE: begin
                    if (sc_out_valid) begin
                        out_valid_q <= 1'b1;
                        weight_out  <= w_next;
                        sat_flag    <= sc_sat_flag || (~w_in_range);
                        state       <= ST_OUT;
                    end
                end

                ST_OUT: begin
                    if ((~out_valid_q) || out_ready) begin
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
