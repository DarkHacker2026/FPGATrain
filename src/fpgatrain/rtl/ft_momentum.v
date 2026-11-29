// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized shift-based momentum state update unit (velocity only).
//
// Order:
//   1. v_decayed = ft_pow2_scale(momentum_in, -MOMENTUM_SHIFT)
//   2. g_scaled  = ft_pow2_scale(grad_in, LR_SHIFT)
//   3. momentum_out = saturate_or_wrap(v_decayed + g_scaled)
// Freeze semantics: when freeze==1, momentum_out = momentum_in, sat_flag = 0,
// and 0 LFSR words are consumed.

`include "ft_pkg.vh"

module ft_momentum #(
    parameter OPT_STATE_WIDTH = 22,
    parameter OPT_STATE_FRAC  = 14,
    parameter GRAD_WIDTH      = 16,
    parameter GRAD_FRAC       = 12,
    parameter LR_SHIFT        = -7,
    parameter MOMENTUM_SHIFT  = 1,
    parameter ROUND_MODE      = 1,
    parameter SATURATE        = 1,
    parameter LFSR_WIDTH      = 16
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       in_valid,
    output wire                       in_ready,
    input  wire [OPT_STATE_WIDTH-1:0] momentum_in,
    input  wire [GRAD_WIDTH-1:0]      grad_in,
    input  wire                       freeze,
    input  wire                       rng_valid,
    output wire                       rng_ready,
    input  wire [LFSR_WIDTH-1:0]      lfsr_val,
    output wire                       out_valid,
    input  wire                       out_ready,
    output reg  [OPT_STATE_WIDTH-1:0] momentum_out,
    output reg                        sat_flag
);

    localparam integer INT_W = OPT_STATE_WIDTH + 1;

    localparam [OPT_STATE_WIDTH-1:0] MAX_V = {1'b0, {(OPT_STATE_WIDTH-1){1'b1}}};
    localparam [OPT_STATE_WIDTH-1:0] MIN_V = {1'b1, {(OPT_STATE_WIDTH-1){1'b0}}};

    localparam [1:0] ST_IDLE   = 2'd0;
    localparam [1:0] ST_DECAY  = 2'd1;
    localparam [1:0] ST_GSCALE = 2'd2;
    localparam [1:0] ST_OUT    = 2'd3;

    reg [1:0]                   state;
    reg                         out_valid_q;
    reg [OPT_STATE_WIDTH-1:0]   mom_q;
    reg [GRAD_WIDTH-1:0]        grad_q;
    reg signed [INT_W-1:0]      v_decayed_q;
    reg                         sat_d_q;

    reg                         dec_in_valid;
    wire                        dec_in_ready;
    wire                        dec_rng_ready;
    wire                        dec_out_valid;
    wire [INT_W-1:0]            dec_out_data;
    wire                        dec_sat_flag;

    reg                         gs_in_valid;
    wire                        gs_in_ready;
    wire                        gs_rng_ready;
    wire                        gs_out_valid;
    wire [INT_W-1:0]            gs_out_data;
    wire                        gs_sat_flag;

    assign out_valid = out_valid_q;
    assign in_ready  = (state == ST_IDLE) && ((~out_valid_q) || out_ready);
    assign rng_ready = (state == ST_DECAY) ? dec_rng_ready
                     : ((state == ST_GSCALE) ? gs_rng_ready : 1'b0);

    /* verilator lint_off UNUSEDSIGNAL */
    wire _unused_gs_rdy = dec_in_ready && gs_in_ready;
    /* verilator lint_on UNUSEDSIGNAL */

    ft_pow2_scale #(
        .IN_WIDTH(OPT_STATE_WIDTH),
        .IN_FRAC(OPT_STATE_FRAC),
        .OUT_WIDTH(INT_W),
        .OUT_FRAC(OPT_STATE_FRAC),
        .SCALE_SHIFT(-MOMENTUM_SHIFT),
        .ROUND_MODE(ROUND_MODE),
        .SATURATE(SATURATE),
        .LFSR_WIDTH(LFSR_WIDTH)
    ) u_decay_scale (
        .clk(clk),
        .rst(rst),
        .in_valid(dec_in_valid),
        .in_ready(dec_in_ready),
        .in_data(mom_q),
        .rng_valid(rng_valid && (state == ST_DECAY)),
        .rng_ready(dec_rng_ready),
        .lfsr_val(lfsr_val),
        .out_valid(dec_out_valid),
        .out_ready(1'b1),
        .out_data(dec_out_data),
        .sat_flag(dec_sat_flag)
    );

    ft_pow2_scale #(
        .IN_WIDTH(GRAD_WIDTH),
        .IN_FRAC(GRAD_FRAC),
        .OUT_WIDTH(INT_W),
        .OUT_FRAC(OPT_STATE_FRAC),
        .SCALE_SHIFT(LR_SHIFT),
        .ROUND_MODE(ROUND_MODE),
        .SATURATE(SATURATE),
        .LFSR_WIDTH(LFSR_WIDTH)
    ) u_grad_scale (
        .clk(clk),
        .rst(rst),
        .in_valid(gs_in_valid),
        .in_ready(gs_in_ready),
        .in_data(grad_q),
        .rng_valid(rng_valid && (state == ST_GSCALE)),
        .rng_ready(gs_rng_ready),
        .lfsr_val(lfsr_val),
        .out_valid(gs_out_valid),
        .out_ready(1'b1),
        .out_data(gs_out_data),
        .sat_flag(gs_sat_flag)
    );

    wire signed [INT_W+1:0] v_sum_ext =
        {{2{v_decayed_q[INT_W-1]}}, v_decayed_q} +
        {{2{gs_out_data[INT_W-1]}}, $signed(gs_out_data)};
    wire v_in_range = (&v_sum_ext[INT_W+1:OPT_STATE_WIDTH-1]) ||
                      (~|v_sum_ext[INT_W+1:OPT_STATE_WIDTH-1]);
    wire [OPT_STATE_WIDTH-1:0] v_next = ((~v_in_range) && (SATURATE != 0))
        ? (v_sum_ext[INT_W+1] ? MIN_V : MAX_V)
        : v_sum_ext[OPT_STATE_WIDTH-1:0];

    always @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            out_valid_q  <= 1'b0;
            momentum_out <= {OPT_STATE_WIDTH{1'b0}};
            sat_flag     <= 1'b0;
            mom_q        <= {OPT_STATE_WIDTH{1'b0}};
            grad_q       <= {GRAD_WIDTH{1'b0}};
            v_decayed_q  <= {INT_W{1'b0}};
            sat_d_q      <= 1'b0;
            dec_in_valid <= 1'b0;
            gs_in_valid  <= 1'b0;
        end else begin
            dec_in_valid <= 1'b0;
            gs_in_valid  <= 1'b0;

            if (out_valid_q && out_ready) begin
                out_valid_q <= 1'b0;
            end

            case (state)
                ST_IDLE: begin
                    if (in_valid && in_ready) begin
                        if (freeze) begin
                            out_valid_q  <= 1'b1;
                            momentum_out <= momentum_in;
                            sat_flag     <= 1'b0;
                        end else begin
                            mom_q        <= momentum_in;
                            grad_q       <= grad_in;
                            dec_in_valid <= 1'b1;
                            state        <= ST_DECAY;
                        end
                    end
                end

                ST_DECAY: begin
                    if (dec_out_valid) begin
                        v_decayed_q <= $signed(dec_out_data);
                        sat_d_q     <= dec_sat_flag;
                        gs_in_valid <= 1'b1;
                        state       <= ST_GSCALE;
                    end
                end

                ST_GSCALE: begin
                    if (gs_out_valid) begin
                        out_valid_q  <= 1'b1;
                        momentum_out <= v_next;
                        sat_flag     <= sat_d_q || gs_sat_flag || (~v_in_range);
                        state        <= ST_OUT;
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
