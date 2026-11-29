// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized signed fixed-point multiply-accumulate unit.
//
// Parameters:
//   A_WIDTH, A_FRAC   : signed operand A width (>=2) and fractional bits (>=0)
//   B_WIDTH, B_FRAC   : signed operand B width (>=2) and fractional bits (>=0)
//   ACC_WIDTH, ACC_FRAC: signed accumulator width (>=2) and fractional bits (>=0)
//   ROUND_MODE        : 0=NEAREST, 1=STOCHASTIC, 2=TRUNCATE (when PROD_FRAC > ACC_FRAC)
//   SATURATE          : 1=saturating clamp, 0=two's-complement wraparound
//   LFSR_WIDTH        : {8, 12, 16, 24, 32}

`include "ft_pkg.vh"

module ft_fx_mac #(
    parameter A_WIDTH    = 8,
    parameter A_FRAC     = 4,
    parameter B_WIDTH    = 8,
    parameter B_FRAC     = 4,
    parameter ACC_WIDTH  = 20,
    parameter ACC_FRAC   = 8,
    parameter ROUND_MODE = 0,
    parameter SATURATE   = 1,
    parameter LFSR_WIDTH = 16
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  in_valid,
    output wire                  in_ready,
    input  wire [A_WIDTH-1:0]    a_data,
    input  wire [B_WIDTH-1:0]    b_data,
    input  wire                  clear_acc,
    input  wire                  last,
    /* verilator lint_off UNUSEDSIGNAL */
    // Used only when PROD_FRAC > ACC_FRAC (gen_with_round); unused in gen_no_round.
    input  wire                  rng_valid,
    output wire                  rng_ready,
    input  wire [LFSR_WIDTH-1:0] lfsr_val,
    /* verilator lint_on UNUSEDSIGNAL */
    output reg                   out_valid,
    input  wire                  out_ready,
    output reg  [ACC_WIDTH-1:0]  out_data,
    output reg                   sat_flag,
    output reg                   overflow_o,
    output reg                   saturated_o
);

    localparam integer PROD_W = A_WIDTH + B_WIDTH;
    localparam integer PROD_F = A_FRAC + B_FRAC;
    localparam integer SHIFT_L = (ACC_FRAC > PROD_F) ? (ACC_FRAC - PROD_F) : 0;
    localparam integer SHIFT_R = (PROD_F > ACC_FRAC) ? (PROD_F - ACC_FRAC) : 0;
    localparam integer TERM_W = (PROD_F <= ACC_FRAC)
        ? (PROD_W + SHIFT_L)
        : ((PROD_W - SHIFT_R >= 2) ? (PROD_W - SHIFT_R) : 2);
    localparam integer SUM_W = ((TERM_W > ACC_WIDTH) ? TERM_W : ACC_WIDTH) + 2;

    localparam [ACC_WIDTH-1:0] MAX_ACC = {1'b0, {(ACC_WIDTH-1){1'b1}}};
    localparam [ACC_WIDTH-1:0] MIN_ACC = {1'b1, {(ACC_WIDTH-1){1'b0}}};

    reg signed [ACC_WIDTH-1:0] acc_reg;
    reg sat_acc_sticky;

    generate
        if (PROD_F <= ACC_FRAC) begin : gen_no_round
            wire signed [PROD_W-1:0] prod_s;
            wire signed [SUM_W-1:0] term_ext;
            wire signed [SUM_W-1:0] base_ext;
            wire signed [SUM_W-1:0] sum_full;
            wire in_range;
            wire sat_this_add;
            wire [ACC_WIDTH-1:0] sum_next;
            wire accept_in;
            wire combined_overflow;

            assign in_ready = (~out_valid) || out_ready;
            assign rng_ready = 1'b0;
            assign accept_in = in_valid && in_ready;

            assign prod_s = $signed(a_data) * $signed(b_data);
            assign term_ext = $signed({{(SUM_W - PROD_W - SHIFT_L){prod_s[PROD_W-1]}}, prod_s, {SHIFT_L{1'b0}}});
            assign base_ext = clear_acc
                ? {SUM_W{1'b0}}
                : {{(SUM_W - ACC_WIDTH){acc_reg[ACC_WIDTH-1]}}, acc_reg};
            assign sum_full = base_ext + term_ext;

            assign in_range = (&sum_full[SUM_W-1:ACC_WIDTH-1]) ||
                              (~|sum_full[SUM_W-1:ACC_WIDTH-1]);
            assign sat_this_add = ~in_range;
            assign sum_next = (sat_this_add && (SATURATE != 0))
                ? (sum_full[SUM_W-1] ? MIN_ACC : MAX_ACC)
                : sum_full[ACC_WIDTH-1:0];
            assign combined_overflow = sat_this_add || (!clear_acc && sat_acc_sticky);

            always @(posedge clk) begin
                if (rst) begin
                    acc_reg        <= {ACC_WIDTH{1'b0}};
                    sat_acc_sticky <= 1'b0;
                    out_valid      <= 1'b0;
                    out_data       <= {ACC_WIDTH{1'b0}};
                    sat_flag       <= 1'b0;
                    overflow_o     <= 1'b0;
                    saturated_o    <= 1'b0;
                end else begin
                    if (out_valid && out_ready && !accept_in) begin
                        out_valid <= 1'b0;
                    end else if (out_valid && out_ready && accept_in && !last) begin
                        out_valid <= 1'b0;
                    end

                    if (accept_in) begin
                        acc_reg <= $signed(sum_next);
                        if (last) begin
                            out_valid      <= 1'b1;
                            out_data       <= sum_next;
                            sat_flag       <= combined_overflow;
                            overflow_o     <= combined_overflow;
                            saturated_o    <= (SATURATE != 0) && combined_overflow;
                            sat_acc_sticky <= 1'b0;
                        end else begin
                            sat_acc_sticky <= combined_overflow;
                        end
                    end
                end
            end
        end else begin : gen_with_round
            // Product narrowing via ft_stoch_round before accumulation.
            wire signed [PROD_W-1:0] prod_s;
            wire rnd_in_ready;
            wire rnd_out_valid;
            wire [TERM_W-1:0] rnd_out_data;
            wire rnd_sat_flag;
            reg  clear_q;
            reg  last_q;
            reg  pending_q;

            assign prod_s = $signed(a_data) * $signed(b_data);
            assign in_ready = (~pending_q) && rnd_in_ready && ((~out_valid) || out_ready);

            ft_stoch_round #(
                .IN_WIDTH(PROD_W),
                .OUT_WIDTH(TERM_W),
                .SHIFT(SHIFT_R),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_prod_round (
                .clk(clk),
                .rst(rst),
                .in_valid(in_valid && (~pending_q) && ((~out_valid) || out_ready)),
                .in_ready(rnd_in_ready),
                .in_data(prod_s),
                .rng_valid(rng_valid),
                .rng_ready(rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(rnd_out_valid),
                .out_ready(1'b1),
                .out_data(rnd_out_data),
                .sat_flag(rnd_sat_flag)
            );

            wire signed [SUM_W-1:0] term_ext;
            wire signed [SUM_W-1:0] base_ext;
            wire signed [SUM_W-1:0] sum_full;
            wire in_range;
            wire sat_this_add;
            wire [ACC_WIDTH-1:0] sum_next;
            wire combined_overflow;

            assign term_ext = {{(SUM_W - TERM_W){rnd_out_data[TERM_W-1]}}, rnd_out_data};
            assign base_ext = clear_q
                ? {SUM_W{1'b0}}
                : {{(SUM_W - ACC_WIDTH){acc_reg[ACC_WIDTH-1]}}, acc_reg};
            assign sum_full = base_ext + term_ext;

            assign in_range = (&sum_full[SUM_W-1:ACC_WIDTH-1]) ||
                              (~|sum_full[SUM_W-1:ACC_WIDTH-1]);
            assign sat_this_add = (~in_range) || rnd_sat_flag;
            assign sum_next = ((~in_range) && (SATURATE != 0))
                ? (sum_full[SUM_W-1] ? MIN_ACC : MAX_ACC)
                : sum_full[ACC_WIDTH-1:0];
            assign combined_overflow = sat_this_add || (!clear_q && sat_acc_sticky);

            always @(posedge clk) begin
                if (rst) begin
                    acc_reg        <= {ACC_WIDTH{1'b0}};
                    sat_acc_sticky <= 1'b0;
                    clear_q        <= 1'b0;
                    last_q         <= 1'b0;
                    pending_q      <= 1'b0;
                    out_valid      <= 1'b0;
                    out_data       <= {ACC_WIDTH{1'b0}};
                    sat_flag       <= 1'b0;
                    overflow_o     <= 1'b0;
                    saturated_o    <= 1'b0;
                end else begin
                    if (out_valid && out_ready) begin
                        out_valid <= 1'b0;
                    end

                    if (in_valid && in_ready) begin
                        clear_q   <= clear_acc;
                        last_q    <= last;
                        pending_q <= 1'b1;
                    end

                    if (rnd_out_valid) begin
                        pending_q <= 1'b0;
                        acc_reg   <= $signed(sum_next);
                        if (last_q) begin
                            out_valid      <= 1'b1;
                            out_data       <= sum_next;
                            sat_flag       <= combined_overflow;
                            overflow_o     <= combined_overflow;
                            saturated_o    <= (SATURATE != 0) && combined_overflow;
                            sat_acc_sticky <= 1'b0;
                        end else begin
                            sat_acc_sticky <= combined_overflow;
                        end
                    end
                end
            end
        end
    endgenerate

endmodule
