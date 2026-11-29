// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized fixed-point rounding and range-conversion unit.
//
// Parameters:
//   IN_WIDTH   : >= 2
//   OUT_WIDTH  : >= 1 and <= IN_WIDTH
//   SHIFT      : >= 0 and < IN_WIDTH (fractional bits removed)
//   ROUND_MODE : 0=FT_ROUND_NEAREST (ties-to-even), 1=FT_ROUND_STOCHASTIC, 2=FT_ROUND_TRUNCATE
//   SATURATE   : 1=saturating clamp, 0=two's-complement wraparound
//   LFSR_WIDTH : {8, 12, 16, 24, 32}
//
// Multiword policy (SHIFT > LFSR_WIDTH in stochastic mode):
//   Once in_valid && in_ready accepts an input, the module collects all
//   WORD_COUNT = ceil(SHIFT / LFSR_WIDTH) RNG words (word 0 in LSBs) before
//   accepting another input, even when residual r == 0.

`include "ft_pkg.vh"

module ft_stoch_round #(
    parameter IN_WIDTH   = 20,
    parameter OUT_WIDTH  = 16,
    parameter SHIFT      = 4,
    parameter ROUND_MODE = 1,
    parameter SATURATE   = 1,
    parameter LFSR_WIDTH = 16
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  in_valid,
    output wire                  in_ready,
    input  wire [IN_WIDTH-1:0]   in_data,
    input  wire                  rng_valid,
    output wire                  rng_ready,
    input  wire [LFSR_WIDTH-1:0] lfsr_val,
    output reg                   out_valid,
    input  wire                  out_ready,
    output reg  [OUT_WIDTH-1:0]  out_data,
    output reg                   sat_flag
);

    localparam integer WORD_COUNT =
        ((ROUND_MODE == `FT_ROUND_STOCHASTIC) && (SHIFT > 0))
        ? ((SHIFT + LFSR_WIDTH - 1) / LFSR_WIDTH)
        : 0;
    localparam integer S_SAFE = (SHIFT > 0) ? SHIFT : 1;
    localparam integer CNT_W = (WORD_COUNT > 1) ? `FT_CLOG2(WORD_COUNT) : 1;
    localparam integer BUF_W = (WORD_COUNT > 1) ? (WORD_COUNT * LFSR_WIDTH) : LFSR_WIDTH;

    function [OUT_WIDTH:0] round_and_clip;
        input [IN_WIDTH-1:0] val;
        /* verilator lint_off UNUSEDSIGNAL */
        // Upper bits [BUF_W-1:SHIFT] are intentionally unused per spec: use lowest SHIFT bits.
        input [BUF_W-1:0]    u_wide;
        /* verilator lint_on UNUSEDSIGNAL */
        reg signed [IN_WIDTH:0] q_ext;
        reg signed [IN_WIDTH:0] rounded_ext;
        reg [S_SAFE-1:0] res_bits;
        reg [S_SAFE-1:0] u_bits;
        reg [S_SAFE-1:0] half_bits;
        reg round_up;
        reg in_range;
        reg [OUT_WIDTH-1:0] res_out;
        reg res_sat;
        begin
            if (SHIFT == 0) begin
                rounded_ext = {val[IN_WIDTH-1], val};
            end else begin
                q_ext = {{(S_SAFE+1){val[IN_WIDTH-1]}}, val[IN_WIDTH-1:S_SAFE]};
                res_bits = val[S_SAFE-1:0];
                if (ROUND_MODE == `FT_ROUND_NEAREST) begin
                    half_bits = {S_SAFE{1'b0}};
                    half_bits[S_SAFE-1] = 1'b1;
                    round_up = (res_bits > half_bits) || ((res_bits == half_bits) && q_ext[0]);
                end else if (ROUND_MODE == `FT_ROUND_STOCHASTIC) begin
                    u_bits = u_wide[S_SAFE-1:0];
                    round_up = (u_bits < res_bits);
                end else begin
                    round_up = 1'b0;
                end
                rounded_ext = round_up ? (q_ext + {{IN_WIDTH{1'b0}}, 1'b1}) : q_ext;
            end

            if (OUT_WIDTH == IN_WIDTH) begin
                // Check if rounded_ext[IN_WIDTH] == rounded_ext[IN_WIDTH-1]
                in_range = (rounded_ext[IN_WIDTH] == rounded_ext[IN_WIDTH-1]);
            end else begin
                in_range = (&rounded_ext[IN_WIDTH:OUT_WIDTH-1]) ||
                           (~|rounded_ext[IN_WIDTH:OUT_WIDTH-1]);
            end

            if (in_range) begin
                res_out = rounded_ext[OUT_WIDTH-1:0];
                res_sat = 1'b0;
            end else begin
                res_sat = 1'b1;
                if (SATURATE != 0) begin
                    if (OUT_WIDTH == 1) begin
                        res_out = {{(OUT_WIDTH-1){1'b0}}, rounded_ext[IN_WIDTH]};
                    end else begin
                        res_out = rounded_ext[IN_WIDTH]
                            ? {1'b1, {(OUT_WIDTH-1){1'b0}}}
                            : {1'b0, {(OUT_WIDTH-1){1'b1}}};
                    end
                end else begin
                    res_out = rounded_ext[OUT_WIDTH-1:0];
                end
            end
            round_and_clip = {res_sat, res_out};
        end
    endfunction

    generate
        if (WORD_COUNT <= 1) begin : gen_single_cycle
            wire can_accept_out;
            wire accept_in;
            wire [OUT_WIDTH:0] calc_res;
            wire [BUF_W-1:0] u_single;

            assign can_accept_out = (~out_valid) || out_ready;
            if (WORD_COUNT == 1) begin : gen_need_rng_1
                assign in_ready = can_accept_out && rng_valid;
                assign rng_ready = in_valid && in_ready;
            end else begin : gen_need_rng_0
                assign in_ready = can_accept_out;
                assign rng_ready = 1'b0;
            end

            assign accept_in = in_valid && in_ready;
            assign u_single = {{(BUF_W-LFSR_WIDTH){1'b0}}, lfsr_val};
            assign calc_res = round_and_clip(in_data, u_single);

            always @(posedge clk) begin
                if (rst) begin
                    out_valid <= 1'b0;
                    out_data  <= {OUT_WIDTH{1'b0}};
                    sat_flag  <= 1'b0;
                end else begin
                    if (accept_in) begin
                        out_valid <= 1'b1;
                        out_data  <= calc_res[OUT_WIDTH-1:0];
                        sat_flag  <= calc_res[OUT_WIDTH];
                    end else if (out_ready) begin
                        out_valid <= 1'b0;
                    end
                end
            end
        end else begin : gen_multiword
            reg collecting;
            reg [CNT_W-1:0] word_idx;
            reg [IN_WIDTH-1:0] in_reg;
            reg [BUF_W-1:0] rng_buf;
            wire [BUF_W-1:0] rng_combined;
            wire [OUT_WIDTH:0] calc_res;
            wire accept_in;
            wire last_word;

            assign in_ready = (~collecting) && ((~out_valid) || out_ready);
            assign rng_ready = collecting;
            assign accept_in = in_valid && in_ready;
            assign last_word = (word_idx == (WORD_COUNT[CNT_W-1:0] - {{(CNT_W-1){1'b0}}, 1'b1}));

            // Combine already-collected words with incoming word at word_idx
            assign rng_combined = rng_buf | ({{(BUF_W-LFSR_WIDTH){1'b0}}, lfsr_val} << (word_idx * LFSR_WIDTH));
            assign calc_res = round_and_clip(in_reg, rng_combined);

            always @(posedge clk) begin
                if (rst) begin
                    collecting <= 1'b0;
                    word_idx   <= {CNT_W{1'b0}};
                    in_reg     <= {IN_WIDTH{1'b0}};
                    rng_buf    <= {BUF_W{1'b0}};
                    out_valid  <= 1'b0;
                    out_data   <= {OUT_WIDTH{1'b0}};
                    sat_flag   <= 1'b0;
                end else begin
                    if (out_valid && out_ready) begin
                        out_valid <= 1'b0;
                    end

                    if (accept_in) begin
                        collecting <= 1'b1;
                        word_idx   <= {CNT_W{1'b0}};
                        in_reg     <= in_data;
                        rng_buf    <= {BUF_W{1'b0}};
                    end else if (collecting && rng_valid && rng_ready) begin
                        if (last_word) begin
                            collecting <= 1'b0;
                            word_idx   <= {CNT_W{1'b0}};
                            out_valid  <= 1'b1;
                            out_data   <= calc_res[OUT_WIDTH-1:0];
                            sat_flag   <= calc_res[OUT_WIDTH];
                        end else begin
                            rng_buf  <= rng_combined;
                            word_idx <= word_idx + {{(CNT_W-1){1'b0}}, 1'b1};
                        end
                    end
                end
            end
        end
    endgenerate

endmodule
