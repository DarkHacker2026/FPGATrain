// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized Fibonacci left-shift LFSR with explicit valid/ready handshake.
//
// Parameters:
//   LFSR_WIDTH : {8, 12, 16, 24, 32}
//   SEED       : 32-bit initial seed (masked to LFSR_WIDTH; 0 falls back to 1)
//
// Reset: synchronous active-high rst.
// Timing: rand_out is registered and available 0 cycles after rst deasserts.
//         Advances on (word_valid && word_ready) at rising clk edge.

`include "ft_pkg.vh"

module ft_lfsr #(
    parameter LFSR_WIDTH = 16,
    parameter [31:0] SEED = 32'h0000A5A5
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  seed_load,
    input  wire [LFSR_WIDTH-1:0] seed_val,
    output wire                  word_valid,
    input  wire                  word_ready,
    output reg  [LFSR_WIDTH-1:0] rand_out
);

    localparam [LFSR_WIDTH-1:0] SEED_MASKED = SEED[LFSR_WIDTH-1:0];
    localparam [LFSR_WIDTH-1:0] SAFE_SEED =
        (SEED_MASKED == {LFSR_WIDTH{1'b0}}) ? {{(LFSR_WIDTH-1){1'b0}}, 1'b1} : SEED_MASKED;

    wire feedback;

    generate
        if (LFSR_WIDTH == 8) begin : gen_taps_8
            assign feedback = rand_out[7] ^ rand_out[5] ^ rand_out[4] ^ rand_out[3];
        end else if (LFSR_WIDTH == 12) begin : gen_taps_12
            assign feedback = rand_out[11] ^ rand_out[5] ^ rand_out[3] ^ rand_out[0];
        end else if (LFSR_WIDTH == 16) begin : gen_taps_16
            assign feedback = rand_out[15] ^ rand_out[13] ^ rand_out[12] ^ rand_out[10];
        end else if (LFSR_WIDTH == 24) begin : gen_taps_24
            assign feedback = rand_out[23] ^ rand_out[22] ^ rand_out[21] ^ rand_out[16];
        end else if (LFSR_WIDTH == 32) begin : gen_taps_32
            assign feedback = rand_out[31] ^ rand_out[21] ^ rand_out[1] ^ rand_out[0];
        end else begin : gen_taps_invalid
            // Illegal LFSR_WIDTH; synthesis/lint will flag out-of-spec width.
            assign feedback = 1'b0;
        end
    endgenerate

    assign word_valid = ~rst;

    always @(posedge clk) begin
        if (rst) begin
            rand_out <= SAFE_SEED;
        end else if (seed_load) begin
            if (seed_val == {LFSR_WIDTH{1'b0}}) begin
                rand_out <= {{(LFSR_WIDTH-1){1'b0}}, 1'b1};
            end else begin
                rand_out <= seed_val;
            end
        end else if (word_valid && word_ready) begin
            rand_out <= {rand_out[LFSR_WIDTH-2:0], feedback};
        end
    end

endmodule
