// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized power-of-two fixed-point scaler:
//   q_out = round(q_in * 2^(SCALE_SHIFT - IN_FRAC + OUT_FRAC))
// followed by saturate_or_wrap into OUT_WIDTH.

`include "ft_pkg.vh"

module ft_pow2_scale #(
    parameter IN_WIDTH    = 16,
    parameter IN_FRAC     = 12,
    parameter OUT_WIDTH   = 16,
    parameter OUT_FRAC    = 10,
    parameter SCALE_SHIFT = -7,
    parameter ROUND_MODE  = 1,
    parameter SATURATE    = 1,
    parameter LFSR_WIDTH  = 16
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  in_valid,
    output wire                  in_ready,
    input  wire [IN_WIDTH-1:0]   in_data,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                  rng_valid,
    output wire                  rng_ready,
    input  wire [LFSR_WIDTH-1:0] lfsr_val,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire                  out_valid,
    input  wire                  out_ready,
    output wire [OUT_WIDTH-1:0]  out_data,
    output wire                  sat_flag
);

    localparam integer INT_SHIFT = SCALE_SHIFT - IN_FRAC + OUT_FRAC;
    localparam integer SHIFT_R   = (INT_SHIFT < 0) ? (-INT_SHIFT) : 0;
    localparam integer SHIFT_L   = (INT_SHIFT > 0) ? INT_SHIFT : 0;

    localparam integer MAX_W_IO  = (IN_WIDTH > OUT_WIDTH) ? IN_WIDTH : OUT_WIDTH;
    localparam integer RND_IN_W  = (MAX_W_IO > (SHIFT_R + 1)) ? MAX_W_IO : (SHIFT_R + 1);
    localparam integer EXT_L_W   = ((IN_WIDTH + SHIFT_L) > OUT_WIDTH ? (IN_WIDTH + SHIFT_L) : OUT_WIDTH) + 2;

    localparam [OUT_WIDTH-1:0] MAX_OUT = {1'b0, {(OUT_WIDTH-1){1'b1}}};
    localparam [OUT_WIDTH-1:0] MIN_OUT = {1'b1, {(OUT_WIDTH-1){1'b0}}};

    generate
        if (SHIFT_R > 0) begin : gen_scale_right
            wire [RND_IN_W-1:0] in_ext = {{(RND_IN_W - IN_WIDTH){in_data[IN_WIDTH-1]}}, in_data};
            ft_stoch_round #(
                .IN_WIDTH(RND_IN_W),
                .OUT_WIDTH(OUT_WIDTH),
                .SHIFT(SHIFT_R),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_round (
                .clk(clk),
                .rst(rst),
                .in_valid(in_valid),
                .in_ready(in_ready),
                .in_data(in_ext),
                .rng_valid(rng_valid),
                .rng_ready(rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(out_valid),
                .out_ready(out_ready),
                .out_data(out_data),
                .sat_flag(sat_flag)
            );
        end else begin : gen_scale_left
            reg                 out_valid_q;
            reg [OUT_WIDTH-1:0] out_data_q;
            reg                 sat_flag_q;

            wire signed [EXT_L_W-1:0] shifted_s = $signed({{(EXT_L_W - IN_WIDTH - SHIFT_L){in_data[IN_WIDTH-1]}},
                                                           in_data, {SHIFT_L{1'b0}}});
            wire in_range = (&shifted_s[EXT_L_W-1:OUT_WIDTH-1]) || (~|shifted_s[EXT_L_W-1:OUT_WIDTH-1]);

            assign rng_ready = 1'b0;
            assign in_ready  = (~out_valid_q) || out_ready;
            assign out_valid = out_valid_q;
            assign out_data  = out_data_q;
            assign sat_flag  = sat_flag_q;

            always @(posedge clk) begin
                if (rst) begin
                    out_valid_q <= 1'b0;
                    out_data_q  <= {OUT_WIDTH{1'b0}};
                    sat_flag_q  <= 1'b0;
                end else begin
                    if (in_valid && in_ready) begin
                        out_valid_q <= 1'b1;
                        sat_flag_q  <= ~in_range;
                        if ((~in_range) && (SATURATE != 0)) begin
                            out_data_q <= shifted_s[EXT_L_W-1] ? MIN_OUT : MAX_OUT;
                        end else begin
                            out_data_q <= shifted_s[OUT_WIDTH-1:0];
                        end
                    end else if (out_valid_q && out_ready) begin
                        out_valid_q <= 1'b0;
                    end
                end
            end
        end
    endgenerate

endmodule
