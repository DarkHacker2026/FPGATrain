// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized signed fixed-point ReLU activation with elastic 1-entry output register.
//
// Parameters:
//   DATA_WIDTH : signed data width (>= 2)
//   FRAC_BITS  : interface metadata only (unused in arithmetic)

module ft_relu #(
    parameter DATA_WIDTH = 16,
    /* verilator lint_off UNUSEDPARAM */
    parameter FRAC_BITS  = 10
    /* verilator lint_on UNUSEDPARAM */
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  in_valid,
    output wire                  in_ready,
    input  wire [DATA_WIDTH-1:0] in_data,
    output wire                  out_valid,
    input  wire                  out_ready,
    output reg  [DATA_WIDTH-1:0] out_data
);

    reg out_valid_q;

    assign out_valid = out_valid_q;
    assign in_ready  = (~out_valid_q) || out_ready;

    always @(posedge clk) begin
        if (rst) begin
            out_valid_q <= 1'b0;
            out_data    <= {DATA_WIDTH{1'b0}};
        end else begin
            if (in_valid && in_ready) begin
                out_valid_q <= 1'b1;
                out_data    <= ($signed(in_data) > 0) ? in_data : {DATA_WIDTH{1'b0}};
            end else if (out_valid_q && out_ready) begin
                out_valid_q <= 1'b0;
            end
        end
    end

endmodule
