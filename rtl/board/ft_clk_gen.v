// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_clk_gen #(
    parameter integer OUT_MHZ = 100
) (
    input  wire clk_in,
    input  wire rst_n,
    output wire clk_out,
    output wire locked
);
`ifdef VERILATOR
    reg [3:0] lock_cnt;
    reg       locked_r;
    reg       div_clk;

    always @(posedge clk_in or negedge rst_n) begin
        if (!rst_n) begin
            lock_cnt <= 4'd0;
            locked_r <= 1'b0;
            div_clk  <= 1'b0;
        end else begin
            div_clk <= ~div_clk;
            if (!locked_r) begin
                if (lock_cnt == 4'd7) begin
                    locked_r <= 1'b1;
                end else begin
                    lock_cnt <= lock_cnt + 4'd1;
                end
            end
        end
    end

    assign clk_out = (OUT_MHZ == 50) ? div_clk : clk_in;
    assign locked  = locked_r;
`else
    localparam real    CLKOUT_DIV = (OUT_MHZ == 50) ? 20.0 : 10.0;
    wire clkfb_in;
    wire clkfb_out;
    wire clk_mmcm;

    MMCME2_BASE #(
        .BANDWIDTH          ("OPTIMIZED"),
        .CLKFBOUT_MULT_F    (10.0),
        .CLKIN1_PERIOD      (10.0),
        .CLKOUT0_DIVIDE_F   (CLKOUT_DIV),
        .DIVCLK_DIVIDE      (1),
        .STARTUP_WAIT       ("FALSE")
    ) u_mmcm (
        .CLKOUT0  (clk_mmcm),
        .CLKFBOUT (clkfb_out),
        .LOCKED   (locked),
        .CLKIN1   (clk_in),
        .PWRDWN   (1'b0),
        .RST      (~rst_n),
        .CLKFBIN  (clkfb_in)
    );

    BUFG u_bufg_fb  (.I(clkfb_out), .O(clkfb_in));
    BUFG u_bufg_out (.I(clk_mmcm),  .O(clk_out));
`endif
endmodule
