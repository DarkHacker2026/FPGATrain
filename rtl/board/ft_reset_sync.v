// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain contributors
// SPDX-License-Identifier: Apache-2.0

module ft_reset_sync (
    input  wire clk,
    input  wire ext_rst_n,
    input  wire mmcm_locked,
    output wire rst_n_sync
);
    wire async_rst_n = ext_rst_n & mmcm_locked;

    reg sync_0;
    /* verilator lint_off SYNCASYNCNET */
    reg sync_1;
    /* verilator lint_on SYNCASYNCNET */

    always @(posedge clk or negedge async_rst_n) begin
        if (!async_rst_n) begin
            sync_0 <= 1'b0;
            sync_1 <= 1'b0;
        end else begin
            sync_0 <= 1'b1;
            sync_1 <= sync_0;
        end
    end

    assign rst_n_sync = sync_1;
endmodule
