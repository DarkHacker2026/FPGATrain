// SPDX-License-Identifier: CERN-OHL-P-2.0
// Copyright (c) 2026 FPGATrain Contributors
//
// ft_sync_ram.v - Vendor-neutral synchronous-read, single-write-port RAM.
// Designed for clean Block RAM (BRAM / EBR / M10K) inference across FPGA
// families without vendor-specific primitives or IP.
//
// Read-latency policy:
//   Address issued on cycle T (with re=1) produces valid rd_data on cycle T+1.
//   No read-write bypass; controller must wait 1 cycle after a write before
//   issuing a dependent read.
//
// Reset policy:
//   Large synchronous memories are NOT cleared by reset. The controller must
//   initialize or overwrite every required location before dependent reads.

module ft_sync_ram #(
    parameter DATA_WIDTH = 16,
    parameter DEPTH      = 1024,
    parameter ADDR_WIDTH = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] wr_addr,
    input  wire [DATA_WIDTH-1:0] wr_data,
    input  wire                  re,
    input  wire [ADDR_WIDTH-1:0] rd_addr,
    output reg  [DATA_WIDTH-1:0] rd_data
);

    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) begin
            mem[wr_addr] <= wr_data;
        end
        if (re) begin
            rd_data <= mem[rd_addr];
        end
    end

endmodule
