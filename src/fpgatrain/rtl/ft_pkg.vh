// SPDX-License-Identifier: CERN-OHL-P-2.0
// FPGATrain shared Verilog-2001 constants and compile-time helpers.

`ifndef FT_PKG_VH
`define FT_PKG_VH

`define FT_ROUND_NEAREST    0
`define FT_ROUND_STOCHASTIC 1
`define FT_ROUND_TRUNCATE   2

// Verilog-2001 compile-time ceil(log2(x)) helper for positive integers up to 2^32.
`define FT_CLOG2(x) ( \
    ((x) <= 2) ? 1 : \
    ((x) <= 4) ? 2 : \
    ((x) <= 8) ? 3 : \
    ((x) <= 16) ? 4 : \
    ((x) <= 32) ? 5 : \
    ((x) <= 64) ? 6 : \
    ((x) <= 128) ? 7 : \
    ((x) <= 256) ? 8 : \
    ((x) <= 512) ? 9 : \
    ((x) <= 1024) ? 10 : \
    ((x) <= 2048) ? 11 : \
    ((x) <= 4096) ? 12 : \
    ((x) <= 8192) ? 13 : \
    ((x) <= 16384) ? 14 : \
    ((x) <= 32768) ? 15 : \
    ((x) <= 65536) ? 16 : 32)

`endif // FT_PKG_VH
