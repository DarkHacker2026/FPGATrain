// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized two-stage dense backward layer.
//
// Stage 1 (P=1): weight_grad[o][i] = requantize(act[i] * grad_out[o]) in row-major order.
// Stage 2 (P lanes): grad_in[i] = requantize(sum_o W[o][i] * grad_out[o]) in ascending i.
// Weight memory: row-major addr = o * IN_DIM + i (transposed access in Stage 2).

`include "ft_pkg.vh"

module ft_dense_bwd #(
    parameter IN_DIM            = 4,
    parameter OUT_DIM           = 4,
    parameter P                 = 1,
    parameter ACT_WIDTH         = 16,
    parameter ACT_FRAC          = 10,
    parameter WEIGHT_WIDTH      = 16,
    parameter WEIGHT_FRAC       = 10,
    parameter GRAD_OUT_WIDTH    = 16,
    parameter GRAD_OUT_FRAC     = 12,
    parameter GRAD_IN_WIDTH     = 16,
    parameter GRAD_IN_FRAC      = 12,
    parameter WEIGHT_GRAD_WIDTH = 16,
    parameter WEIGHT_GRAD_FRAC  = 12,
    parameter ACC_WIDTH         = 38,
    parameter ACC_FRAC          = 22,
    parameter ROUND_MODE        = 1,
    parameter SATURATE          = 1,
    parameter LFSR_WIDTH        = 16,
    parameter MEMORY_BANK_COUNT = 8,
    parameter MEMORY_BANK_DEPTH = 16384,
    /* verilator lint_off UNUSEDPARAM */
    parameter MEMORY_BANK_WIDTH = WEIGHT_WIDTH,
    parameter EXT_W_PORT        = 0,
    parameter EXT_W_PIPE        = 0
    /* verilator lint_on UNUSEDPARAM */
) (
    input  wire                                                        clk,
    input  wire                                                        rst,

    // Cached forward activations (IN_DIM beats)
    input  wire                                                        act_valid,
    output wire                                                        act_ready,
    input  wire [ACT_WIDTH-1:0]                                        act_data,

    // Output gradients (OUT_DIM beats; last_grad_out marks final beat)
    input  wire                                                        grad_out_valid,
    output wire                                                        grad_out_ready,
    input  wire [GRAD_OUT_WIDTH-1:0]                                   grad_out_data,
    input  wire                                                        last_grad_out,

    // Weight-gradient output (Stage 1: row-major o=0..OUT_DIM-1, i=0..IN_DIM-1)
    output wire                                                        weight_grad_valid,
    input  wire                                                        weight_grad_ready,
    output reg  [WEIGHT_GRAD_WIDTH-1:0]                                weight_grad_data,

    // Input-gradient output (Stage 2: ascending i=0..IN_DIM-1)
    output wire                                                        grad_in_valid,
    input  wire                                                        grad_in_ready,
    output reg  [GRAD_IN_WIDTH-1:0]                                    grad_in_data,

    // Weight memory write + 1-cycle registered readback (ignored when busy == 1)
    input  wire                                                        w_wr_en,
    input  wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   w_wr_addr,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [WEIGHT_WIDTH-1:0]                                     w_wr_data,
    /* verilator lint_on UNUSEDSIGNAL */
    input  wire                                                        w_rd_en,
    input  wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   w_rd_addr,
    output reg  [WEIGHT_WIDTH-1:0]                                     w_rd_data,

    // Optional external synchronous-read weight port (when EXT_W_PORT == 1)
    output wire                                                        ext_w_re,
    output wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   ext_w_raddr,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [WEIGHT_WIDTH-1:0]                                     ext_w_rdata,
    /* verilator lint_on UNUSEDSIGNAL */

    // RNG handshake
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                                                        rng_valid,
    output wire                                                        rng_ready,
    input  wire [LFSR_WIDTH-1:0]                                       lfsr_val,
    /* verilator lint_on UNUSEDSIGNAL */

    // Status, separate saturation flags, and simultaneous memory error flag
    output wire                                                        busy,
    output reg                                                         weight_grad_sat_flag,
    output reg                                                         grad_in_sat_flag,
    output reg                                                         sat_flag,
    output reg                                                         error_o
);

    localparam integer DEPTH_W    = IN_DIM * OUT_DIM;
    localparam integer ADDR_WIDTH = (DEPTH_W <= 1) ? 1 : $clog2(DEPTH_W);
    localparam integer IN_IDX_W   = (IN_DIM <= 1)  ? 1 : $clog2(IN_DIM);
    localparam integer OUT_IDX_W  = (OUT_DIM <= 1) ? 1 : $clog2(OUT_DIM);
    localparam integer NUM_TILES  = (OUT_DIM + P - 1) / P;
    localparam integer TILE_IDX_W = (NUM_TILES <= 1) ? 1 : $clog2(NUM_TILES);

    localparam integer DW_PROD_W  = ACT_WIDTH + GRAD_OUT_WIDTH;
    localparam integer DW_PROD_F  = ACT_FRAC + GRAD_OUT_FRAC;
    localparam integer SHIFT_R_WG = (DW_PROD_F > WEIGHT_GRAD_FRAC) ? (DW_PROD_F - WEIGHT_GRAD_FRAC) : 0;
    localparam integer SHIFT_L_WG = (WEIGHT_GRAD_FRAC > DW_PROD_F) ? (WEIGHT_GRAD_FRAC - DW_PROD_F) : 0;
    localparam integer WG_EXT_W   = ((DW_PROD_W + SHIFT_L_WG) > WEIGHT_GRAD_WIDTH
                                     ? (DW_PROD_W + SHIFT_L_WG) : WEIGHT_GRAD_WIDTH) + 2;

    localparam integer DIN_PROD_W  = WEIGHT_WIDTH + GRAD_OUT_WIDTH;
    localparam integer DIN_PROD_F  = WEIGHT_FRAC + GRAD_OUT_FRAC;
    localparam integer SHIFT_L_MAC = (ACC_FRAC > DIN_PROD_F) ? (ACC_FRAC - DIN_PROD_F) : 0;
    localparam integer SHIFT_R_MAC = (DIN_PROD_F > ACC_FRAC) ? (DIN_PROD_F - ACC_FRAC) : 0;
    localparam integer SUM_W       = DIN_PROD_W + SHIFT_L_MAC + 2;
    localparam integer EXT_W       = (SUM_W > ACC_WIDTH + 2) ? SUM_W : (ACC_WIDTH + 2);

    localparam integer SHIFT_R_GIN = (ACC_FRAC > GRAD_IN_FRAC) ? (ACC_FRAC - GRAD_IN_FRAC) : 0;
    localparam integer SHIFT_L_GIN = (GRAD_IN_FRAC > ACC_FRAC) ? (GRAD_IN_FRAC - ACC_FRAC) : 0;
    localparam integer GIN_EXT_W   = ((ACC_WIDTH + SHIFT_L_GIN) > GRAD_IN_WIDTH
                                      ? (ACC_WIDTH + SHIFT_L_GIN) : GRAD_IN_WIDTH) + 2;

    localparam [WEIGHT_GRAD_WIDTH-1:0] MAX_WG = {1'b0, {(WEIGHT_GRAD_WIDTH-1){1'b1}}};
    localparam [WEIGHT_GRAD_WIDTH-1:0] MIN_WG = {1'b1, {(WEIGHT_GRAD_WIDTH-1){1'b0}}};
    localparam [ACC_WIDTH-1:0] MAX_ACC        = {1'b0, {(ACC_WIDTH-1){1'b1}}};
    localparam [ACC_WIDTH-1:0] MIN_ACC        = {1'b1, {(ACC_WIDTH-1){1'b0}}};
    localparam [GRAD_IN_WIDTH-1:0] MAX_GIN    = {1'b0, {(GRAD_IN_WIDTH-1){1'b1}}};
    localparam [GRAD_IN_WIDTH-1:0] MIN_GIN    = {1'b1, {(GRAD_IN_WIDTH-1){1'b0}}};

    localparam [2:0] ST_IDLE     = 3'd0;
    localparam [2:0] ST_LOAD     = 3'd1;
    localparam [2:0] ST_WG_REQ   = 3'd2;
    localparam [2:0] ST_WG_OUT   = 3'd3;
    localparam [2:0] ST_GIN_MAC  = 3'd4;
    localparam [2:0] ST_GIN_REQ  = 3'd5;
    localparam [2:0] ST_GIN_OUT  = 3'd6;

    reg [2:0] state;
    reg       wg_valid_q;
    reg       gin_valid_q;
    reg       act_done_q;
    reg       gout_done_q;
    reg       wg_prefetch_q;

    reg [IN_IDX_W-1:0]   in_idx;
    reg [OUT_IDX_W-1:0]  out_idx;
    reg                  ext_pipe_wait;
    reg [ADDR_WIDTH-1:0] tile_base_q;
    reg [TILE_IDX_W-1:0] tile_idx;

    localparam integer W_NBANKS     = (DEPTH_W > MEMORY_BANK_DEPTH) ? MEMORY_BANK_COUNT : 1;
    localparam integer W_BANK_DEPTH = (W_NBANKS > 1) ? ((DEPTH_W + W_NBANKS - 1) / W_NBANKS) : DEPTH_W;
    localparam integer W_BADDR_W    = (W_BANK_DEPTH <= 1) ? 1 : $clog2(W_BANK_DEPTH);
    localparam integer W_BANK_SEL_W = (W_NBANKS <= 1) ? 1 : $clog2(W_NBANKS);
    localparam integer W_RAMS       = (W_NBANKS > 1) ? W_NBANKS : P;

    wire                  act_ram_we    = ((state == ST_IDLE) || (state == ST_LOAD)) && act_valid && act_ready;
    wire [IN_IDX_W-1:0]   act_ram_waddr = (state == ST_IDLE) ? {IN_IDX_W{1'b0}} : in_idx;
    reg  [IN_IDX_W-1:0]   act_ram_raddr;
    wire [ACT_WIDTH-1:0]  act_ram_rdata;

    ft_sync_ram #(
        .DATA_WIDTH (ACT_WIDTH),
        .DEPTH      (IN_DIM),
        .ADDR_WIDTH (IN_IDX_W)
    ) u_act_ram (
        .clk     (clk),
        .we      (act_ram_we),
        .wr_addr (act_ram_waddr),
        .wr_data (act_data),
        .re      (1'b1),
        .rd_addr (act_ram_raddr),
        .rd_data (act_ram_rdata)
    );
    reg signed [GRAD_OUT_WIDTH-1:0] gout_mem [0:OUT_DIM-1];
    reg signed [GRAD_OUT_WIDTH-1:0] gout_rd_q;

    /* verilator lint_off UNUSEDSIGNAL */
    reg  [W_NBANKS-1:0]             w_bank_we;
    reg  [W_BADDR_W-1:0]            w_bank_waddr;
    reg  [W_RAMS-1:0]               w_ram_re;
    reg  [W_BADDR_W-1:0]            w_ram_raddr [0:W_RAMS-1];
    /* verilator lint_on UNUSEDSIGNAL */
    wire [WEIGHT_WIDTH-1:0]         w_ram_rdata [0:W_RAMS-1];
    reg  [W_BANK_SEL_W-1:0]         w_rd_bank_q [0:P-1];
    reg  [W_BANK_SEL_W-1:0]         w_host_bank_q;

    genvar gb;
    generate
        if (EXT_W_PORT == 0) begin : gen_local_w
            if (W_NBANKS > 1) begin : gen_banked
                for (gb = 0; gb < W_NBANKS; gb = gb + 1) begin : gen_w_bank
                    ft_sync_ram #(
                        .DATA_WIDTH (WEIGHT_WIDTH),
                        .DEPTH      (W_BANK_DEPTH),
                        .ADDR_WIDTH (W_BADDR_W)
                    ) u_w_ram (
                        .clk     (clk),
                        .we      (w_bank_we[gb]),
                        .wr_addr (w_bank_waddr),
                        .wr_data (w_wr_data),
                        .re      (w_ram_re[gb]),
                        .rd_addr (w_ram_raddr[gb]),
                        .rd_data (w_ram_rdata[gb])
                    );
                end
            end else begin : gen_lanes
                for (gb = 0; gb < P; gb = gb + 1) begin : gen_w_lane
                    ft_sync_ram #(
                        .DATA_WIDTH (WEIGHT_WIDTH),
                        .DEPTH      (W_BANK_DEPTH),
                        .ADDR_WIDTH (W_BADDR_W)
                    ) u_w_ram (
                        .clk     (clk),
                        .we      (w_bank_we[0]),
                        .wr_addr (w_bank_waddr),
                        .wr_data (w_wr_data),
                        .re      (w_ram_re[gb]),
                        .rd_addr (w_ram_raddr[gb]),
                        .rd_data (w_ram_rdata[gb])
                    );
                end
            end
        end else begin : gen_ext_w
            for (gb = 0; gb < W_RAMS; gb = gb + 1) begin : gen_w_tie
                assign w_ram_rdata[gb] = {WEIGHT_WIDTH{1'b0}};
            end
        end
    endgenerate

    assign ext_w_re    = (EXT_W_PORT != 0) ? (|w_ram_re) : 1'b0;
    assign ext_w_raddr = (EXT_W_PORT != 0) ? w_next_idx : {ADDR_WIDTH{1'b0}};

    integer wb_i, wk_i;
    reg [ADDR_WIDTH-1:0] w_next_idx;
    reg [IN_IDX_W-1:0]   next_in_idx;
    reg [TILE_IDX_W-1:0] next_tile_idx;

    always @(*) begin
        if (state == ST_WG_OUT && weight_grad_ready) begin
            act_ram_raddr = (in_idx == (IN_DIM[IN_IDX_W-1:0] - {{(IN_IDX_W-1){1'b0}}, 1'b1})) ? {IN_IDX_W{1'b0}} : (in_idx + {{(IN_IDX_W-1){1'b0}}, 1'b1});
        end else if (state == ST_WG_REQ) begin
            act_ram_raddr = in_idx;
        end else begin
            act_ram_raddr = {IN_IDX_W{1'b0}};
        end

        w_bank_we     = {W_NBANKS{1'b0}};
        w_bank_waddr  = {W_BADDR_W{1'b0}};
        w_ram_re      = {W_RAMS{1'b0}};
        next_in_idx   = {IN_IDX_W{1'b0}};
        next_tile_idx = {TILE_IDX_W{1'b0}};
        w_next_idx    = {ADDR_WIDTH{1'b0}};
        for (wb_i = 0; wb_i < W_RAMS; wb_i = wb_i + 1) begin
            w_ram_raddr[wb_i] = {W_BADDR_W{1'b0}};
        end

        if (!busy && w_wr_en && !w_rd_en) begin
            if (W_NBANKS == 1) begin
                w_bank_we[0] = 1'b1;
                w_bank_waddr = w_wr_addr[W_BADDR_W-1:0];
            end else begin
                /* verilator lint_off SELRANGE */
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_bank_we[w_wr_addr[W_BANK_SEL_W-1:0]] = 1'b1;
                w_bank_waddr = w_wr_addr[ADDR_WIDTH-1:W_BANK_SEL_W];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
                /* verilator lint_on SELRANGE */
            end
        end

        if (!busy && w_rd_en && !w_wr_en) begin
            if (W_NBANKS == 1) begin
                w_ram_re[0]    = 1'b1;
                w_ram_raddr[0] = w_rd_addr[W_BADDR_W-1:0];
            end else begin
                /* verilator lint_off SELRANGE */
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_ram_re[w_rd_addr[W_BANK_SEL_W-1:0]]    = 1'b1;
                w_ram_raddr[w_rd_addr[W_BANK_SEL_W-1:0]] = w_rd_addr[ADDR_WIDTH-1:W_BANK_SEL_W];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
                /* verilator lint_on SELRANGE */
            end
        end else if (state == ST_GIN_MAC || state == ST_GIN_OUT || (state == ST_WG_OUT && weight_grad_ready && ({{(32-IN_IDX_W){1'b0}}, in_idx} == (IN_DIM - 1)) && ({{(32-OUT_IDX_W){1'b0}}, out_idx} == (OUT_DIM - 1)))) begin
            next_in_idx   = in_idx;
            next_tile_idx = tile_idx;
            if (state == ST_WG_OUT) begin
                next_in_idx   = {IN_IDX_W{1'b0}};
                next_tile_idx = {TILE_IDX_W{1'b0}};
            end else if (state == ST_GIN_OUT) begin
                next_in_idx   = in_idx + {{(IN_IDX_W-1){1'b0}}, 1'b1};
                next_tile_idx = {TILE_IDX_W{1'b0}};
            end else if (state == ST_GIN_MAC) begin
                next_tile_idx = ext_pipe_wait ? tile_idx : (tile_idx + {{(TILE_IDX_W-1){1'b0}}, 1'b1});
            end
            for (wk_i = 0; wk_i < P; wk_i = wk_i + 1) begin
                if (($unsigned(next_tile_idx) * P + wk_i) < OUT_DIM) begin
                    /* verilator lint_off WIDTHTRUNC */
                    w_next_idx = (P == 1 && EXT_W_PIPE != 0)
                        ? ({{(32-ADDR_WIDTH){1'b0}}, tile_base_q} + {{(32-IN_IDX_W){1'b0}}, next_in_idx})
                        : (((($unsigned(next_tile_idx) * P) + wk_i) * IN_DIM) + {{(32-IN_IDX_W){1'b0}}, next_in_idx});
                    /* verilator lint_on WIDTHTRUNC */
                    if (W_NBANKS == 1) begin
                        w_ram_re[wk_i]    = 1'b1;
                        w_ram_raddr[wk_i] = w_next_idx[W_BADDR_W-1:0];
                    end else begin
                        /* verilator lint_off SELRANGE */
                        /* verilator lint_off WIDTHTRUNC */
                        /* verilator lint_off WIDTHEXPAND */
                        w_ram_re[w_next_idx[W_BANK_SEL_W-1:0]]    = 1'b1;
                        w_ram_raddr[w_next_idx[W_BANK_SEL_W-1:0]] = w_next_idx[ADDR_WIDTH-1:W_BANK_SEL_W];
                        /* verilator lint_on WIDTHEXPAND */
                        /* verilator lint_on WIDTHTRUNC */
                        /* verilator lint_on SELRANGE */
                    end
                end
            end
        end
    end

    always @(*) begin
        /* verilator lint_off WIDTHEXPAND */
        w_rd_data = (W_NBANKS == 1) ? w_ram_rdata[0] : w_ram_rdata[w_host_bank_q];
        /* verilator lint_on WIDTHEXPAND */
    end

    reg signed [ACC_WIDTH-1:0] acc_reg;
    reg                        gin_acc_sat_q;

    assign busy              = (state != ST_IDLE);
    assign weight_grad_valid = wg_valid_q;
    assign grad_in_valid     = gin_valid_q;
    assign act_ready         = ((state == ST_IDLE) || (state == ST_LOAD)) && (~act_done_q);
    assign grad_out_ready    = ((state == ST_IDLE) || (state == ST_LOAD)) && (~gout_done_q);

    // -------------------------------------------------------------------------
    // Stage 1: Weight gradient requantization (P=1)
    // -------------------------------------------------------------------------
    reg                          wg_req_in_valid;
    reg                          wg_prod_valid_q;
    reg signed [DW_PROD_W-1:0]   wg_prod_q;
    wire                         wg_req_in_ready;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [DW_PROD_W-1:0]         wg_prod_u;
    /* verilator lint_on UNUSEDSIGNAL */
    wire                         wg_rng_ready;
    wire                         wg_req_out_valid;
    wire [WEIGHT_GRAD_WIDTH-1:0] wg_req_out_data;
    wire                         wg_req_sat_flag;

    wire signed [DW_PROD_W-1:0] wg_prod_s = $signed(act_ram_rdata) * gout_mem[out_idx];
    assign wg_prod_u = wg_prod_q;

    generate
        if (SHIFT_R_WG > 0) begin : gen_wg_round
            ft_stoch_round #(
                .IN_WIDTH(DW_PROD_W),
                .OUT_WIDTH(WEIGHT_GRAD_WIDTH),
                .SHIFT(SHIFT_R_WG),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_wg_round (
                .clk(clk),
                .rst(rst),
                .in_valid(wg_req_in_valid),
                .in_ready(wg_req_in_ready),
                .in_data(wg_prod_u),
                .rng_valid(rng_valid && (state == ST_WG_REQ)),
                .rng_ready(wg_rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(wg_req_out_valid),
                .out_ready(1'b1),
                .out_data(wg_req_out_data),
                .sat_flag(wg_req_sat_flag)
            );
        end else begin : gen_wg_shift_l
            reg                          wg_vq;
            reg [WEIGHT_GRAD_WIDTH-1:0]  wg_dq;
            reg                          wg_sq;
            wire signed [WG_EXT_W-1:0] wg_ext = $signed({{(WG_EXT_W - DW_PROD_W - SHIFT_L_WG){wg_prod_s[DW_PROD_W-1]}},
                                                          wg_prod_s, {SHIFT_L_WG{1'b0}}});
            wire wg_in_range = (&wg_ext[WG_EXT_W-1:WEIGHT_GRAD_WIDTH-1]) ||
                               (~|wg_ext[WG_EXT_W-1:WEIGHT_GRAD_WIDTH-1]);
            assign wg_rng_ready     = 1'b0;
            assign wg_req_in_ready  = ~wg_vq;
            assign wg_req_out_valid = wg_vq;
            assign wg_req_out_data  = wg_dq;
            assign wg_req_sat_flag  = wg_sq;

            always @(posedge clk) begin
                if (rst) begin
                    wg_vq <= 1'b0;
                    wg_dq <= {WEIGHT_GRAD_WIDTH{1'b0}};
                    wg_sq <= 1'b0;
                end else begin
                    wg_vq <= 1'b0;
                    if (wg_req_in_valid && wg_req_in_ready) begin
                        wg_vq <= 1'b1;
                        wg_sq <= ~wg_in_range;
                        if ((~wg_in_range) && (SATURATE != 0)) begin
                            wg_dq <= wg_ext[WG_EXT_W-1] ? MIN_WG : MAX_WG;
                        end else begin
                            wg_dq <= wg_ext[WEIGHT_GRAD_WIDTH-1:0];
                        end
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 2: Input gradient P-lane transposed MAC + ascending lane reduction
    // -------------------------------------------------------------------------
    reg signed [ACC_WIDTH-1:0] lane_acc [0:P];
    reg                        lane_sat [0:P];

    always @(*) begin : proc_bwd_p_lanes
        integer k;
        integer idx_o;
        /* verilator lint_off UNUSEDSIGNAL */
        integer idx_w;
        /* verilator lint_on UNUSEDSIGNAL */
        reg signed [WEIGHT_WIDTH-1:0]   w_op;
        reg signed [GRAD_OUT_WIDTH-1:0] g_op;
        reg signed [DIN_PROD_W-1:0]     prod_k;
        reg signed [DIN_PROD_W-1:0]     prod_shifted;
        reg signed [EXT_W-1:0]          term_ext;
        reg signed [EXT_W-1:0]          acc_ext;
        reg signed [EXT_W-1:0]          sum_full;
        reg                             in_range_k;
        reg                             sat_k;

        idx_w        = 0;
        w_op         = {WEIGHT_WIDTH{1'b0}};
        g_op         = {GRAD_OUT_WIDTH{1'b0}};
        prod_k       = {DIN_PROD_W{1'b0}};
        prod_shifted = {DIN_PROD_W{1'b0}};
        term_ext     = {EXT_W{1'b0}};
        acc_ext      = {EXT_W{1'b0}};
        sum_full     = {EXT_W{1'b0}};
        in_range_k   = 1'b1;
        sat_k        = 1'b0;

        lane_acc[0] = acc_reg;
        lane_sat[0] = gin_acc_sat_q;

        for (k = 0; k < P; k = k + 1) begin
            idx_o = ($unsigned(tile_idx) * P) + k;
            if (idx_o < OUT_DIM) begin
                idx_w  = (idx_o * IN_DIM) + {{(32-IN_IDX_W){1'b0}}, in_idx};
                /* verilator lint_off WIDTHEXPAND */
                w_op   = (EXT_W_PORT != 0) ? $signed(ext_w_rdata) : ((W_NBANKS > 1) ? $signed(w_ram_rdata[w_rd_bank_q[k]]) : $signed(w_ram_rdata[k]));
                /* verilator lint_on WIDTHEXPAND */
                g_op   = (P == 1 && EXT_W_PIPE != 0) ? gout_rd_q : gout_mem[idx_o];
                prod_k = w_op * g_op;

                if (SHIFT_R_MAC == 0) begin
                    term_ext = $signed({{(EXT_W - DIN_PROD_W - SHIFT_L_MAC){prod_k[DIN_PROD_W-1]}},
                                        prod_k, {SHIFT_L_MAC{1'b0}}});
                end else begin
                    prod_shifted = prod_k >>> SHIFT_R_MAC;
                    term_ext = {{(EXT_W - DIN_PROD_W){prod_shifted[DIN_PROD_W-1]}}, prod_shifted};
                end

                acc_ext    = {{(EXT_W - ACC_WIDTH){lane_acc[k][ACC_WIDTH-1]}}, lane_acc[k]};
                sum_full   = acc_ext + term_ext;
                in_range_k = (&sum_full[EXT_W-1:ACC_WIDTH-1]) || (~|sum_full[EXT_W-1:ACC_WIDTH-1]);
                sat_k      = ~in_range_k;

                if (sat_k && (SATURATE != 0)) begin
                    lane_acc[k+1] = sum_full[EXT_W-1] ? $signed(MIN_ACC) : $signed(MAX_ACC);
                end else begin
                    lane_acc[k+1] = $signed(sum_full[ACC_WIDTH-1:0]);
                end
                lane_sat[k+1] = lane_sat[k] || sat_k;
            end else begin
                // Inactive tail lane: zero product, zero saturation, zero LFSR consumption
                lane_acc[k+1] = lane_acc[k];
                lane_sat[k+1] = lane_sat[k];
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Input gradient requantization (ACC_WIDTH, ACC_FRAC) -> (GRAD_IN)
    // -------------------------------------------------------------------------
    reg                      gin_req_in_valid;
    wire                     gin_req_in_ready;
    reg  [ACC_WIDTH-1:0]     gin_req_in_data;
    wire                     gin_rng_ready;
    wire                     gin_req_out_valid;
    wire [GRAD_IN_WIDTH-1:0] gin_req_out_data;
    wire                     gin_req_sat_flag;

    generate
        if (SHIFT_R_GIN > 0) begin : gen_gin_round
            ft_stoch_round #(
                .IN_WIDTH(ACC_WIDTH),
                .OUT_WIDTH(GRAD_IN_WIDTH),
                .SHIFT(SHIFT_R_GIN),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_gin_round (
                .clk(clk),
                .rst(rst),
                .in_valid(gin_req_in_valid),
                .in_ready(gin_req_in_ready),
                .in_data(gin_req_in_data),
                .rng_valid(rng_valid && (state == ST_GIN_REQ)),
                .rng_ready(gin_rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(gin_req_out_valid),
                .out_ready(1'b1),
                .out_data(gin_req_out_data),
                .sat_flag(gin_req_sat_flag)
            );
        end else begin : gen_gin_shift_l
            reg                      gin_vq;
            reg [GRAD_IN_WIDTH-1:0]  gin_dq;
            reg                      gin_sq;
            wire signed [GIN_EXT_W-1:0] gin_ext = $signed({{(GIN_EXT_W - ACC_WIDTH - SHIFT_L_GIN){gin_req_in_data[ACC_WIDTH-1]}},
                                                            gin_req_in_data, {SHIFT_L_GIN{1'b0}}});
            wire gin_in_range = (&gin_ext[GIN_EXT_W-1:GRAD_IN_WIDTH-1]) ||
                                (~|gin_ext[GIN_EXT_W-1:GRAD_IN_WIDTH-1]);
            assign gin_rng_ready     = 1'b0;
            assign gin_req_in_ready  = ~gin_vq;
            assign gin_req_out_valid = gin_vq;
            assign gin_req_out_data  = gin_dq;
            assign gin_req_sat_flag  = gin_sq;

            always @(posedge clk) begin
                if (rst) begin
                    gin_vq <= 1'b0;
                    gin_dq <= {GRAD_IN_WIDTH{1'b0}};
                    gin_sq <= 1'b0;
                end else begin
                    gin_vq <= 1'b0;
                    if (gin_req_in_valid && gin_req_in_ready) begin
                        gin_vq <= 1'b1;
                        gin_sq <= ~gin_in_range;
                        if ((~gin_in_range) && (SATURATE != 0)) begin
                            gin_dq <= gin_ext[GIN_EXT_W-1] ? MIN_GIN : MAX_GIN;
                        end else begin
                            gin_dq <= gin_ext[GRAD_IN_WIDTH-1:0];
                        end
                    end
                end
            end
        end
    endgenerate

    assign rng_ready = (state == ST_WG_REQ)  ? wg_rng_ready
                     : ((state == ST_GIN_REQ) ? gin_rng_ready : 1'b0);

    /* verilator lint_off UNUSEDSIGNAL */
    wire _unused_ok = wg_req_in_ready && gin_req_in_ready;
    /* verilator lint_on UNUSEDSIGNAL */

    // -------------------------------------------------------------------------
    // Main control FSM + memory lock + simultaneous write/read error_o
    // -------------------------------------------------------------------------
    wire act_hs_w       = act_valid && act_ready;
    wire gout_hs_w      = grad_out_valid && grad_out_ready;
    wire act_is_last_w  = (state == ST_IDLE)
        ? (IN_DIM == 1)
        : ({{(32-IN_IDX_W){1'b0}}, in_idx} == (IN_DIM - 1));
    wire gout_is_last_w = (state == ST_IDLE)
        ? (last_grad_out || (OUT_DIM == 1))
        : (last_grad_out || ({{(32-OUT_IDX_W){1'b0}}, out_idx} == (OUT_DIM - 1)));
    wire act_fin_w      = act_done_q || (act_hs_w && act_is_last_w);
    wire gout_fin_w     = gout_done_q || (gout_hs_w && gout_is_last_w);

    always @(posedge clk) begin
        if (rst) begin
            state                <= ST_IDLE;
            wg_valid_q           <= 1'b0;
            gin_valid_q          <= 1'b0;
            weight_grad_data     <= {WEIGHT_GRAD_WIDTH{1'b0}};
            grad_in_data         <= {GRAD_IN_WIDTH{1'b0}};
            act_done_q           <= 1'b0;
            gout_done_q          <= 1'b0;
            wg_prefetch_q        <= 1'b0;
            wg_prod_valid_q      <= 1'b0;
            wg_prod_q            <= {DW_PROD_W{1'b0}};
            in_idx               <= {IN_IDX_W{1'b0}};
            out_idx              <= {OUT_IDX_W{1'b0}};
            tile_idx             <= {TILE_IDX_W{1'b0}};
            acc_reg              <= {ACC_WIDTH{1'b0}};
            gin_acc_sat_q        <= 1'b0;
            wg_req_in_valid      <= 1'b0;
            gin_req_in_valid     <= 1'b0;
            gin_req_in_data      <= {ACC_WIDTH{1'b0}};
            weight_grad_sat_flag <= 1'b0;
            grad_in_sat_flag     <= 1'b0;
            sat_flag             <= 1'b0;
            error_o              <= 1'b0;
        end else begin
            wg_req_in_valid  <= 1'b0;
            gin_req_in_valid <= 1'b0;
            error_o          <= 1'b0;

            for (wk_i = 0; wk_i < P; wk_i = wk_i + 1) begin
                if (($unsigned(next_tile_idx) * P + wk_i) < OUT_DIM) begin : blk_bwd_rd_bank
                    /* verilator lint_off UNUSEDSIGNAL */
                    reg [ADDR_WIDTH-1:0] w_next_idx_q;
                    /* verilator lint_on UNUSEDSIGNAL */
                    /* verilator lint_off WIDTHTRUNC */
                    /* verilator lint_off BLKSEQ */
                    w_next_idx_q = ((($unsigned(next_tile_idx) * P) + wk_i) * IN_DIM) + {{(32-IN_IDX_W){1'b0}}, next_in_idx};
                    /* verilator lint_on BLKSEQ */
                    /* verilator lint_on WIDTHTRUNC */
                    w_rd_bank_q[wk_i] <= (W_NBANKS == 1) ? {W_BANK_SEL_W{1'b0}} : w_next_idx_q[W_BANK_SEL_W-1:0];
                end
            end

            // Memory ports: ignored while busy == 1; simultaneous wr & rd asserts error_o
            if (!busy) begin
                if (w_wr_en && w_rd_en) begin
                    error_o <= 1'b1;
                end else if (w_rd_en) begin
                    w_host_bank_q <= (W_NBANKS == 1) ? {W_BANK_SEL_W{1'b0}} : w_rd_addr[W_BANK_SEL_W-1:0];
                end
            end

            case (state)
                ST_IDLE: begin
                    if (act_hs_w || gout_hs_w) begin
                        // Clear sticky saturation flags on first accepted transfer of new pass
                        weight_grad_sat_flag <= 1'b0;
                        grad_in_sat_flag     <= 1'b0;
                        sat_flag             <= 1'b0;

                        if (act_hs_w) begin
                            if (IN_DIM == 1) begin
                                act_done_q <= 1'b1;
                            end else begin
                                in_idx     <= {{(IN_IDX_W-1){1'b0}}, 1'b1};
                                act_done_q <= 1'b0;
                            end
                        end
                        if (gout_hs_w) begin
                            gout_mem[0] <= $signed(grad_out_data);
                            if (last_grad_out || (OUT_DIM == 1)) begin
                                gout_done_q <= 1'b1;
                            end else begin
                                out_idx     <= {{(OUT_IDX_W-1){1'b0}}, 1'b1};
                                gout_done_q <= 1'b0;
                            end
                        end

                        if (act_fin_w && gout_fin_w) begin
                            in_idx          <= {IN_IDX_W{1'b0}};
                            out_idx         <= {OUT_IDX_W{1'b0}};
                            wg_prefetch_q   <= 1'b1;
                            state           <= ST_WG_REQ;
                        end else begin
                            state <= ST_LOAD;
                        end
                    end
                end

                ST_LOAD: begin
                    if (act_hs_w) begin
                        if ({{(32-IN_IDX_W){1'b0}}, in_idx} == (IN_DIM - 1)) begin
                            act_done_q <= 1'b1;
                        end else begin
                            in_idx <= in_idx + {{(IN_IDX_W-1){1'b0}}, 1'b1};
                        end
                    end

                    if (gout_hs_w) begin
                        gout_mem[out_idx] <= $signed(grad_out_data);
                        if (last_grad_out || ({{(32-OUT_IDX_W){1'b0}}, out_idx} == (OUT_DIM - 1))) begin
                            gout_done_q <= 1'b1;
                        end else begin
                            out_idx <= out_idx + {{(OUT_IDX_W-1){1'b0}}, 1'b1};
                        end
                    end

                    if (act_fin_w && gout_fin_w) begin
                        in_idx          <= {IN_IDX_W{1'b0}};
                        out_idx         <= {OUT_IDX_W{1'b0}};
                        wg_prefetch_q   <= 1'b1;
                        state           <= ST_WG_REQ;
                    end
                end

                ST_WG_REQ: begin
                    if (wg_prefetch_q) begin
                        wg_prefetch_q   <= 1'b0;
                        wg_prod_valid_q <= 1'b1;
                    end else if (wg_prod_valid_q) begin
                        wg_prod_valid_q <= 1'b0;
                        wg_prod_q       <= wg_prod_s;
                        wg_req_in_valid <= 1'b1;
                    end else if (wg_req_out_valid) begin
                        wg_valid_q           <= 1'b1;
                        weight_grad_data     <= wg_req_out_data;
                        weight_grad_sat_flag <= weight_grad_sat_flag || wg_req_sat_flag;
                        sat_flag             <= sat_flag || wg_req_sat_flag;
                        state                <= ST_WG_OUT;
                    end
                end

                ST_WG_OUT: begin
                    if (wg_valid_q && weight_grad_ready) begin
                        wg_valid_q <= 1'b0;
                        if ({{(32-IN_IDX_W){1'b0}}, in_idx} == (IN_DIM - 1)) begin
                            in_idx <= {IN_IDX_W{1'b0}};
                            if ({{(32-OUT_IDX_W){1'b0}}, out_idx} == (OUT_DIM - 1)) begin
                                // Stage 1 complete and final weight_grad accepted -> Stage 2
                                tile_idx      <= {TILE_IDX_W{1'b0}};
                                tile_base_q   <= {ADDR_WIDTH{1'b0}};
                                acc_reg       <= {ACC_WIDTH{1'b0}};
                                gin_acc_sat_q <= 1'b0;
                                ext_pipe_wait <= (EXT_W_PIPE != 0);
                                state         <= ST_GIN_MAC;
                            end else begin
                                out_idx         <= out_idx + {{(OUT_IDX_W-1){1'b0}}, 1'b1};
                                wg_prefetch_q   <= 1'b1;
                                state           <= ST_WG_REQ;
                            end
                        end else begin
                            in_idx          <= in_idx + {{(IN_IDX_W-1){1'b0}}, 1'b1};
                            wg_prefetch_q   <= 1'b1;
                            state           <= ST_WG_REQ;
                        end
                    end
                end

                ST_GIN_MAC: begin
                    /* verilator lint_off WIDTHEXPAND */
                    if (P == 1 && EXT_W_PIPE != 0) gout_rd_q <= gout_mem[next_tile_idx];
                    /* verilator lint_on WIDTHEXPAND */
                    if (ext_pipe_wait) begin
                        ext_pipe_wait <= 1'b0;
                    end else begin
                        acc_reg       <= lane_acc[P];
                        gin_acc_sat_q <= lane_sat[P];
                        if ({{(32-TILE_IDX_W){1'b0}}, tile_idx} == (NUM_TILES - 1)) begin
                            gin_req_in_valid <= 1'b1;
                            gin_req_in_data  <= lane_acc[P];
                            grad_in_sat_flag <= grad_in_sat_flag || lane_sat[P];
                            sat_flag         <= sat_flag || lane_sat[P];
                            state            <= ST_GIN_REQ;
                        end else begin
                            tile_idx      <= tile_idx + {{(TILE_IDX_W-1){1'b0}}, 1'b1};
                            tile_base_q   <= tile_base_q + IN_DIM[ADDR_WIDTH-1:0];
                            ext_pipe_wait <= (EXT_W_PIPE != 0);
                        end
                    end
                end

                ST_GIN_REQ: begin
                    if (gin_req_out_valid) begin
                        gin_valid_q      <= 1'b1;
                        grad_in_data     <= gin_req_out_data;
                        grad_in_sat_flag <= grad_in_sat_flag || gin_req_sat_flag;
                        sat_flag         <= sat_flag || gin_req_sat_flag;
                        state            <= ST_GIN_OUT;
                    end
                end

                ST_GIN_OUT: begin
                    if (gin_valid_q && grad_in_ready) begin
                        gin_valid_q <= 1'b0;
                        if ({{(32-IN_IDX_W){1'b0}}, in_idx} == (IN_DIM - 1)) begin
                            act_done_q  <= 1'b0;
                            gout_done_q <= 1'b0;
                            state       <= ST_IDLE;
                        end else begin
                            in_idx        <= in_idx + {{(IN_IDX_W-1){1'b0}}, 1'b1};
                            tile_idx      <= {TILE_IDX_W{1'b0}};
                            acc_reg       <= {ACC_WIDTH{1'b0}};
                            gin_acc_sat_q <= 1'b0;
                            state         <= ST_GIN_MAC;
                        end
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
