// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized P-lane signed fixed-point dense forward layer: y = W * x (+ b).
//
// Weight memory layout:
//   Row-major W[output][input], address = output_index * IN_DIM + input_index.
//
// P-lane scheduling & reduction order:
//   For each output neuron o = 0 .. OUT_DIM-1, inputs are processed in tiles
//   t = 0 .. ceil(IN_DIM / P)-1. Within each tile, lanes k = 0 .. P-1 compute
//   products in parallel and reduce into the accumulator in strict ascending
//   lane order k = 0 -> 1 -> ... -> P-1 with per-step saturate_or_wrap.
//   Inactive tail lanes (t*P + k >= IN_DIM) contribute 0 and do not affect
//   saturation or LFSR state.

`include "ft_pkg.vh"

module ft_dense_fwd #(
    parameter IN_DIM       = 4,
    parameter OUT_DIM      = 4,
    parameter P            = 1,
    parameter ACT_WIDTH    = 16,
    parameter ACT_FRAC     = 10,
    parameter WEIGHT_WIDTH = 16,
    parameter WEIGHT_FRAC  = 10,
    parameter ACC_WIDTH    = 38,
    parameter ACC_FRAC     = 20,
    parameter USE_BIAS     = 1,
    parameter ROUND_MODE   = 1,
    parameter SATURATE     = 1,
    parameter LFSR_WIDTH   = 16,
    parameter MEMORY_BANK_COUNT = 8,
    parameter MEMORY_BANK_DEPTH = 16384,
    /* verilator lint_off UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDPARAM */
    parameter MEMORY_BANK_WIDTH = WEIGHT_WIDTH,
    parameter EXT_W_PIPE        = 0,
    parameter EXT_W_PORT        = 0
    /* verilator lint_on UNUSEDPARAM */
) (
    input  wire                                                        clk,
    input  wire                                                        rst,

    // Activation input stream (IN_DIM beats per forward pass; ReLU is external)
    input  wire                                                        act_valid,
    output wire                                                        act_ready,
    input  wire [ACT_WIDTH-1:0]                                        act_data,

    // Bias / control
    input  wire                                                        clear_acc,
    input  wire                                                        last_act,

    // Weight memory write + 1-cycle registered readback (ignored when busy == 1)
    input  wire                                                        w_wr_en,
    input  wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   w_wr_addr,
    input  wire [WEIGHT_WIDTH-1:0]                                     w_wr_data,
    input  wire                                                        w_rd_en,
    input  wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   w_rd_addr,
    output reg  [WEIGHT_WIDTH-1:0]                                     w_rd_data,

    // Optional external synchronous-read weight port (when EXT_W_PORT == 1)
    output wire                                                        ext_w_re,
    output wire [((IN_DIM*OUT_DIM<=1)?1:$clog2(IN_DIM*OUT_DIM))-1:0]   ext_w_raddr,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [WEIGHT_WIDTH-1:0]                                     ext_w_rdata,
    /* verilator lint_on UNUSEDSIGNAL */

    // Bias memory write (ignored when busy == 1 or USE_BIAS == 0)
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                                                        b_wr_en,
    input  wire [((OUT_DIM<=1)?1:$clog2(OUT_DIM))-1:0]                 b_wr_addr,
    input  wire [WEIGHT_WIDTH-1:0]                                     b_wr_data,
    /* verilator lint_on UNUSEDSIGNAL */

    // LFSR RNG handshake (used for stochastic output requantization when ACC_FRAC > ACT_FRAC)
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                                                        rng_valid,
    output wire                                                        rng_ready,
    input  wire [LFSR_WIDTH-1:0]                                       lfsr_val,
    /* verilator lint_on UNUSEDSIGNAL */

    // Status
    output wire                                                        busy,

    // Result stream (OUT_DIM beats in ascending output_index order)
    output wire                                                        out_valid,
    input  wire                                                        out_ready,
    output reg  [ACT_WIDTH-1:0]                                        out_data,
    output reg                                                         sat_flag
);

    localparam integer DEPTH_W      = IN_DIM * OUT_DIM;
    localparam integer ADDR_WIDTH   = (DEPTH_W <= 1) ? 1 : $clog2(DEPTH_W);
    localparam integer B_ADDR_WIDTH = (OUT_DIM <= 1) ? 1 : $clog2(OUT_DIM);
    localparam integer IN_IDX_W     = (IN_DIM <= 1)  ? 1 : $clog2(IN_DIM);
    localparam integer NUM_TILES    = (IN_DIM + P - 1) / P;
    localparam integer TILE_IDX_W   = (NUM_TILES <= 1) ? 1 : $clog2(NUM_TILES);

    localparam integer PROD_W       = ACT_WIDTH + WEIGHT_WIDTH;
    localparam integer PROD_F       = ACT_FRAC + WEIGHT_FRAC;
    localparam integer SHIFT_L_MAC  = (ACC_FRAC > PROD_F) ? (ACC_FRAC - PROD_F) : 0;
    localparam integer SHIFT_R_MAC  = (PROD_F > ACC_FRAC) ? (PROD_F - ACC_FRAC) : 0;
    localparam integer SHIFT_L_BIAS = (ACC_FRAC > WEIGHT_FRAC) ? (ACC_FRAC - WEIGHT_FRAC) : 0;
    localparam integer SHIFT_R_BIAS = (WEIGHT_FRAC > ACC_FRAC) ? (WEIGHT_FRAC - ACC_FRAC) : 0;
    localparam integer SHIFT_L_OUT  = (ACT_FRAC > ACC_FRAC) ? (ACT_FRAC - ACC_FRAC) : 0;
    localparam integer SHIFT_R_OUT  = (ACC_FRAC > ACT_FRAC) ? (ACC_FRAC - ACT_FRAC) : 0;

    localparam integer SUM_W        = PROD_W + SHIFT_L_MAC + 2;
    localparam integer EXT_W        = (SUM_W > ACC_WIDTH + 2) ? SUM_W : (ACC_WIDTH + 2);
    localparam integer BIAS_RAW_EXT = WEIGHT_WIDTH + SHIFT_L_BIAS;
    localparam integer BIAS_EXT_W   = ((BIAS_RAW_EXT > ACC_WIDTH) ? BIAS_RAW_EXT : ACC_WIDTH) + 2;
    localparam integer OUT_EXT_W    = ACC_WIDTH + SHIFT_L_OUT + 2;

    localparam [ACC_WIDTH-1:0] MAX_ACC = {1'b0, {(ACC_WIDTH-1){1'b1}}};
    localparam [ACC_WIDTH-1:0] MIN_ACC = {1'b1, {(ACC_WIDTH-1){1'b0}}};
    localparam [ACT_WIDTH-1:0] MAX_ACT = {1'b0, {(ACT_WIDTH-1){1'b1}}};
    localparam [ACT_WIDTH-1:0] MIN_ACT = {1'b1, {(ACT_WIDTH-1){1'b0}}};

    localparam [2:0] ST_IDLE = 3'd0;
    localparam [2:0] ST_LOAD = 3'd1;
    localparam [2:0] ST_MAC  = 3'd2;
    localparam [2:0] ST_PIPE = 3'd5;
    localparam [2:0] ST_REQ  = 3'd3;
    localparam [2:0] ST_OUT  = 3'd4;

    reg [2:0] state;
    reg       out_valid_q;
    reg       pass_clear_q;
    reg       mac_prefetch_q;
    reg       ext_pipe_wait;
    reg signed [ACC_WIDTH-1:0] acc_pipe_reg;
    reg                        sat_pipe_reg;
    reg [IN_IDX_W-1:0]     in_cnt;
    reg [B_ADDR_WIDTH-1:0] out_idx;
    reg [TILE_IDX_W-1:0]   tile_idx;

    localparam integer W_NBANKS     = (DEPTH_W > MEMORY_BANK_DEPTH || P > 1) ? MEMORY_BANK_COUNT : 1;
    localparam integer W_BANK_DEPTH = (W_NBANKS > 1) ? ((DEPTH_W + W_NBANKS - 1) / W_NBANKS) : DEPTH_W;
    localparam integer W_BADDR_W    = (W_BANK_DEPTH <= 1) ? 1 : $clog2(W_BANK_DEPTH);
    localparam integer W_BANK_SEL_W = (W_NBANKS <= 1) ? 1 : $clog2(W_NBANKS);

    wire                  act_ram_we    = ((state == ST_IDLE) || (state == ST_LOAD)) && act_valid && act_ready;
    wire [IN_IDX_W-1:0]   act_ram_waddr = (state == ST_IDLE) ? {IN_IDX_W{1'b0}} : in_cnt;
    reg  [P-1:0]          act_ram_re;
    reg  [IN_IDX_W-1:0]   act_ram_raddr [0:P-1];
    wire [ACT_WIDTH-1:0]  act_ram_rdata [0:P-1];

    genvar ga;
    generate
        for (ga = 0; ga < P; ga = ga + 1) begin : gen_act_ram
            ft_sync_ram #(
                .DATA_WIDTH (ACT_WIDTH),
                .DEPTH      (IN_DIM),
                .ADDR_WIDTH (IN_IDX_W)
            ) u_act_ram (
                .clk     (clk),
                .we      (act_ram_we),
                .wr_addr (act_ram_waddr),
                .wr_data (act_data),
                .re      (act_ram_re[ga]),
                .rd_addr (act_ram_raddr[ga]),
                .rd_data (act_ram_rdata[ga])
            );
        end
    endgenerate
    reg signed [WEIGHT_WIDTH-1:0] b_mem    [0:OUT_DIM-1];
    reg signed [ACC_WIDTH-1:0]    acc_mem  [0:OUT_DIM-1];
    reg                           sat_mem  [0:OUT_DIM-1];

    /* verilator lint_off UNUSEDSIGNAL */
    reg  [W_NBANKS-1:0]           w_bank_we;
    reg  [W_BADDR_W-1:0]          w_bank_waddr;
    reg  [W_NBANKS-1:0]           w_bank_re;
    reg  [W_BADDR_W-1:0]          w_bank_raddr [0:W_NBANKS-1];
    /* verilator lint_on UNUSEDSIGNAL */
    wire [WEIGHT_WIDTH-1:0]       w_bank_rdata [0:W_NBANKS-1];
    reg  [W_BANK_SEL_W-1:0]       w_rd_bank_q  [0:P-1];
    reg  [W_BANK_SEL_W-1:0]       w_host_bank_q;

    genvar gb;
    generate
        if (EXT_W_PORT == 0) begin : gen_local_w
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
                    .re      (w_bank_re[gb]),
                    .rd_addr (w_bank_raddr[gb]),
                    .rd_data (w_bank_rdata[gb])
                );
            end
        end else begin : gen_ext_w
            for (gb = 0; gb < W_NBANKS; gb = gb + 1) begin : gen_w_tie
                assign w_bank_rdata[gb] = {WEIGHT_WIDTH{1'b0}};
            end
        end
    endgenerate

    assign ext_w_re    = (EXT_W_PORT != 0) ? ((|w_bank_re) && (state == ST_MAC || state == ST_OUT)) : 1'b0;
    assign ext_w_raddr = (EXT_W_PORT != 0) ? w_next_idx : {ADDR_WIDTH{1'b0}};

    // Synchronous-read banked weight memory control
    integer wb_i, wk_i;
    reg [ADDR_WIDTH-1:0] w_next_idx;
    reg [B_ADDR_WIDTH-1:0] next_out_idx;
    reg [ADDR_WIDTH-1:0]   out_base_q;
    reg [ADDR_WIDTH-1:0]   next_out_base;
    reg [TILE_IDX_W-1:0]   next_tile_idx;

    always @(*) begin
        w_bank_we     = {W_NBANKS{1'b0}};
        w_bank_waddr  = {W_BADDR_W{1'b0}};
        w_bank_re     = {W_NBANKS{1'b0}};
        next_out_idx  = {B_ADDR_WIDTH{1'b0}};
        next_out_base = {ADDR_WIDTH{1'b0}};
        next_tile_idx = {TILE_IDX_W{1'b0}};
        w_next_idx    = {ADDR_WIDTH{1'b0}};
        for (wb_i = 0; wb_i < W_NBANKS; wb_i = wb_i + 1) begin
            w_bank_raddr[wb_i] = {W_BADDR_W{1'b0}};
        end
        act_ram_re = {P{1'b0}};
        for (wk_i = 0; wk_i < P; wk_i = wk_i + 1) begin
            act_ram_raddr[wk_i] = {IN_IDX_W{1'b0}};
        end

        if (!busy && w_wr_en) begin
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
                w_bank_re[0]    = 1'b1;
                w_bank_raddr[0] = w_rd_addr[W_BADDR_W-1:0];
            end else begin
                /* verilator lint_off SELRANGE */
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_bank_re[w_rd_addr[W_BANK_SEL_W-1:0]]    = 1'b1;
                w_bank_raddr[w_rd_addr[W_BANK_SEL_W-1:0]] = w_rd_addr[ADDR_WIDTH-1:W_BANK_SEL_W];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
                /* verilator lint_on SELRANGE */
            end
        end else begin
            next_out_idx  = out_idx;
            next_out_base = out_base_q;
            next_tile_idx = tile_idx;
            if (state == ST_IDLE || state == ST_LOAD) begin
                next_out_idx  = {B_ADDR_WIDTH{1'b0}};
                next_out_base = {ADDR_WIDTH{1'b0}};
                next_tile_idx = {TILE_IDX_W{1'b0}};
            end else if (state == ST_OUT) begin
                next_out_idx  = out_idx + {{(B_ADDR_WIDTH-1){1'b0}}, 1'b1};
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                next_out_base = out_base_q + IN_DIM;
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
                next_tile_idx = {TILE_IDX_W{1'b0}};
            end else if (state == ST_MAC) begin
                next_tile_idx = (mac_prefetch_q || ext_pipe_wait) ? tile_idx : (tile_idx + {{(TILE_IDX_W-1){1'b0}}, 1'b1});
            end
            for (wk_i = 0; wk_i < P; wk_i = wk_i + 1) begin
                if (($unsigned(next_tile_idx) * P + wk_i) < IN_DIM) begin
                    /* verilator lint_off WIDTHTRUNC */
                    act_ram_re[wk_i]    = 1'b1;
                    act_ram_raddr[wk_i] = ($unsigned(next_tile_idx) * P) + wk_i;
                    /* verilator lint_off WIDTHEXPAND */
                    w_next_idx = next_out_base + ($unsigned(next_tile_idx) * P) + wk_i;
                    /* verilator lint_on WIDTHEXPAND */
                    /* verilator lint_on WIDTHTRUNC */
                    if (W_NBANKS == 1) begin
                        w_bank_re[0]    = 1'b1;
                        w_bank_raddr[0] = w_next_idx[W_BADDR_W-1:0];
                    end else begin
                        /* verilator lint_off SELRANGE */
                        /* verilator lint_off WIDTHTRUNC */
                        /* verilator lint_off WIDTHEXPAND */
                        w_bank_re[w_next_idx[W_BANK_SEL_W-1:0]]    = 1'b1;
                        w_bank_raddr[w_next_idx[W_BANK_SEL_W-1:0]] = w_next_idx[ADDR_WIDTH-1:W_BANK_SEL_W];
                        /* verilator lint_on WIDTHEXPAND */
                        /* verilator lint_on WIDTHTRUNC */
                        /* verilator lint_on SELRANGE */
                    end
                end
            end
        end
    end

    always @(*) begin
        w_rd_data = (W_NBANKS == 1) ? w_bank_rdata[0] : w_bank_rdata[w_host_bank_q];
    end

    reg signed [ACC_WIDTH-1:0] acc_reg;
    reg                        sat_sticky;

    assign busy      = (state != ST_IDLE);
    assign out_valid = out_valid_q;
    assign act_ready = (state == ST_IDLE) || (state == ST_LOAD);

    // -------------------------------------------------------------------------
    // Bias alignment to (ACC_WIDTH, ACC_FRAC) for neuron out_idx
    // -------------------------------------------------------------------------
    wire signed [WEIGHT_WIDTH-1:0] cur_bias_raw;
    reg  signed [ACC_WIDTH-1:0]    cur_bias_aligned;
    reg                            cur_bias_sat;

    assign cur_bias_raw = (USE_BIAS != 0) ? b_mem[out_idx] : {WEIGHT_WIDTH{1'b0}};

    always @(*) begin : proc_bias_align
        reg signed [BIAS_EXT_W-1:0] b_ext;
        reg signed [WEIGHT_WIDTH-1:0] b_q;
        reg b_in_range;
        b_ext            = {BIAS_EXT_W{1'b0}};
        b_q              = {WEIGHT_WIDTH{1'b0}};
        b_in_range       = 1'b1;
        cur_bias_aligned = {ACC_WIDTH{1'b0}};
        cur_bias_sat     = 1'b0;
        if (USE_BIAS != 0) begin
            if (SHIFT_R_BIAS == 0) begin
                b_ext = $signed({{(BIAS_EXT_W - WEIGHT_WIDTH - SHIFT_L_BIAS){cur_bias_raw[WEIGHT_WIDTH-1]}},
                                 cur_bias_raw, {SHIFT_L_BIAS{1'b0}}});
            end else begin
                b_q   = cur_bias_raw >>> SHIFT_R_BIAS;
                b_ext = {{(BIAS_EXT_W - WEIGHT_WIDTH){b_q[WEIGHT_WIDTH-1]}}, b_q};
            end
            b_in_range = (&b_ext[BIAS_EXT_W-1:ACC_WIDTH-1]) || (~|b_ext[BIAS_EXT_W-1:ACC_WIDTH-1]);
            cur_bias_sat = ~b_in_range;
            if ((~b_in_range) && (SATURATE != 0)) begin
                cur_bias_aligned = b_ext[BIAS_EXT_W-1] ? $signed(MIN_ACC) : $signed(MAX_ACC);
            end else begin
                cur_bias_aligned = $signed(b_ext[ACC_WIDTH-1:0]);
            end
        end
    end

    // -------------------------------------------------------------------------
    // P-lane combinational multiply + strict ascending lane reduction
    // -------------------------------------------------------------------------
    wire signed [ACC_WIDTH-1:0] base_acc;
    wire                        base_sat;
    reg  signed [ACC_WIDTH-1:0] lane_acc [0:P];
    reg                         lane_sat [0:P];

    assign base_acc = (tile_idx == {TILE_IDX_W{1'b0}})
        ? (pass_clear_q ? cur_bias_aligned : acc_mem[out_idx])
        : acc_reg;
    assign base_sat = (tile_idx == {TILE_IDX_W{1'b0}})
        ? (pass_clear_q ? cur_bias_sat : sat_mem[out_idx])
        : sat_sticky;

    always @(*) begin : proc_p_lanes
        integer k;
        integer idx_a;
        /* verilator lint_off UNUSEDSIGNAL */
        integer idx_w;
        /* verilator lint_on UNUSEDSIGNAL */
        reg signed [ACT_WIDTH-1:0]    a_op;
        reg signed [WEIGHT_WIDTH-1:0] w_op;
        reg signed [PROD_W-1:0]       prod_k;
        reg signed [PROD_W-1:0]       prod_shifted;
        reg signed [EXT_W-1:0]        term_ext;
        reg signed [EXT_W-1:0]        acc_ext;
        reg signed [EXT_W-1:0]        sum_full;
        reg                           in_range_k;
        reg                           sat_k;

        idx_w        = 0;
        a_op         = {ACT_WIDTH{1'b0}};
        w_op         = {WEIGHT_WIDTH{1'b0}};
        prod_k       = {PROD_W{1'b0}};
        prod_shifted = {PROD_W{1'b0}};
        term_ext     = {EXT_W{1'b0}};
        acc_ext      = {EXT_W{1'b0}};
        sum_full     = {EXT_W{1'b0}};
        in_range_k   = 1'b1;
        sat_k        = 1'b0;

        lane_acc[0] = base_acc;
        lane_sat[0] = base_sat;

        for (k = 0; k < P; k = k + 1) begin
            idx_a = ($unsigned(tile_idx) * P) + k;
            if (idx_a < IN_DIM) begin
                idx_w = ($unsigned(out_idx) * IN_DIM) + idx_a;
                a_op  = $signed(act_ram_rdata[k]);
                w_op  = (EXT_W_PORT != 0) ? $signed(ext_w_rdata) : $signed(w_bank_rdata[w_rd_bank_q[k]]);
                prod_k = a_op * w_op;

                if (SHIFT_R_MAC == 0) begin
                    term_ext = $signed({{(EXT_W - PROD_W - SHIFT_L_MAC){prod_k[PROD_W-1]}},
                                        prod_k, {SHIFT_L_MAC{1'b0}}});
                end else begin
                    prod_shifted = prod_k >>> SHIFT_R_MAC;
                    term_ext = {{(EXT_W - PROD_W){prod_shifted[PROD_W-1]}}, prod_shifted};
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
                // Inactive tail lane: zero product, zero saturation impact
                lane_acc[k+1] = lane_acc[k];
                lane_sat[k+1] = lane_sat[k];
            end
        end
    end

    // -------------------------------------------------------------------------
    // Output requantization: (ACC_WIDTH, ACC_FRAC) -> (ACT_WIDTH, ACT_FRAC)
    // -------------------------------------------------------------------------
    reg                         req_in_valid;
    wire                        req_in_ready;
    reg  [ACC_WIDTH-1:0]        req_in_data;
    wire                        req_out_valid;
    wire [ACT_WIDTH-1:0]        req_out_data;
    wire                        req_sat_flag;

    generate
        if (SHIFT_R_OUT > 0) begin : gen_out_round
            ft_stoch_round #(
                .IN_WIDTH(ACC_WIDTH),
                .OUT_WIDTH(ACT_WIDTH),
                .SHIFT(SHIFT_R_OUT),
                .ROUND_MODE(ROUND_MODE),
                .SATURATE(SATURATE),
                .LFSR_WIDTH(LFSR_WIDTH)
            ) u_out_round (
                .clk(clk),
                .rst(rst),
                .in_valid(req_in_valid),
                .in_ready(req_in_ready),
                .in_data(req_in_data),
                .rng_valid(rng_valid),
                .rng_ready(rng_ready),
                .lfsr_val(lfsr_val),
                .out_valid(req_out_valid),
                .out_ready(1'b1),
                .out_data(req_out_data),
                .sat_flag(req_sat_flag)
            );
        end else begin : gen_out_shift_l
            reg                  req_valid_q;
            reg [ACT_WIDTH-1:0]  req_data_q;
            reg                  req_sat_q;
            wire signed [OUT_EXT_W-1:0] out_shifted;
            wire                        out_in_range;

            assign rng_ready     = 1'b0;
            assign req_in_ready  = ~req_valid_q;
            assign req_out_valid = req_valid_q;
            assign req_out_data  = req_data_q;
            assign req_sat_flag  = req_sat_q;

            assign out_shifted = $signed({{(OUT_EXT_W - ACC_WIDTH - SHIFT_L_OUT){req_in_data[ACC_WIDTH-1]}},
                                          req_in_data, {SHIFT_L_OUT{1'b0}}});
            assign out_in_range = (&out_shifted[OUT_EXT_W-1:ACT_WIDTH-1]) ||
                                  (~|out_shifted[OUT_EXT_W-1:ACT_WIDTH-1]);

            always @(posedge clk) begin
                if (rst) begin
                    req_valid_q <= 1'b0;
                    req_data_q  <= {ACT_WIDTH{1'b0}};
                    req_sat_q   <= 1'b0;
                end else begin
                    req_valid_q <= 1'b0;
                    if (req_in_valid && req_in_ready) begin
                        req_valid_q <= 1'b1;
                        req_sat_q   <= ~out_in_range;
                        if ((~out_in_range) && (SATURATE != 0)) begin
                            req_data_q <= out_shifted[OUT_EXT_W-1] ? MIN_ACT : MAX_ACT;
                        end else begin
                            req_data_q <= out_shifted[ACT_WIDTH-1:0];
                        end
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Main control FSM + synchronous weight/bias memory ports
    // -------------------------------------------------------------------------
    integer init_i;

    always @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            out_valid_q  <= 1'b0;
            out_data     <= {ACT_WIDTH{1'b0}};
            sat_flag     <= 1'b0;
            pass_clear_q     <= 1'b0;
            mac_prefetch_q   <= 1'b0;
            ext_pipe_wait    <= 1'b0;
            acc_pipe_reg     <= {ACC_WIDTH{1'b0}};
            sat_pipe_reg     <= 1'b0;
            in_cnt       <= {IN_IDX_W{1'b0}};
            out_idx      <= {B_ADDR_WIDTH{1'b0}};
            out_base_q   <= {ADDR_WIDTH{1'b0}};
            tile_idx     <= {TILE_IDX_W{1'b0}};
            acc_reg      <= {ACC_WIDTH{1'b0}};
            sat_sticky   <= 1'b0;
            req_in_valid <= 1'b0;
            req_in_data  <= {ACC_WIDTH{1'b0}};
            for (init_i = 0; init_i < OUT_DIM; init_i = init_i + 1) begin
                acc_mem[init_i] <= {ACC_WIDTH{1'b0}};
                sat_mem[init_i] <= 1'b0;
            end
        end else begin
            req_in_valid <= 1'b0;

            // Track bank select for 1-cycle synchronous read
            for (wk_i = 0; wk_i < P; wk_i = wk_i + 1) begin
                if (($unsigned(next_tile_idx) * P + wk_i) < IN_DIM) begin : blk_rd_bank
                    /* verilator lint_off UNUSEDSIGNAL */
                    reg [ADDR_WIDTH-1:0] w_next_idx_q;
                    /* verilator lint_on UNUSEDSIGNAL */
                    /* verilator lint_off WIDTHTRUNC */
                    /* verilator lint_off BLKSEQ */
                    w_next_idx_q = ($unsigned(next_out_idx) * IN_DIM) + ($unsigned(next_tile_idx) * P) + wk_i;
                    /* verilator lint_on BLKSEQ */
                    /* verilator lint_on WIDTHTRUNC */
                    w_rd_bank_q[wk_i] <= (W_NBANKS == 1) ? {W_BANK_SEL_W{1'b0}} : w_next_idx_q[W_BANK_SEL_W-1:0];
                end
            end

            // Host weight/bias writes and 1-cycle registered readback only when !busy
            if (!busy) begin
                if (w_rd_en && !w_wr_en) begin
                    w_host_bank_q <= (W_NBANKS == 1) ? {W_BANK_SEL_W{1'b0}} : w_rd_addr[W_BANK_SEL_W-1:0];
                end
                if (b_wr_en && (USE_BIAS != 0)) begin
                    b_mem[b_wr_addr] <= $signed(b_wr_data);
                end
            end

            case (state)
                ST_IDLE: begin
                    if (act_valid && act_ready) begin
                        pass_clear_q <= clear_acc;
                        out_idx      <= {B_ADDR_WIDTH{1'b0}};
                        out_base_q   <= {ADDR_WIDTH{1'b0}};
            out_base_q   <= {ADDR_WIDTH{1'b0}};
                        tile_idx     <= {TILE_IDX_W{1'b0}};
                        if (last_act || (IN_DIM == 1)) begin
                            mac_prefetch_q <= 1'b1;
                            state <= ST_MAC;
                        end else begin
                            in_cnt <= {{(IN_IDX_W-1){1'b0}}, 1'b1};
                            state  <= ST_LOAD;
                        end
                    end
                end

                ST_LOAD: begin
                    if (act_valid && act_ready) begin
                        if (last_act || ({{(32-IN_IDX_W){1'b0}}, in_cnt} == (IN_DIM - 1))) begin
                            out_idx        <= {B_ADDR_WIDTH{1'b0}};
                            out_base_q     <= {ADDR_WIDTH{1'b0}};
                            tile_idx       <= {TILE_IDX_W{1'b0}};
                            mac_prefetch_q <= 1'b1;
                            state          <= ST_MAC;
                        end else begin
                            in_cnt <= in_cnt + {{(IN_IDX_W-1){1'b0}}, 1'b1};
                        end
                    end
                end

                ST_MAC: begin
                    if (mac_prefetch_q) begin
                        mac_prefetch_q   <= 1'b0;
            ext_pipe_wait    <= 1'b0;
            acc_pipe_reg     <= {ACC_WIDTH{1'b0}};
            sat_pipe_reg     <= 1'b0;
                        ext_pipe_wait    <= (EXT_W_PIPE != 0);
                    end else if (ext_pipe_wait) begin
                        ext_pipe_wait    <= 1'b0;
                    end else begin
                        acc_reg    <= lane_acc[P];
                        sat_sticky <= lane_sat[P];
                        if ({{(32-TILE_IDX_W){1'b0}}, tile_idx} == (NUM_TILES - 1)) begin
                            acc_pipe_reg <= lane_acc[P];
                            sat_pipe_reg <= lane_sat[P];
                            state        <= ST_PIPE;
                        end else begin
                            tile_idx      <= tile_idx + {{(TILE_IDX_W-1){1'b0}}, 1'b1};
                            ext_pipe_wait <= (EXT_W_PIPE != 0);
                        end
                    end
                end

                ST_PIPE: begin
                    if (req_in_ready) begin
                        acc_mem[out_idx] <= acc_pipe_reg;
                        sat_mem[out_idx] <= sat_pipe_reg;
                        req_in_valid     <= 1'b1;
                        req_in_data      <= acc_pipe_reg;
                        state            <= ST_REQ;
                    end
                end

                ST_REQ: begin
                    if (req_out_valid) begin
                        out_valid_q <= 1'b1;
                        out_data    <= req_out_data;
                        sat_flag    <= sat_sticky || req_sat_flag;
                        state       <= ST_OUT;
                    end
                end

                ST_OUT: begin
                    if (out_valid_q && out_ready) begin
                        out_valid_q <= 1'b0;
                        if ({{(32-B_ADDR_WIDTH){1'b0}}, out_idx} == (OUT_DIM - 1)) begin
                            state <= ST_IDLE;
                        end else begin
                            out_idx    <= out_idx + {{(B_ADDR_WIDTH-1){1'b0}}, 1'b1};
                            /* verilator lint_off WIDTHTRUNC */
                            /* verilator lint_off WIDTHEXPAND */
                            out_base_q <= out_base_q + IN_DIM;
                            /* verilator lint_on WIDTHEXPAND */
                            /* verilator lint_on WIDTHTRUNC */
                            tile_idx      <= {TILE_IDX_W{1'b0}};
                            ext_pipe_wait <= (EXT_W_PIPE != 0);
                            state         <= ST_MAC;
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
