// SPDX-License-Identifier: CERN-OHL-P-2.0
// Top-level fixed-point continual-learning MLP trainer integrating the 15 verified modules.
//
// Supported topologies: NUM_LAYERS in {1, 2}.
// Memory maps (contiguous, locked while busy == 1):
//   Weights: W0[o][i] at o*IN_DIM + i (size OUT0*IN_DIM);
//            W1[o][i] at OUT0*IN_DIM + o*HIDDEN_DIM + i (NUM_LAYERS==2).
//   Biases:  b0[o] at o (size OUT0); b1[o] at OUT0 + o (NUM_LAYERS==2).
//   (Ignored when USE_BIAS == 0.)

`include "ft_pkg.vh"

module ft_mlp_trainer #(
    parameter NUM_LAYERS      = 2,
    parameter IN_DIM          = 4,
    parameter HIDDEN_DIM      = 4,
    parameter OUT_DIM         = 3,
    parameter P               = 1,
    parameter BATCH_SIZE      = 1,

    parameter ACT_WIDTH       = 16,
    parameter ACT_FRAC        = 10,
    parameter WEIGHT_WIDTH    = 16,
    parameter WEIGHT_FRAC     = 10,
    parameter GRAD_WIDTH      = 16,
    parameter GRAD_FRAC       = 12,
    parameter ACC_WIDTH       = 38,
    parameter ACC_FRAC_FWD    = 20,
    parameter ACC_FRAC_BWD    = 22,
    parameter OPT_STATE_WIDTH = 22,
    parameter OPT_STATE_FRAC  = 14,
    parameter LOSS_WIDTH      = 16,
    parameter LOSS_FRAC       = 10,

    parameter USE_BIAS        = 1,
    parameter SCALE_2X        = 1,
    parameter LR_SHIFT        = -7,
    parameter MOMENTUM_SHIFT  = 1,
    parameter ROUND_MODE      = 1,
    parameter SATURATE        = 1,
    parameter ADAPT_ENABLE    = 0,

    parameter REPLAY_DEPTH    = 16,
    parameter SAMPLE_WIDTH    = 16,
    parameter LFSR_WIDTH      = 16,
    parameter [31:0] SEED     = 32'h0000A5A5,
    /* verilator lint_off UNUSEDPARAM */
    parameter MEMORY_BANK_COUNT = 8,
    parameter MEMORY_BANK_DEPTH = 16384,
    parameter MEMORY_BANK_WIDTH = WEIGHT_WIDTH,
    parameter EXT_MEM_ENABLE    = 0,
    /* verilator lint_on UNUSEDPARAM */
    parameter EXT_ADDR_WIDTH    = 32
) (
    input  wire                                clk,
    input  wire                                rst,

    input  wire                                start,
    output wire                                busy,
    output wire                                done,

    input  wire                                freeze,
    input  wire [1:0]                          task_id,
    input  wire                                adapt_en,
    input  wire                                replay_en,
    input  wire                                use_momentum,

    input  wire                                cfg_valid,
    output wire                                cfg_ready,

    input  wire                                x_valid,
    output wire                                x_ready,
    input  wire [ACT_WIDTH-1:0]                x_data,

    input  wire                                y_valid,
    output wire                                y_ready,
    input  wire [ACT_WIDTH-1:0]                y_data,

    output wire                                pred_valid,
    input  wire                                pred_ready,
    output wire [ACT_WIDTH-1:0]                pred_data,

    output wire                                loss_valid,
    input  wire                                loss_ready,
    output wire [LOSS_WIDTH-1:0]               loss_data,

    // Host weight memory (contiguous across layers)
    input  wire                                w_wr_en,
    input  wire [W_ADDR_W-1:0]                 w_wr_addr,
    input  wire [WEIGHT_WIDTH-1:0]             w_wr_data,
    input  wire                                w_rd_en,
    input  wire [W_ADDR_W-1:0]                 w_rd_addr,
    output reg  [WEIGHT_WIDTH-1:0]             w_rd_data,
    output reg                                 w_rd_valid,

    // Host bias memory (contiguous across layers; ignored when USE_BIAS == 0)
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                                b_wr_en,
    input  wire [B_ADDR_W-1:0]                 b_wr_addr,
    input  wire [WEIGHT_WIDTH-1:0]             b_wr_data,
    input  wire                                b_rd_en,
    input  wire [B_ADDR_W-1:0]                 b_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output reg  [WEIGHT_WIDTH-1:0]             b_rd_data,
    output reg                                 b_rd_valid,

    // Replay readback port (for verification / host inspection)
    input  wire                                rep_rd_req_valid,
    output wire                                rep_rd_req_ready,
    input  wire [REP_ADDR_W-1:0]               rep_rd_addr,
    input  wire                                rep_rd_rand,
    output wire                                rep_rd_valid,
    input  wire                                rep_rd_ready,
    output wire [SAMPLE_WIDTH-1:0]             rep_rd_data,
    output wire [REP_ADDR_W-1:0]               rep_count,

    // Sticky status outputs
    output wire                                fwd_sat_flag,
    output wire                                bwd_sat_flag,
    output wire                                opt_sat_flag,
    output wire                                replay_full_flag,
    output wire                                policy_changed,
    output wire                                error,

    // Optional external-memory port abstraction (active when EXT_MEM_ENABLE=1)
    output wire                                ext_mem_rd_req_valid,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire                                ext_mem_rd_req_ready,
    output wire [EXT_ADDR_WIDTH-1:0]           ext_mem_rd_addr,
    input  wire [MEMORY_BANK_WIDTH-1:0]        ext_mem_rd_data,
    input  wire                                ext_mem_rd_valid,
    output wire                                ext_mem_wr_req_valid,
    input  wire                                ext_mem_wr_req_ready,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [EXT_ADDR_WIDTH-1:0]           ext_mem_wr_addr,
    output wire [MEMORY_BANK_WIDTH-1:0]        ext_mem_wr_data
);

    // Tie off external-memory outputs when EXT_MEM_ENABLE == 0
    assign ext_mem_rd_req_valid = 1'b0;
    assign ext_mem_rd_addr      = {EXT_ADDR_WIDTH{1'b0}};
    assign ext_mem_wr_req_valid = 1'b0;
    assign ext_mem_wr_addr      = {EXT_ADDR_WIDTH{1'b0}};
    assign ext_mem_wr_data      = {MEMORY_BANK_WIDTH{1'b0}};

    localparam integer OUT0         = (NUM_LAYERS == 2) ? HIDDEN_DIM : OUT_DIM;
    localparam integer W0_DEPTH     = OUT0 * IN_DIM;
    localparam integer W1_DEPTH     = (NUM_LAYERS == 2) ? (OUT_DIM * HIDDEN_DIM) : 1;
    localparam integer TOTAL_W      = (NUM_LAYERS == 2) ? (W0_DEPTH + W1_DEPTH) : W0_DEPTH;
    localparam integer TOTAL_B      = (NUM_LAYERS == 2) ? (HIDDEN_DIM + OUT_DIM) : OUT_DIM;
    localparam integer W_ADDR_W     = (TOTAL_W <= 1) ? 1 : $clog2(TOTAL_W);
    localparam integer B_ADDR_W     = (TOTAL_B <= 1) ? 1 : $clog2(TOTAL_B);
    localparam integer W0_ADDR_W    = (W0_DEPTH <= 1) ? 1 : $clog2(W0_DEPTH);
    localparam integer W1_ADDR_W    = ((OUT_DIM * HIDDEN_DIM) <= 1) ? 1 : $clog2(OUT_DIM * HIDDEN_DIM);
    localparam integer B0_ADDR_W    = (OUT0 <= 1) ? 1 : $clog2(OUT0);
    localparam integer B1_ADDR_W    = (OUT_DIM <= 1) ? 1 : $clog2(OUT_DIM);
    localparam integer REP_ADDR_W   = $clog2(REPLAY_DEPTH + 1);

    localparam integer P_FWD0 = (P <= IN_DIM)     ? P : IN_DIM;
    localparam integer P_FWD1 = (P <= HIDDEN_DIM) ? P : HIDDEN_DIM;
    localparam integer P_BWD0 = (P <= OUT0)       ? P : OUT0;
    localparam integer P_BWD1 = (P <= OUT_DIM)    ? P : OUT_DIM;

    localparam [31:0] SEED_FWD0 = ((SEED ^ 32'h00001111) != 0) ? (SEED ^ 32'h00001111) : 32'h1;
    localparam [31:0] SEED_FWD1 = ((SEED ^ 32'h00002222) != 0) ? (SEED ^ 32'h00002222) : 32'h1;
    localparam [31:0] SEED_LOSS = ((SEED ^ 32'h00003333) != 0) ? (SEED ^ 32'h00003333) : 32'h1;
    localparam [31:0] SEED_BWD1 = ((SEED ^ 32'h00004444) != 0) ? (SEED ^ 32'h00004444) : 32'h1;
    localparam [31:0] SEED_BWD0 = ((SEED ^ 32'h00005555) != 0) ? (SEED ^ 32'h00005555) : 32'h1;
    localparam [31:0] SEED_MOM  = ((SEED ^ 32'h00006666) != 0) ? (SEED ^ 32'h00006666) : 32'h1;
    localparam [31:0] SEED_SGD  = ((SEED ^ 32'h00007777) != 0) ? (SEED ^ 32'h00007777) : 32'h1;
    localparam [31:0] SEED_REP  = ((SEED ^ 32'h00008888) != 0) ? (SEED ^ 32'h00008888) : 32'h1;

    // -------------------------------------------------------------------------
    // Shadow memories for host readback and momentum/weight updates
    // Partitioned into 8 banks when TOTAL_W > 16384 for BRAM inference.
    // -------------------------------------------------------------------------
    localparam integer TW_BANK_DEPTH = (TOTAL_W > 16384) ? 16384 : TOTAL_W;
    localparam integer TW_NBANKS     = (TOTAL_W > 16384) ? ((TOTAL_W + 16383) / 16384) : 1;
    localparam integer TW_BADDR_W    = (TW_BANK_DEPTH <= 1) ? 1 : $clog2(TW_BANK_DEPTH);
    localparam integer TW_BANK_SEL_W = (TW_NBANKS <= 1) ? 1 : $clog2(TW_NBANKS);

    localparam integer W0_NBANKS     = (W0_DEPTH > MEMORY_BANK_DEPTH) ? MEMORY_BANK_COUNT : 1;
    localparam integer W0_BANK_DEPTH = (W0_NBANKS > 1) ? ((W0_DEPTH + W0_NBANKS - 1) / W0_NBANKS) : W0_DEPTH;
    /* verilator lint_off UNUSEDPARAM */
    localparam integer W0_BADDR_W    = (W0_BANK_DEPTH <= 1) ? 1 : $clog2(W0_BANK_DEPTH);
    localparam integer W0_BANK_SEL_W = (W0_NBANKS <= 1) ? 1 : $clog2(W0_NBANKS);
    /* verilator lint_on UNUSEDPARAM */

    reg  [TW_NBANKS-1:0]             w_sh_we;
    reg  [TW_BADDR_W-1:0]            w_sh_waddr;
    reg  [WEIGHT_WIDTH-1:0]          w_sh_wdata;
    reg  [TW_NBANKS-1:0]             w_sh_re;
    reg  [TW_BADDR_W-1:0]            w_sh_raddr;
    wire [WEIGHT_WIDTH-1:0]          w_sh_rdata [0:TW_NBANKS-1];
    reg  [TW_BANK_SEL_W-1:0]         w_sh_rd_bank_q;

    reg  [TW_NBANKS-1:0]             vw_we;
    reg  [TW_BADDR_W-1:0]            vw_waddr;
    reg  [OPT_STATE_WIDTH-1:0]       vw_wdata;
    reg  [TW_NBANKS-1:0]             vw_re;
    reg  [TW_BADDR_W-1:0]            vw_raddr;
    wire [OPT_STATE_WIDTH-1:0]       vw_rdata [0:TW_NBANKS-1];
    reg  [TW_BANK_SEL_W-1:0]         vw_rd_bank_q;

    genvar gtb;
    generate
        for (gtb = 0; gtb < TW_NBANKS; gtb = gtb + 1) begin : gen_tw_rams
            ft_sync_ram #(
                .DATA_WIDTH (WEIGHT_WIDTH),
                .DEPTH      (TW_BANK_DEPTH),
                .ADDR_WIDTH (TW_BADDR_W)
            ) u_w_shadow_ram (
                .clk     (clk),
                .we      (w_sh_we[gtb]),
                .wr_addr (w_sh_waddr),
                .wr_data (w_sh_wdata),
                .re      (w_sh_re[gtb]),
                .rd_addr (w_sh_raddr),
                .rd_data (w_sh_rdata[gtb])
            );
            ft_sync_ram #(
                .DATA_WIDTH (OPT_STATE_WIDTH),
                .DEPTH      (TW_BANK_DEPTH),
                .ADDR_WIDTH (TW_BADDR_W)
            ) u_vw_ram (
                .clk     (clk),
                .we      (vw_we[gtb]),
                .wr_addr (vw_waddr),
                .wr_data (vw_wdata),
                .re      (vw_re[gtb]),
                .rd_addr (vw_raddr),
                .rd_data (vw_rdata[gtb])
            );
        end
    endgenerate

    reg signed [WEIGHT_WIDTH-1:0]    b_shadow [0:TOTAL_B-1];
    reg signed [OPT_STATE_WIDTH-1:0] vb_mem   [0:TOTAL_B-1];

    // Per-sample datapath buffers
    localparam integer IN_ADDR_W = (IN_DIM <= 1) ? 1 : $clog2(IN_DIM);
    reg                  x_ram_re;
    reg  [IN_ADDR_W-1:0] x_ram_raddr;
    wire [ACT_WIDTH-1:0] x_ram_rdata;

    reg [ACT_WIDTH-1:0]  y_buf      [0:OUT_DIM-1];
    reg [ACT_WIDTH-1:0]  h0_buf     [0:OUT0-1];
    reg [ACT_WIDTH-1:0]  pred_buf   [0:OUT_DIM-1];
    reg [GRAD_WIDTH-1:0] lgrad_buf  [0:OUT_DIM-1];
    reg [GRAD_WIDTH-1:0] g0_buf     [0:OUT0-1];
    reg [GRAD_WIDTH-1:0] wg1_buf    [0:W1_DEPTH-1];

    reg dp_ram_wait;
    reg b0_gin_done_q;
    reg [1:0] b0_wg_st;
    reg [GRAD_WIDTH-1:0] wg0_cur_g;
    reg [WEIGHT_WIDTH-1:0] w0_cur_w;
    reg vw_clr_active;
    reg [W_ADDR_W-1:0] vw_clr_addr;
    wire b0_wg_busy = (b0_wg_st != 2'd0);
    wire b0_wg_r    = (dp_state == DP_BWD0) && !b0_wg_busy;

    wire w_sh_opt_wr = ((dp_state == DP_OPT) && dp_sub_wait && (use_momentum ? sgd_m_ov : sgd_p_ov) && !dp_phase_b)
                    || ((dp_state == DP_BWD0) && (b0_wg_st == 2'd3) && (use_momentum ? sgd_m_ov : sgd_p_ov));
    wire vw_mom_wr   = ((dp_state == DP_MOM) && dp_sub_wait && mom_out_v && !dp_phase_b)
                    || ((dp_state == DP_BWD0) && (b0_wg_st == 2'd2) && mom_out_v);

    reg  [W_ADDR_W-1:0] a_wsh_c;
    always @(*) begin
        a_wsh_c = {W_ADDR_W{1'b0}};
        x_ram_re    = 1'b1;
        if (dp_state == DP_FWD0) begin
            x_ram_raddr = (f0_act_v && f0_act_r) ? (dp_idx[IN_ADDR_W-1:0] + {{(IN_ADDR_W-1){1'b0}}, 1'b1}) : dp_idx[IN_ADDR_W-1:0];
        end else if (dp_state == DP_BWD0) begin
            x_ram_raddr = (b0_act_v && b0_act_r) ? (dp_idx[IN_ADDR_W-1:0] + {{(IN_ADDR_W-1){1'b0}}, 1'b1}) : dp_idx[IN_ADDR_W-1:0];
        end else begin
            x_ram_raddr = {IN_ADDR_W{1'b0}};
        end

        w_sh_we    = {TW_NBANKS{1'b0}};
        w_sh_waddr = {TW_BADDR_W{1'b0}};
        w_sh_wdata = {WEIGHT_WIDTH{1'b0}};
        w_sh_re    = {TW_NBANKS{1'b0}};
        w_sh_raddr = {TW_BADDR_W{1'b0}};

        vw_we      = {TW_NBANKS{1'b0}};
        vw_waddr   = {TW_BADDR_W{1'b0}};
        vw_wdata   = {OPT_STATE_WIDTH{1'b0}};
        vw_re      = {TW_NBANKS{1'b0}};
        vw_raddr   = {TW_BADDR_W{1'b0}};

        // w_shadow write
        if (ctrl_dp_w_wr_en || w_sh_opt_wr) begin : blk_wsh_wr_c
            a_wsh_c    = ctrl_dp_w_wr_en ? ctrl_dp_w_wr_addr : ((dp_state == DP_BWD0) ? dp_wg_idx[W_ADDR_W-1:0] : opt_idx[W_ADDR_W-1:0]);
            w_sh_wdata = ctrl_dp_w_wr_en ? ctrl_dp_w_wr_data : (use_momentum ? sgd_m_ow : sgd_p_ow);
            if (TW_NBANKS == 1) begin
                w_sh_we[0] = 1'b1;
                w_sh_waddr = a_wsh_c[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_sh_we[a_wsh_c >> TW_BADDR_W] = 1'b1;
                w_sh_waddr = a_wsh_c[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end

        // w_shadow read
        if (ctrl_dp_w_rd_en) begin
            if (TW_NBANKS == 1) begin
                w_sh_re[0] = 1'b1;
                w_sh_raddr = ctrl_dp_w_rd_addr[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_sh_re[ctrl_dp_w_rd_addr >> TW_BADDR_W] = 1'b1;
                w_sh_raddr = ctrl_dp_w_rd_addr[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end else if (f0_ext_w_re) begin
            if (TW_NBANKS == 1) begin
                w_sh_re[0] = 1'b1;
                /* verilator lint_off WIDTHEXPAND */
                w_sh_raddr = {TW_BADDR_W{1'b0}} | f0_ext_w_raddr;
                /* verilator lint_on WIDTHEXPAND */
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_sh_re[f0_ext_w_raddr >> TW_BADDR_W] = 1'b1;
                w_sh_raddr = {TW_BADDR_W{1'b0}} | f0_ext_w_raddr;
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end else if ((dp_state == DP_OPT && !dp_sub_wait && !dp_ram_wait && !dp_phase_b) || (dp_state == DP_BWD0 && b0_wg_v && b0_wg_r)) begin
            if (TW_NBANKS == 1) begin
                w_sh_re[0] = 1'b1;
                w_sh_raddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_sh_re[(dp_state == DP_BWD0) ? (dp_wg_idx >> TW_BADDR_W) : (opt_idx >> TW_BADDR_W)] = 1'b1;
                w_sh_raddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end else if (b0_ext_w_re) begin
            if (TW_NBANKS == 1) begin
                w_sh_re[0] = 1'b1;
                /* verilator lint_off WIDTHEXPAND */
                w_sh_raddr = {TW_BADDR_W{1'b0}} | b0_ext_w_raddr;
                /* verilator lint_on WIDTHEXPAND */
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                w_sh_re[b0_ext_w_raddr >> TW_BADDR_W] = 1'b1;
                w_sh_raddr = {TW_BADDR_W{1'b0}} | b0_ext_w_raddr;
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end

        // vw_mem write
        if (vw_mom_wr) begin
            vw_wdata = mom_out_m;
            if (TW_NBANKS == 1) begin
                vw_we[0] = 1'b1;
                vw_waddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                vw_we[(dp_state == DP_BWD0) ? (dp_wg_idx >> TW_BADDR_W) : (opt_idx >> TW_BADDR_W)] = 1'b1;
                vw_waddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end else if (vw_clr_active) begin
            vw_wdata = {OPT_STATE_WIDTH{1'b0}};
            if (TW_NBANKS == 1) begin
                vw_we[0] = 1'b1;
                vw_waddr = vw_clr_addr[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                vw_we[vw_clr_addr >> TW_BADDR_W] = 1'b1;
                vw_waddr = vw_clr_addr[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end

        // vw_mem read
        if (((dp_state == DP_MOM || dp_state == DP_OPT) && !dp_sub_wait && !dp_ram_wait && !dp_phase_b) || (dp_state == DP_BWD0 && b0_wg_v && b0_wg_r)) begin
            if (TW_NBANKS == 1) begin
                vw_re[0] = 1'b1;
                vw_raddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
            end else begin
                /* verilator lint_off WIDTHTRUNC */
                /* verilator lint_off WIDTHEXPAND */
                vw_re[(dp_state == DP_BWD0) ? (dp_wg_idx >> TW_BADDR_W) : (opt_idx >> TW_BADDR_W)] = 1'b1;
                vw_raddr = (dp_state == DP_BWD0) ? dp_wg_idx[TW_BADDR_W-1:0] : opt_idx[TW_BADDR_W-1:0];
                /* verilator lint_on WIDTHEXPAND */
                /* verilator lint_on WIDTHTRUNC */
            end
        end
    end
    // -------------------------------------------------------------------------
    // Controller & Control-plane modules
    // -------------------------------------------------------------------------
    wire       tg_cfg_valid, tg_cfg_ready, tg_policy_valid, tg_policy_ready, tg_policy_changed;
    wire [NUM_LAYERS-1:0] tg_freeze_mask;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [3:0] tg_lr_shift;
    wire       tg_replay_enable;
    /* verilator lint_on UNUSEDSIGNAL */

    wire       pc_sample_valid, pc_sample_ready, pc_policy_changed, pc_error, pc_task_adapt;
    wire [1:0] pc_task_id;
    wire [15:0] pc_loss_value, pc_grad_abs_max, pc_sat_cnt, pc_zero_cnt, pc_wchg_cnt;
    wire [NUM_LAYERS-1:0] pc_freeze_mask;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [3:0] pc_lr_shift;
    wire       pc_round_mode, pc_replay_enable;
    wire [1:0] pc_prec_profile;
    /* verilator lint_on UNUSEDSIGNAL */

    wire       dp_x_valid, dp_x_ready, dp_y_valid, dp_y_ready;
    wire [ACT_WIDTH-1:0] dp_x_data, dp_y_data;

    wire       fwd_start, loss_start, bwd_start, wg_start, mom_start, opt_start, opt_freeze;
    reg        fwd_done_r, bwd_done_r, wg_done_r, mom_done_r, opt_done_r;
    reg        fwd_sat_r, bwd_sat_r, wg_sat_r, mom_sat_r, opt_sat_r;
    reg [15:0] bwd_gmax_r, opt_zero_r, opt_wchg_r;

    reg        fwd_out_valid_r;
    wire       fwd_out_ready;
    reg [ACT_WIDTH-1:0] fwd_out_data_r;

    reg        loss_in_valid_r;
    reg [LOSS_WIDTH-1:0] loss_in_data_r;
    reg        loss_in_sat_r;

    wire       rep_wr_valid, rep_wr_ready, rep_full;
    wire [SAMPLE_WIDTH-1:0] rep_wr_data;
    /* verilator lint_off UNUSEDSIGNAL */
    wire       loss_in_ready;
    wire [WEIGHT_WIDTH-1:0] u_f0_wrd_unused, u_f1_wrd_unused;
    wire [WEIGHT_WIDTH-1:0] u_b1_wrd_unused, u_b0_wrd_unused;
    wire [WEIGHT_WIDTH-1:0] ctrl_w_rd_data_unused;
    wire       ctrl_w_rd_valid_unused;
    wire       rep_empty, rep_cnt_valid;
    wire       ctrl_dp_w_wr_en, ctrl_dp_w_rd_en;
    wire [W_ADDR_W-1:0] ctrl_dp_w_wr_addr, ctrl_dp_w_rd_addr;
    wire [WEIGHT_WIDTH-1:0] ctrl_dp_w_wr_data;
    /* verilator lint_on UNUSEDSIGNAL */
    wire       ctrl_error;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [1:0] eff_fmask_2b;
    /* verilator lint_on UNUSEDSIGNAL */
    generate
        if (NUM_LAYERS == 2) begin : gen_fm2
            assign eff_fmask_2b = eff_fmask;
        end else begin : gen_fm1
            assign eff_fmask_2b = {1'b0, eff_fmask[0]};
        end
    endgenerate

    // Host bias error detection (mirrors weight-memory rules when !busy)
    wire [31:0] b_wr_32 = {{(32-B_ADDR_W){1'b0}}, b_wr_addr};
    wire [31:0] b_rd_32 = {{(32-B_ADDR_W){1'b0}}, b_rd_addr};
    wire b_wr_oor = (USE_BIAS != 0) && b_wr_en && (b_wr_32 >= TOTAL_B);
    wire b_rd_oor = (USE_BIAS != 0) && b_rd_en && (b_rd_32 >= TOTAL_B);
    wire b_err_w  = (~busy) && (USE_BIAS != 0) && ((b_wr_en && b_rd_en) || b_wr_oor || b_rd_oor);
    reg  b_err_sticky;
    assign error  = ctrl_error || b_err_sticky;

    ft_train_ctrl #(
        .NUM_LAYERS(NUM_LAYERS),
        .IN_DIM(IN_DIM),
        .HIDDEN_DIM(HIDDEN_DIM),
        .OUT_DIM(OUT_DIM),
        .BATCH_SIZE(BATCH_SIZE),
        .ACT_WIDTH(ACT_WIDTH),
        .WEIGHT_WIDTH(WEIGHT_WIDTH),
        .LOSS_WIDTH(LOSS_WIDTH),
        .ADDR_WIDTH(W_ADDR_W),
        .REPLAY_DEPTH(REPLAY_DEPTH),
        .SAMPLE_WIDTH(SAMPLE_WIDTH),
        .LFSR_WIDTH(LFSR_WIDTH),
        .SEED(SEED)
    ) u_ctrl (
        .clk(clk),
        .rst(rst),
        .start(start),
        .busy(busy),
        .done(done),
        .freeze(freeze),
        .task_id(task_id),
        .adapt_en(adapt_en),
        .replay_en(replay_en),
        .use_momentum(use_momentum),
        .cfg_valid(cfg_valid),
        .cfg_ready(cfg_ready),
        .x_valid(x_valid),
        .x_ready(x_ready),
        .x_data(x_data),
        .y_valid(y_valid),
        .y_ready(y_ready),
        .y_data(y_data),
        .pred_valid(pred_valid),
        .pred_ready(pred_ready),
        .pred_data(pred_data),
        .loss_valid(loss_valid),
        .loss_ready(loss_ready),
        .loss_data(loss_data),
        .w_wr_en(w_wr_en),
        .w_wr_addr(w_wr_addr),
        .w_wr_data(w_wr_data),
        .w_rd_en(w_rd_en),
        .w_rd_addr(w_rd_addr),
        .w_rd_data(ctrl_w_rd_data_unused),
        .w_rd_valid(ctrl_w_rd_valid_unused),
        .fwd_sat_flag(fwd_sat_flag),
        .bwd_sat_flag(bwd_sat_flag),
        .opt_sat_flag(opt_sat_flag),
        .replay_full_flag(replay_full_flag),
        .policy_changed(policy_changed),
        .error(ctrl_error),
        .tg_cfg_valid(tg_cfg_valid),
        .tg_cfg_ready(tg_cfg_ready),
        .tg_policy_valid(tg_policy_valid),
        .tg_policy_ready(tg_policy_ready),
        .tg_policy_changed(tg_policy_changed),
        .dp_x_valid(dp_x_valid),
        .dp_x_ready(dp_x_ready),
        .dp_x_data(dp_x_data),
        .dp_y_valid(dp_y_valid),
        .dp_y_ready(dp_y_ready),
        .dp_y_data(dp_y_data),
        .fwd_start(fwd_start),
        .fwd_done(fwd_done_r),
        .fwd_in_sat(fwd_sat_r),
        .fwd_out_valid(fwd_out_valid_r),
        .fwd_out_ready(fwd_out_ready),
        .fwd_out_data(fwd_out_data_r),
        .loss_start(loss_start),
        .loss_in_valid(loss_in_valid_r),
        .loss_in_ready(loss_in_ready),
        .loss_in_data(loss_in_data_r),
        .loss_in_sat(loss_in_sat_r),
        .bwd_start(bwd_start),
        .bwd_done(bwd_done_r),
        .bwd_in_sat(bwd_sat_r),
        .bwd_grad_abs_max(bwd_gmax_r),
        .wg_start(wg_start),
        .wg_done(wg_done_r),
        .wg_in_sat(wg_sat_r),
        .mom_start(mom_start),
        .mom_done(mom_done_r),
        .mom_in_sat(mom_sat_r),
        .opt_start(opt_start),
        .opt_freeze(opt_freeze),
        .opt_done(opt_done_r),
        .opt_in_sat(opt_sat_r),
        .opt_zero_upd_cnt(opt_zero_r),
        .opt_w_chg_cnt(opt_wchg_r),
        .rep_wr_valid(rep_wr_valid),
        .rep_wr_ready(rep_wr_ready),
        .rep_wr_data(rep_wr_data),
        .rep_full(rep_full),
        .pc_sample_valid(pc_sample_valid),
        .pc_sample_ready(pc_sample_ready),
        .pc_loss_value(pc_loss_value),
        .pc_grad_abs_max(pc_grad_abs_max),
        .pc_saturation_count(pc_sat_cnt),
        .pc_zero_update_count(pc_zero_cnt),
        .pc_weight_change_count(pc_wchg_cnt),
        .pc_task_adapt(pc_task_adapt),
        .pc_task_id(pc_task_id),
        .pc_policy_changed(pc_policy_changed),
        .pc_error(pc_error),
        .dp_w_wr_en(ctrl_dp_w_wr_en),
        .dp_w_wr_addr(ctrl_dp_w_wr_addr),
        .dp_w_wr_data(ctrl_dp_w_wr_data),
        .dp_w_rd_en(ctrl_dp_w_rd_en),
        .dp_w_rd_addr(ctrl_dp_w_rd_addr),
        .dp_w_rd_data({WEIGHT_WIDTH{1'b0}}),
        .dp_w_rd_valid(1'b0)
    );

    ft_task_gate #(
        .NUM_LAYERS(NUM_LAYERS),
        .NUM_TASKS(4),
        .LR_SHIFT_WIDTH(4)
    ) u_task_gate (
        .clk(clk),
        .rst(rst),
        .cfg_valid(tg_cfg_valid),
        .cfg_ready(tg_cfg_ready),
        .task_id(task_id),
        .adapt_en(adapt_en),
        .lr_offset(4'd0),
        .freeze_mask_in({NUM_LAYERS{1'b0}}),
        .replay_en_in(replay_en),
        .policy_valid(tg_policy_valid),
        .policy_ready(tg_policy_ready),
        .freeze_mask(tg_freeze_mask),
        .lr_shift(tg_lr_shift),
        .replay_enable(tg_replay_enable),
        .policy_changed(tg_policy_changed)
    );

    ft_precision_ctl #(
        .NUM_LAYERS(NUM_LAYERS),
        .ADAPT_ENABLE(ADAPT_ENABLE)
    ) u_prec_ctl (
        .clk(clk),
        .rst(rst),
        .sample_valid(pc_sample_valid),
        .sample_ready(pc_sample_ready),
        .loss_value(pc_loss_value),
        .grad_abs_max(pc_grad_abs_max),
        .saturation_count(pc_sat_cnt),
        .zero_update_count(pc_zero_cnt),
        .weight_change_count(pc_wchg_cnt),
        .task_adapt(pc_task_adapt),
        .task_id(pc_task_id),
        .lr_shift(pc_lr_shift),
        .rounding_mode(pc_round_mode),
        .freeze_mask(pc_freeze_mask),
        .precision_profile(pc_prec_profile),
        .replay_enable(pc_replay_enable),
        .policy_changed(pc_policy_changed),
        .error(pc_error)
    );

    ft_replay_buf #(
        .DEPTH(REPLAY_DEPTH),
        .SAMPLE_WIDTH(SAMPLE_WIDTH),
        .ADDR_WIDTH(REP_ADDR_W),
        .SEED(SEED_REP),
        .LFSR_WIDTH(LFSR_WIDTH)
    ) u_replay (
        .clk(clk),
        .rst(rst),
        .wr_valid(rep_wr_valid),
        .wr_ready(rep_wr_ready),
        .wr_data(rep_wr_data),
        .rd_req_valid(rep_rd_req_valid),
        .rd_req_ready(rep_rd_req_ready),
        .rd_addr(rep_rd_addr),
        .rd_rand(rep_rd_rand),
        .rd_valid(rep_rd_valid),
        .rd_ready(rep_rd_ready),
        .rd_data(rep_rd_data),
        .count_valid(rep_cnt_valid),
        .count_ready(1'b1),
        .count(rep_count),
        .clear(1'b0),
        .full(rep_full),
        .empty(rep_empty)
    );

    // -------------------------------------------------------------------------
    // Isolated per-operation LFSR streams
    // -------------------------------------------------------------------------
    /* verilator lint_off UNUSEDSIGNAL */
    wire l0_v, l1_v, ll_v, lb1_v, lb0_v, lm_v, ls_v;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [LFSR_WIDTH-1:0] l0_d, l1_d, ll_d, lb1_d, lb0_d, lm_d, ls_d;
    wire l0_r, l1_r, ll_r, lb1_r, lb0_r, lm_r, ls_r;

    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_FWD0)) u_lfsr_fwd0 (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(l0_v), .word_ready(l0_r), .rand_out(l0_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_FWD1)) u_lfsr_fwd1 (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(l1_v), .word_ready(l1_r), .rand_out(l1_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_LOSS)) u_lfsr_loss (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(ll_v), .word_ready(ll_r), .rand_out(ll_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_BWD1)) u_lfsr_bwd1 (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(lb1_v), .word_ready(lb1_r), .rand_out(lb1_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_BWD0)) u_lfsr_bwd0 (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(lb0_v), .word_ready(lb0_r), .rand_out(lb0_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_MOM)) u_lfsr_mom (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(lm_v), .word_ready(lm_r), .rand_out(lm_d)
    );
    ft_lfsr #(.LFSR_WIDTH(LFSR_WIDTH), .SEED(SEED_SGD)) u_lfsr_sgd (
        .clk(clk), .rst(rst), .seed_load(1'b0), .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(ls_v), .word_ready(ls_r), .rand_out(ls_d)
    );

    // -------------------------------------------------------------------------
    // Datapath submodules: Forward 0, ReLU 0, Forward 1, Loss, Backward 1/0, Opt
    // -------------------------------------------------------------------------
    reg                  f0_act_v, f0_clr, f0_last;
    /* verilator lint_off UNUSEDSIGNAL */
    reg [ACT_WIDTH-1:0]  f0_act_d;
    /* verilator lint_on UNUSEDSIGNAL */
    wire                 f0_act_r, f0_out_v, f0_sat, f0_busy;
    wire [ACT_WIDTH-1:0] f0_out_d;
    reg                  f0_out_r;

    reg                  dp_w0_wr, dp_w1_wr, dp_b0_wr, dp_b1_wr;
    reg [W0_ADDR_W-1:0]  dp_w0_addr;
    reg [W1_ADDR_W-1:0]  dp_w1_addr;
    reg [B0_ADDR_W-1:0]  dp_b0_addr;
    reg [B1_ADDR_W-1:0]  dp_b1_addr;
    reg [WEIGHT_WIDTH-1:0] dp_w_data, dp_b_data;

    wire                  f0_ext_w_re, b0_ext_w_re;
    wire [W0_ADDR_W-1:0]  f0_ext_w_raddr, b0_ext_w_raddr;
    /* verilator lint_off WIDTHEXPAND */
    wire [WEIGHT_WIDTH-1:0] w_sh_rdata_mux = (TW_NBANKS == 1) ? w_sh_rdata[0] : w_sh_rdata[w_sh_rd_bank_q];
    reg  [WEIGHT_WIDTH-1:0] w_sh_rdata_r;
    always @(posedge clk) begin
        if (rst) w_sh_rdata_r <= {WEIGHT_WIDTH{1'b0}};
        else     w_sh_rdata_r <= w_sh_rdata_mux;
    end
    /* verilator lint_on WIDTHEXPAND */

    ft_dense_fwd #(
        .IN_DIM(IN_DIM), .OUT_DIM(OUT0), .P(P_FWD0),
        .ACT_WIDTH(ACT_WIDTH), .ACT_FRAC(ACT_FRAC),
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .ACC_WIDTH(ACC_WIDTH), .ACC_FRAC(ACC_FRAC_FWD),
        .USE_BIAS(USE_BIAS), .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH),
        .EXT_W_PORT((P_FWD0 == 1) ? 1 : 0),
        .EXT_W_PIPE((P_FWD0 == 1) ? 1 : 0)
    ) u_fwd0 (
        .clk(clk), .rst(rst),
        .act_valid(f0_act_v), .act_ready(f0_act_r), .act_data(x_ram_rdata),
        .clear_acc(f0_clr), .last_act(f0_last),
        .w_wr_en(dp_w0_wr), .w_wr_addr(dp_w0_addr), .w_wr_data(dp_w_data),
        .w_rd_en(1'b0), .w_rd_addr({W0_ADDR_W{1'b0}}), .w_rd_data(u_f0_wrd_unused),
        .ext_w_re(f0_ext_w_re), .ext_w_raddr(f0_ext_w_raddr), .ext_w_rdata(w_sh_rdata_r),
        .b_wr_en(dp_b0_wr), .b_wr_addr(dp_b0_addr), .b_wr_data(dp_b_data),
        .rng_valid(l0_v), .rng_ready(l0_r), .lfsr_val(l0_d),
        .busy(f0_busy), .out_valid(f0_out_v), .out_ready(f0_out_r), .out_data(f0_out_d), .sat_flag(f0_sat)
    );

    wire                 r0_in_r, r0_out_v;
    wire [ACT_WIDTH-1:0] r0_out_d;
    reg                  r0_out_r;

    ft_relu #(.DATA_WIDTH(ACT_WIDTH), .FRAC_BITS(ACT_FRAC)) u_relu0 (
        .clk(clk), .rst(rst),
        .in_valid((NUM_LAYERS == 2) ? f0_out_v : 1'b0),
        .in_ready(r0_in_r),
        .in_data(f0_out_d),
        .out_valid(r0_out_v), .out_ready(r0_out_r), .out_data(r0_out_d)
    );

    reg                  f1_act_v, f1_clr, f1_last;
    reg [ACT_WIDTH-1:0]  f1_act_d;
    wire                 f1_act_r, f1_out_v, f1_sat, f1_busy;
    wire [ACT_WIDTH-1:0] f1_out_d;
    reg                  f1_out_r;

    ft_dense_fwd #(
        .IN_DIM(HIDDEN_DIM), .OUT_DIM(OUT_DIM), .P(P_FWD1),
        .ACT_WIDTH(ACT_WIDTH), .ACT_FRAC(ACT_FRAC),
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .ACC_WIDTH(ACC_WIDTH), .ACC_FRAC(ACC_FRAC_FWD),
        .USE_BIAS(USE_BIAS), .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_fwd1 (
        .clk(clk), .rst(rst),
        .act_valid(f1_act_v), .act_ready(f1_act_r), .act_data(f1_act_d),
        .clear_acc(f1_clr), .last_act(f1_last),
        .w_wr_en(dp_w1_wr), .w_wr_addr(dp_w1_addr), .w_wr_data(dp_w_data),
        .w_rd_en(1'b0), .w_rd_addr({W1_ADDR_W{1'b0}}), .w_rd_data(u_f1_wrd_unused),
        /* verilator lint_off PINCONNECTEMPTY */
        .ext_w_re(), .ext_w_raddr(), .ext_w_rdata({WEIGHT_WIDTH{1'b0}}),
        /* verilator lint_on PINCONNECTEMPTY */
        .b_wr_en(dp_b1_wr), .b_wr_addr(dp_b1_addr), .b_wr_data(dp_b_data),
        .rng_valid(l1_v), .rng_ready(l1_r), .lfsr_val(l1_d),
        .busy(f1_busy), .out_valid(f1_out_v), .out_ready(f1_out_r), .out_data(f1_out_d), .sat_flag(f1_sat)
    );

    reg                   lg_p_v, lg_t_v, lg_last;
    reg [ACT_WIDTH-1:0]   lg_p_d, lg_t_d;
    wire                  lg_p_r, lg_t_r, lg_g_v, lg_l_v, lg_sat;
    wire [GRAD_WIDTH-1:0] lg_g_d;
    wire [LOSS_WIDTH-1:0] lg_l_d;

    ft_loss_grad #(
        .NUM_CLASSES(OUT_DIM), .PRED_WIDTH(ACT_WIDTH), .PRED_FRAC(ACT_FRAC),
        .TARGET_WIDTH(ACT_WIDTH), .TARGET_FRAC(ACT_FRAC),
        .GRAD_WIDTH(GRAD_WIDTH), .GRAD_FRAC(GRAD_FRAC),
        .LOSS_WIDTH(LOSS_WIDTH), .LOSS_FRAC(LOSS_FRAC),
        .SCALE_2X(SCALE_2X), .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_loss_grad (
        .clk(clk), .rst(rst),
        .pred_valid(lg_p_v), .pred_ready(lg_p_r), .pred_data(lg_p_d),
        .target_valid(lg_t_v), .target_ready(lg_t_r), .target_data(lg_t_d),
        .last_pred(lg_last),
        .rng_valid(ll_v), .rng_ready(ll_r), .lfsr_val(ll_d),
        .grad_valid(lg_g_v), .grad_ready(1'b1), .grad_data(lg_g_d),
        .loss_data(lg_l_d), .loss_valid(lg_l_v), .loss_ready(1'b1), .sat_flag(lg_sat)
    );

    reg                   b1_act_v, b1_gout_v, b1_last;
    reg [ACT_WIDTH-1:0]   b1_act_d;
    reg [GRAD_WIDTH-1:0]  b1_gout_d;
    wire                  b1_act_r, b1_gout_r, b1_wg_v, b1_gin_v, b1_busy, b1_wgs, b1_gins, b1_sat, b1_err;
    wire [GRAD_WIDTH-1:0] b1_wg_d, b1_gin_d;

    ft_dense_bwd #(
        .IN_DIM(HIDDEN_DIM), .OUT_DIM(OUT_DIM), .P(P_BWD1),
        .ACT_WIDTH(ACT_WIDTH), .ACT_FRAC(ACT_FRAC),
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .GRAD_OUT_WIDTH(GRAD_WIDTH), .GRAD_OUT_FRAC(GRAD_FRAC),
        .GRAD_IN_WIDTH(GRAD_WIDTH), .GRAD_IN_FRAC(GRAD_FRAC),
        .WEIGHT_GRAD_WIDTH(GRAD_WIDTH), .WEIGHT_GRAD_FRAC(GRAD_FRAC),
        .ACC_WIDTH(ACC_WIDTH), .ACC_FRAC(ACC_FRAC_BWD),
        .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_bwd1 (
        .clk(clk), .rst(rst),
        .act_valid(b1_act_v), .act_ready(b1_act_r), .act_data(b1_act_d),
        .grad_out_valid(b1_gout_v), .grad_out_ready(b1_gout_r), .grad_out_data(b1_gout_d),
        .last_grad_out(b1_last),
        .weight_grad_valid(b1_wg_v), .weight_grad_ready(1'b1), .weight_grad_data(b1_wg_d),
        .grad_in_valid(b1_gin_v), .grad_in_ready(1'b1), .grad_in_data(b1_gin_d),
        .w_wr_en(dp_w1_wr), .w_wr_addr(dp_w1_addr), .w_wr_data(dp_w_data),
        .w_rd_en(1'b0), .w_rd_addr({W1_ADDR_W{1'b0}}), .w_rd_data(u_b1_wrd_unused),
        /* verilator lint_off PINCONNECTEMPTY */
        .ext_w_re(), .ext_w_raddr(), .ext_w_rdata({WEIGHT_WIDTH{1'b0}}),
        /* verilator lint_on PINCONNECTEMPTY */
        .rng_valid(lb1_v), .rng_ready(lb1_r), .lfsr_val(lb1_d),
        .busy(b1_busy), .weight_grad_sat_flag(b1_wgs), .grad_in_sat_flag(b1_gins), .sat_flag(b1_sat), .error_o(b1_err)
    );

    /* verilator lint_off WIDTHTRUNC */
    wire [ACT_WIDTH-1:0]  rg0_act_w = h0_buf[dp_gin_idx];
    /* verilator lint_on WIDTHTRUNC */
    wire                  rg0_in_r, rg0_out_v;
    wire [GRAD_WIDTH-1:0] rg0_out_d;

    ft_relu_grad #(.DATA_WIDTH(GRAD_WIDTH), .FRAC_BITS(GRAD_FRAC)) u_relu_grad0 (
        .clk(clk), .rst(rst),
        .in_valid((NUM_LAYERS == 2) ? b1_gin_v : 1'b0),
        .in_ready(rg0_in_r),
        .forward_act({{(GRAD_WIDTH-ACT_WIDTH){rg0_act_w[ACT_WIDTH-1]}}, rg0_act_w}),
        .grad_in(b1_gin_d),
        .out_valid(rg0_out_v), .out_ready(1'b1), .grad_out(rg0_out_d)
    );

    reg                   b0_act_v, b0_gout_v, b0_last;
    /* verilator lint_off UNUSEDSIGNAL */
    reg [ACT_WIDTH-1:0]   b0_act_d;
    /* verilator lint_on UNUSEDSIGNAL */
    reg [GRAD_WIDTH-1:0]  b0_gout_d;
    wire                  b0_act_r, b0_gout_r, b0_wg_v, b0_gin_v, b0_busy, b0_wgs, b0_gins, b0_sat, b0_err;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [GRAD_WIDTH-1:0] b0_wg_d, b0_gin_d;
    /* verilator lint_on UNUSEDSIGNAL */

    ft_dense_bwd #(
        .IN_DIM(IN_DIM), .OUT_DIM(OUT0), .P(P_BWD0),
        .ACT_WIDTH(ACT_WIDTH), .ACT_FRAC(ACT_FRAC),
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .GRAD_OUT_WIDTH(GRAD_WIDTH), .GRAD_OUT_FRAC(GRAD_FRAC),
        .GRAD_IN_WIDTH(GRAD_WIDTH), .GRAD_IN_FRAC(GRAD_FRAC),
        .WEIGHT_GRAD_WIDTH(GRAD_WIDTH), .WEIGHT_GRAD_FRAC(GRAD_FRAC),
        .ACC_WIDTH(ACC_WIDTH), .ACC_FRAC(ACC_FRAC_BWD),
        .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH),
        .EXT_W_PORT((P_BWD0 == 1) ? 1 : 0),
        .EXT_W_PIPE((P_BWD0 == 1) ? 1 : 0)
    ) u_bwd0 (
        .clk(clk), .rst(rst),
        .act_valid(b0_act_v), .act_ready(b0_act_r), .act_data(x_ram_rdata),
        .grad_out_valid(b0_gout_v), .grad_out_ready(b0_gout_r), .grad_out_data(b0_gout_d),
        .last_grad_out(b0_last),
        .weight_grad_valid(b0_wg_v), .weight_grad_ready(b0_wg_r), .weight_grad_data(b0_wg_d),
        .grad_in_valid(b0_gin_v), .grad_in_ready(1'b1), .grad_in_data(b0_gin_d),
        .w_wr_en(dp_w0_wr), .w_wr_addr(dp_w0_addr), .w_wr_data(dp_w_data),
        .w_rd_en(1'b0), .w_rd_addr({W0_ADDR_W{1'b0}}), .w_rd_data(u_b0_wrd_unused),
        .ext_w_re(b0_ext_w_re), .ext_w_raddr(b0_ext_w_raddr), .ext_w_rdata(w_sh_rdata_r),
        .rng_valid(lb0_v), .rng_ready(lb0_r), .lfsr_val(lb0_d),
        .busy(b0_busy), .weight_grad_sat_flag(b0_wgs), .grad_in_sat_flag(b0_gins), .sat_flag(b0_sat), .error_o(b0_err)
    );

    reg                        mom_in_v, mom_frz;
    reg [OPT_STATE_WIDTH-1:0]  mom_in_m;
    reg [GRAD_WIDTH-1:0]       mom_in_g;
    wire                       mom_in_r, mom_out_v, mom_out_sat;
    wire [OPT_STATE_WIDTH-1:0] mom_out_m;

    ft_momentum #(
        .OPT_STATE_WIDTH(OPT_STATE_WIDTH), .OPT_STATE_FRAC(OPT_STATE_FRAC),
        .GRAD_WIDTH(GRAD_WIDTH), .GRAD_FRAC(GRAD_FRAC),
        .LR_SHIFT(LR_SHIFT), .MOMENTUM_SHIFT(MOMENTUM_SHIFT),
        .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_momentum (
        .clk(clk), .rst(rst),
        .in_valid(mom_in_v), .in_ready(mom_in_r),
        .momentum_in(mom_in_m), .grad_in(mom_in_g), .freeze(mom_frz),
        .rng_valid(lm_v), .rng_ready(lm_r), .lfsr_val(lm_d),
        .out_valid(mom_out_v), .out_ready(1'b1), .momentum_out(mom_out_m), .sat_flag(mom_out_sat)
    );

    reg                       sgd_p_v, sgd_m_v, sgd_frz;
    reg [WEIGHT_WIDTH-1:0]    sgd_w_in;
    reg [GRAD_WIDTH-1:0]      sgd_g_in;
    reg [OPT_STATE_WIDTH-1:0] sgd_m_in;
    wire                      sgd_p_r, sgd_m_r, sgd_p_ov, sgd_m_ov, sgd_p_sat, sgd_m_sat;
    wire                      sgd_p_lr, sgd_m_lr;
    wire [WEIGHT_WIDTH-1:0]   sgd_p_ow, sgd_m_ow;

    assign ls_r = use_momentum ? sgd_m_lr : sgd_p_lr;

    ft_sgd_update #(
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .GRAD_WIDTH(GRAD_WIDTH), .GRAD_FRAC(GRAD_FRAC),
        .OPT_STATE_WIDTH(OPT_STATE_WIDTH), .OPT_STATE_FRAC(OPT_STATE_FRAC),
        .LR_SHIFT(LR_SHIFT), .USE_MOMENTUM(0),
        .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_sgd_plain (
        .clk(clk), .rst(rst),
        .in_valid(sgd_p_v), .in_ready(sgd_p_r),
        .weight_in(sgd_w_in), .grad_in(sgd_g_in), .momentum_in({OPT_STATE_WIDTH{1'b0}}), .freeze(sgd_frz),
        .rng_valid(ls_v && (~use_momentum)), .rng_ready(sgd_p_lr), .lfsr_val(ls_d),
        .out_valid(sgd_p_ov), .out_ready(1'b1), .weight_out(sgd_p_ow), .sat_flag(sgd_p_sat)
    );

    ft_sgd_update #(
        .WEIGHT_WIDTH(WEIGHT_WIDTH), .WEIGHT_FRAC(WEIGHT_FRAC),
        .GRAD_WIDTH(GRAD_WIDTH), .GRAD_FRAC(GRAD_FRAC),
        .OPT_STATE_WIDTH(OPT_STATE_WIDTH), .OPT_STATE_FRAC(OPT_STATE_FRAC),
        .LR_SHIFT(LR_SHIFT), .USE_MOMENTUM(1),
        .ROUND_MODE(ROUND_MODE), .SATURATE(SATURATE), .LFSR_WIDTH(LFSR_WIDTH)
    ) u_sgd_mom (
        .clk(clk), .rst(rst),
        .in_valid(sgd_m_v), .in_ready(sgd_m_r),
        .weight_in(sgd_w_in), .grad_in({GRAD_WIDTH{1'b0}}), .momentum_in(sgd_m_in), .freeze(sgd_frz),
        .rng_valid(ls_v && use_momentum), .rng_ready(sgd_m_lr), .lfsr_val(ls_d),
        .out_valid(sgd_m_ov), .out_ready(1'b1), .weight_out(sgd_m_ow), .sat_flag(sgd_m_sat)
    );

    /* verilator lint_off UNUSEDSIGNAL */
    wire _unused_ok = f0_busy | f1_busy | b1_busy | b0_busy | b1_wgs | b1_gins | b0_wgs | b0_gins |
                      b1_err | b0_err | r0_in_r | rg0_in_r | rep_empty | rep_cnt_valid |
                      (|tg_lr_shift) | tg_replay_enable | (|pc_lr_shift) | pc_round_mode |
                      pc_replay_enable | (|pc_prec_profile) | mom_in_r | sgd_p_r | sgd_m_r |
                      (|b0_gin_d) | b0_gin_v | (|pc_freeze_mask);
    /* verilator lint_on UNUSEDSIGNAL */

    // -------------------------------------------------------------------------
    // Local datapath sequencer (mirrors MlpTrainerRef stage-by-stage)
    // -------------------------------------------------------------------------
    localparam [3:0] DP_IDLE      = 4'd0;
    localparam [3:0] DP_FWD0      = 4'd1;
    localparam [3:0] DP_FWD1      = 4'd2;
    localparam [3:0] DP_EMIT_PRED = 4'd3;
    localparam [3:0] DP_LOSS      = 4'd4;
    localparam [3:0] DP_BWD1      = 4'd5;
    localparam [3:0] DP_BWD0      = 4'd6;
    localparam [3:0] DP_MOM       = 4'd7;
    localparam [3:0] DP_OPT       = 4'd8;

    reg [3:0]  dp_state;
    reg [15:0] dp_idx, dp_out_idx, dp_gin_idx;
    reg [((W_ADDR_W > 16) ? W_ADDR_W : 16)-1:0] dp_wg_idx, opt_idx;
    reg [15:0] x_wr_idx, y_wr_idx;
    reg        dp_sub_wait, dp_phase_b; // dp_phase_b=0: weights, 1: biases
    reg        dp_bwd1_sent;

    assign dp_x_ready = 1'b1;
    assign dp_y_ready = 1'b1;

    wire [15:0] abs_lg_g = lg_g_d[GRAD_WIDTH-1] ? (-lg_g_d) : lg_g_d;
    wire [15:0] abs_rg0  = rg0_out_d[GRAD_WIDTH-1] ? (-rg0_out_d) : rg0_out_d;
    wire [NUM_LAYERS-1:0] eff_fmask = (ADAPT_ENABLE != 0) ? pc_freeze_mask : tg_freeze_mask;

    wire host_w_wr_is_l0;
    wire host_b_wr_is_l0;
    generate
        if (NUM_LAYERS == 1) begin : gen_host_l0
            assign host_w_wr_is_l0 = 1'b1;
            assign host_b_wr_is_l0 = 1'b1;
        end else begin : gen_host_l2
            assign host_w_wr_is_l0 = (ctrl_dp_w_wr_addr < W0_DEPTH[W_ADDR_W-1:0]);
            assign host_b_wr_is_l0 = (b_wr_addr < OUT0[B_ADDR_W-1:0]);
        end
    endgenerate

    ft_sync_ram #(
        .DATA_WIDTH (ACT_WIDTH),
        .DEPTH      (IN_DIM),
        .ADDR_WIDTH (IN_ADDR_W)
    ) u_x_ram (
        .clk     (clk),
        .we      (dp_x_valid && dp_x_ready),
        .wr_addr (x_wr_idx[IN_ADDR_W-1:0]),
        .wr_data (dp_x_data),
        .re      (x_ram_re),
        .rd_addr (x_ram_raddr),
        .rd_data (x_ram_rdata)
    );

    always @(*) begin
        /* verilator lint_off WIDTHEXPAND */
        w_rd_data = (TW_NBANKS == 1) ? w_sh_rdata[0] : w_sh_rdata[w_sh_rd_bank_q];
        /* verilator lint_on WIDTHEXPAND */
    end

    integer zi;
    always @(posedge clk) begin
        if (rst) begin
            dp_state        <= DP_IDLE;
            dp_idx          <= 16'd0;
            dp_out_idx      <= 16'd0;
            dp_wg_idx       <= 16'd0;
            dp_gin_idx      <= 16'd0;
            opt_idx         <= 16'd0;
            x_wr_idx        <= 16'd0;
            y_wr_idx        <= 16'd0;
            dp_sub_wait     <= 1'b0;
            dp_ram_wait     <= 1'b0;
            b0_gin_done_q   <= 1'b0;
            b0_wg_st        <= 2'd0;
            wg0_cur_g       <= {GRAD_WIDTH{1'b0}};
            w0_cur_w        <= {WEIGHT_WIDTH{1'b0}};
            vw_clr_active   <= 1'b1;
            vw_clr_addr     <= {W_ADDR_W{1'b0}};
            w_sh_rd_bank_q  <= {TW_BANK_SEL_W{1'b0}};
            vw_rd_bank_q    <= {TW_BANK_SEL_W{1'b0}};
            dp_phase_b      <= 1'b0;
            dp_bwd1_sent    <= 1'b0;
            fwd_done_r      <= 1'b0;
            bwd_done_r      <= 1'b0;
            wg_done_r       <= 1'b0;
            mom_done_r      <= 1'b0;
            opt_done_r      <= 1'b0;
            fwd_sat_r       <= 1'b0;
            bwd_sat_r       <= 1'b0;
            wg_sat_r        <= 1'b0;
            mom_sat_r       <= 1'b0;
            opt_sat_r       <= 1'b0;
            bwd_gmax_r      <= 16'd0;
            opt_zero_r      <= 16'd0;
            opt_wchg_r      <= 16'd0;
            fwd_out_valid_r <= 1'b0;
            fwd_out_data_r  <= {ACT_WIDTH{1'b0}};
            loss_in_valid_r <= 1'b0;
            loss_in_data_r  <= {LOSS_WIDTH{1'b0}};
            loss_in_sat_r   <= 1'b0;
            f0_act_v        <= 1'b0;
            f0_clr          <= 1'b0;
            f0_last         <= 1'b0;
            f0_act_d        <= {ACT_WIDTH{1'b0}};
            f0_out_r        <= 1'b1;
            r0_out_r        <= 1'b1;
            f1_act_v        <= 1'b0;
            f1_clr          <= 1'b0;
            f1_last         <= 1'b0;
            f1_act_d        <= {ACT_WIDTH{1'b0}};
            f1_out_r        <= 1'b1;
            lg_p_v          <= 1'b0;
            lg_t_v          <= 1'b0;
            lg_last         <= 1'b0;
            lg_p_d          <= {ACT_WIDTH{1'b0}};
            lg_t_d          <= {ACT_WIDTH{1'b0}};
            b1_act_v        <= 1'b0;
            b1_gout_v       <= 1'b0;
            b1_last         <= 1'b0;
            b1_act_d        <= {ACT_WIDTH{1'b0}};
            b1_gout_d       <= {GRAD_WIDTH{1'b0}};
            b0_act_v        <= 1'b0;
            b0_gout_v       <= 1'b0;
            b0_last         <= 1'b0;
            b0_act_d        <= {ACT_WIDTH{1'b0}};
            b0_gout_d       <= {GRAD_WIDTH{1'b0}};
            mom_in_v        <= 1'b0;
            mom_frz         <= 1'b0;
            mom_in_m        <= {OPT_STATE_WIDTH{1'b0}};
            mom_in_g        <= {GRAD_WIDTH{1'b0}};
            sgd_p_v         <= 1'b0;
            sgd_m_v         <= 1'b0;
            sgd_frz         <= 1'b0;
            sgd_w_in        <= {WEIGHT_WIDTH{1'b0}};
            sgd_g_in        <= {GRAD_WIDTH{1'b0}};
            sgd_m_in        <= {OPT_STATE_WIDTH{1'b0}};
            dp_w0_wr        <= 1'b0;
            dp_w1_wr        <= 1'b0;
            dp_b0_wr        <= 1'b0;
            dp_b1_wr        <= 1'b0;
            dp_w0_addr      <= {W0_ADDR_W{1'b0}};
            dp_w1_addr      <= {W1_ADDR_W{1'b0}};
            dp_b0_addr      <= {B0_ADDR_W{1'b0}};
            dp_b1_addr      <= {B1_ADDR_W{1'b0}};
            dp_w_data       <= {WEIGHT_WIDTH{1'b0}};
            dp_b_data       <= {WEIGHT_WIDTH{1'b0}};
            w_rd_valid      <= 1'b0;
            b_rd_valid      <= 1'b0;
            b_rd_data       <= {WEIGHT_WIDTH{1'b0}};
            b_err_sticky    <= 1'b0;
            for (zi = 0; zi < TOTAL_B; zi = zi + 1) begin
                b_shadow[zi] <= {WEIGHT_WIDTH{1'b0}};
                vb_mem[zi]   <= {OPT_STATE_WIDTH{1'b0}};
            end
        end else begin
            fwd_done_r      <= 1'b0;
            bwd_done_r      <= 1'b0;
            wg_done_r       <= 1'b0;
            mom_done_r      <= 1'b0;
            opt_done_r      <= 1'b0;
            loss_in_valid_r <= 1'b0;
            mom_in_v        <= 1'b0;
            sgd_p_v         <= 1'b0;
            sgd_m_v         <= 1'b0;
            dp_w0_wr        <= 1'b0;
            dp_w1_wr        <= 1'b0;
            dp_b0_wr        <= 1'b0;
            dp_b1_wr        <= 1'b0;
            w_rd_valid      <= 1'b0;
            b_rd_valid      <= 1'b0;

            if (vw_clr_active && !vw_mom_wr) begin
                /* verilator lint_off WIDTHEXPAND */
                if ({{(32-W_ADDR_W){1'b0}}, vw_clr_addr} == (TOTAL_W - 1)) begin
                /* verilator lint_on WIDTHEXPAND */
                    vw_clr_active <= 1'b0;
                end else begin
                    vw_clr_addr <= vw_clr_addr + {{(W_ADDR_W-1){1'b0}}, 1'b1};
                end
            end

            if (start && !busy) begin
                b_err_sticky <= 1'b0;
            end
            if (b_err_w) begin
                b_err_sticky <= 1'b1;
            end

            // Host weight & bias writes/reads when !busy
            if (ctrl_dp_w_wr_en) begin
                if (host_w_wr_is_l0) begin
                    dp_w0_wr   <= 1'b1;
                    dp_w0_addr <= ctrl_dp_w_wr_addr[W0_ADDR_W-1:0];
                    dp_w_data  <= ctrl_dp_w_wr_data;
                end else if (NUM_LAYERS == 2) begin : blk_host_w1
                    /* verilator lint_off UNUSEDSIGNAL */
                    reg [W_ADDR_W-1:0] w1_off_h;
                    /* verilator lint_on UNUSEDSIGNAL */
                    w1_off_h   = ctrl_dp_w_wr_addr - W0_DEPTH[W_ADDR_W-1:0];
                    dp_w1_wr   <= 1'b1;
                    dp_w1_addr <= w1_off_h[W1_ADDR_W-1:0];
                    dp_w_data  <= ctrl_dp_w_wr_data;
                end
            end
            /* verilator lint_off WIDTHTRUNC */
            /* verilator lint_off WIDTHEXPAND */
            if (ctrl_dp_w_rd_en) begin
                w_rd_valid     <= 1'b1;
                w_sh_rd_bank_q <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (ctrl_dp_w_rd_addr >> TW_BADDR_W);
            end else if (f0_ext_w_re) begin
                w_sh_rd_bank_q <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (f0_ext_w_raddr >> TW_BADDR_W);
            end else if (b0_ext_w_re) begin
                w_sh_rd_bank_q <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (b0_ext_w_raddr >> TW_BADDR_W);
            end
            /* verilator lint_on WIDTHEXPAND */
            /* verilator lint_on WIDTHTRUNC */
            if (!busy && (USE_BIAS != 0) && !b_err_w) begin
                if (b_wr_en) begin
                    b_shadow[b_wr_addr] <= $signed(b_wr_data);
                    if (host_b_wr_is_l0) begin
                        dp_b0_wr   <= 1'b1;
                        dp_b0_addr <= b_wr_addr[B0_ADDR_W-1:0];
                        dp_b_data  <= b_wr_data;
                    end else if (NUM_LAYERS == 2) begin : blk_host_b1
                        /* verilator lint_off UNUSEDSIGNAL */
                        reg [B_ADDR_W-1:0] b1_off_h;
                        /* verilator lint_on UNUSEDSIGNAL */
                        b1_off_h   = b_wr_addr - OUT0[B_ADDR_W-1:0];
                        dp_b1_wr   <= 1'b1;
                        dp_b1_addr <= b1_off_h[B1_ADDR_W-1:0];
                        dp_b_data  <= b_wr_data;
                    end
                end
                if (b_rd_en) begin
                    b_rd_valid <= 1'b1;
                    b_rd_data  <= b_shadow[b_rd_addr];
                end
            end

            /* verilator lint_off WIDTHTRUNC */
            // Capture incoming x and y streams
            if (dp_x_valid && dp_x_ready) begin
                x_wr_idx <= (x_wr_idx == IN_DIM[15:0] - 16'd1) ? 16'd0 : (x_wr_idx + 16'd1);
            end
            if (dp_y_valid && dp_y_ready) begin
                y_buf[y_wr_idx] <= dp_y_data;
                y_wr_idx <= (y_wr_idx == OUT_DIM[15:0] - 16'd1) ? 16'd0 : (y_wr_idx + 16'd1);
            end

            if (fwd_out_valid_r && fwd_out_ready) begin
                fwd_out_valid_r <= 1'b0;
            end

            if (wg_start) begin
                wg_done_r <= 1'b1;
                wg_sat_r  <= 1'b0;
            end

            case (dp_state)
                DP_IDLE: begin
                    if (fwd_start) begin
                        dp_idx     <= 16'd0;
                        dp_out_idx <= 16'd0;
                        fwd_sat_r  <= 1'b0;
                        f0_act_v   <= 1'b1;
                        f0_act_d   <= x_ram_rdata;
                        f0_clr     <= 1'b1;
                        f0_last    <= (IN_DIM == 1);
                        dp_state   <= DP_FWD0;
                    end else if (loss_start) begin
                        dp_idx        <= 16'd0;
                        dp_out_idx    <= 16'd0;
                        loss_in_sat_r <= 1'b0;
                        bwd_gmax_r    <= 16'd0;
                        lg_p_v        <= 1'b1;
                        lg_t_v        <= 1'b1;
                        lg_p_d        <= pred_buf[0];
                        lg_t_d        <= y_buf[0];
                        lg_last       <= (OUT_DIM == 1);
                        dp_state      <= DP_LOSS;
                    end else if (bwd_start) begin
                        dp_idx       <= 16'd0;
                        dp_out_idx   <= 16'd0;
                        dp_wg_idx    <= 16'd0;
                        dp_gin_idx   <= 16'd0;
                        bwd_sat_r    <= 1'b0;
                        dp_bwd1_sent <= 1'b0;
                        if (NUM_LAYERS == 2) begin
                            b1_act_v  <= 1'b1;
                            b1_act_d  <= h0_buf[0];
                            b1_gout_v <= 1'b1;
                            b1_gout_d <= lgrad_buf[0];
                            b1_last   <= (OUT_DIM == 1);
                            dp_state  <= DP_BWD1;
                        end else begin
                            b0_act_v  <= 1'b1;
                            b0_act_d  <= x_ram_rdata;
                            b0_gout_v <= 1'b1;
                            b0_gout_d <= lgrad_buf[0];
                            b0_last   <= (OUT_DIM == 1);
                            dp_state  <= DP_BWD0;
                        end
                    end else if (mom_start) begin
                        dp_sub_wait <= 1'b0;
                        dp_ram_wait <= 1'b0;
                        mom_sat_r   <= 1'b0;
                        if (NUM_LAYERS == 2) begin
                            /* verilator lint_off WIDTHEXPAND */
                            opt_idx    <= W0_DEPTH[W_ADDR_W-1:0];
                            /* verilator lint_on WIDTHEXPAND */
                            dp_phase_b <= 1'b0;
                            dp_state   <= DP_MOM;
                        end else if (USE_BIAS != 0) begin
                            opt_idx    <= 16'd0;
                            dp_phase_b <= 1'b1;
                            dp_state   <= DP_MOM;
                        end else begin
                            mom_done_r <= 1'b1;
                        end
                    end else if (opt_start) begin
                        dp_sub_wait <= 1'b0;
                        dp_ram_wait <= 1'b0;
                        opt_sat_r   <= 1'b0;
                        opt_zero_r  <= 16'd0;
                        opt_wchg_r  <= 16'd0;
                        if (NUM_LAYERS == 2) begin
                            /* verilator lint_off WIDTHEXPAND */
                            opt_idx    <= W0_DEPTH[W_ADDR_W-1:0];
                            /* verilator lint_on WIDTHEXPAND */
                            dp_phase_b <= 1'b0;
                            dp_state   <= DP_OPT;
                        end else if (USE_BIAS != 0) begin
                            opt_idx    <= 16'd0;
                            dp_phase_b <= 1'b1;
                            dp_state   <= DP_OPT;
                        end else begin
                            opt_done_r <= 1'b1;
                        end
                    end
                end

                DP_FWD0: begin
                    if (f0_act_v && f0_act_r) begin
                        if (dp_idx == IN_DIM[15:0] - 16'd1) begin
                            f0_act_v <= 1'b0;
                        end else begin
                            dp_idx   <= dp_idx + 16'd1;
                            f0_act_d <= x_ram_rdata;
                            f0_clr   <= 1'b0;
                            f0_last  <= ((dp_idx + 16'd1) == (IN_DIM[15:0] - 16'd1));
                        end
                    end
                    if (NUM_LAYERS == 2) begin
                        if (f0_out_v && f0_sat) begin
                            fwd_sat_r <= 1'b1;
                        end
                        if (r0_out_v && r0_out_r) begin
                            h0_buf[dp_out_idx] <= r0_out_d;
                            if (dp_out_idx == OUT0[15:0] - 16'd1) begin
                                dp_idx     <= 16'd0;
                                dp_out_idx <= 16'd0;
                                f1_act_v   <= 1'b1;
                                f1_act_d   <= (dp_out_idx == 16'd0) ? r0_out_d : h0_buf[0];
                                f1_clr     <= 1'b1;
                                f1_last    <= (HIDDEN_DIM == 1);
                                dp_state   <= DP_FWD1;
                            end else begin
                                dp_out_idx <= dp_out_idx + 16'd1;
                            end
                        end
                    end else begin
                        if (f0_out_v && f0_out_r) begin
                            if (f0_sat) fwd_sat_r <= 1'b1;
                            pred_buf[dp_out_idx] <= f0_out_d;
                            if (dp_out_idx == OUT_DIM[15:0] - 16'd1) begin
                                fwd_done_r      <= 1'b1;
                                dp_out_idx      <= 16'd0;
                                fwd_out_valid_r <= 1'b1;
                                fwd_out_data_r  <= (dp_out_idx == 16'd0) ? f0_out_d : pred_buf[0];
                                dp_state        <= DP_EMIT_PRED;
                            end else begin
                                dp_out_idx <= dp_out_idx + 16'd1;
                            end
                        end
                    end
                end

                DP_FWD1: begin
                    if (f1_act_v && f1_act_r) begin
                        if (dp_idx == HIDDEN_DIM[15:0] - 16'd1) begin
                            f1_act_v <= 1'b0;
                        end else begin
                            dp_idx   <= dp_idx + 16'd1;
                            f1_act_d <= h0_buf[dp_idx + 16'd1];
                            f1_clr   <= 1'b0;
                            f1_last  <= ((dp_idx + 16'd1) == (HIDDEN_DIM[15:0] - 16'd1));
                        end
                    end
                    if (f1_out_v && f1_out_r) begin
                        if (f1_sat) fwd_sat_r <= 1'b1;
                        pred_buf[dp_out_idx] <= f1_out_d;
                        if (dp_out_idx == OUT_DIM[15:0] - 16'd1) begin
                            fwd_done_r      <= 1'b1;
                            dp_out_idx      <= 16'd0;
                            fwd_out_valid_r <= 1'b1;
                            fwd_out_data_r  <= (dp_out_idx == 16'd0) ? f1_out_d : pred_buf[0];
                            dp_state        <= DP_EMIT_PRED;
                        end else begin
                            dp_out_idx <= dp_out_idx + 16'd1;
                        end
                    end
                end

                DP_EMIT_PRED: begin
                    if (fwd_out_valid_r && fwd_out_ready) begin
                        if (dp_out_idx == OUT_DIM[15:0] - 16'd1) begin
                            dp_state <= DP_IDLE;
                        end else begin
                            dp_out_idx      <= dp_out_idx + 16'd1;
                            fwd_out_valid_r <= 1'b1;
                            fwd_out_data_r  <= pred_buf[dp_out_idx + 16'd1];
                        end
                    end
                end

                DP_LOSS: begin
                    if (lg_p_v && lg_p_r && lg_t_v && lg_t_r) begin
                        if (dp_idx == OUT_DIM[15:0] - 16'd1) begin
                            lg_p_v <= 1'b0;
                            lg_t_v <= 1'b0;
                        end else begin
                            dp_idx  <= dp_idx + 16'd1;
                            lg_p_d  <= pred_buf[dp_idx + 16'd1];
                            lg_t_d  <= y_buf[dp_idx + 16'd1];
                            lg_last <= ((dp_idx + 16'd1) == (OUT_DIM[15:0] - 16'd1));
                        end
                    end
                    if (lg_g_v) begin
                        lgrad_buf[dp_out_idx] <= lg_g_d;
                        dp_out_idx            <= dp_out_idx + 16'd1;
                        if (abs_lg_g > bwd_gmax_r) bwd_gmax_r <= abs_lg_g;
                        if (lg_sat) loss_in_sat_r <= 1'b1;
                    end
                    if (lg_l_v) begin
                        loss_in_valid_r <= 1'b1;
                        loss_in_data_r  <= lg_l_d;
                        if (lg_sat) loss_in_sat_r <= 1'b1;
                        dp_state        <= DP_IDLE;
                    end
                end

                DP_BWD1: begin
                    if (b1_act_v && b1_act_r) begin
                        if (dp_idx == HIDDEN_DIM[15:0] - 16'd1) b1_act_v <= 1'b0;
                        else begin
                            dp_idx   <= dp_idx + 16'd1;
                            b1_act_d <= h0_buf[dp_idx + 16'd1];
                        end
                    end
                    if (b1_gout_v && b1_gout_r) begin
                        if (dp_out_idx == OUT_DIM[15:0] - 16'd1) b1_gout_v <= 1'b0;
                        else begin
                            dp_out_idx <= dp_out_idx + 16'd1;
                            b1_gout_d  <= lgrad_buf[dp_out_idx + 16'd1];
                            b1_last    <= ((dp_out_idx + 16'd1) == (OUT_DIM[15:0] - 16'd1));
                        end
                    end
                    if (b1_wg_v) begin
                        wg1_buf[dp_wg_idx] <= b1_wg_d;
                        dp_wg_idx          <= dp_wg_idx + 16'd1;
                        if (b1_sat) bwd_sat_r <= 1'b1;
                    end
                    if (b1_gin_v) begin
                        dp_gin_idx <= dp_gin_idx + 16'd1;
                        if (b1_sat) bwd_sat_r <= 1'b1;
                    end
                    if (rg0_out_v) begin
                        g0_buf[dp_gin_idx - 16'd1] <= rg0_out_d;
                        if (abs_rg0 > bwd_gmax_r) bwd_gmax_r <= abs_rg0;
                        if ((dp_gin_idx - 16'd1) == (HIDDEN_DIM[15:0] - 16'd1) && !dp_bwd1_sent) begin
                            dp_bwd1_sent <= 1'b1;
                            dp_idx       <= 16'd0;
                            dp_out_idx   <= 16'd0;
                            dp_wg_idx    <= 16'd0;
                            dp_gin_idx   <= 16'd0;
                            b0_act_v     <= 1'b1;
                            b0_act_d     <= x_ram_rdata;
                            b0_gout_v    <= 1'b1;
                            b0_gout_d    <= (dp_gin_idx == 16'd1) ? rg0_out_d : g0_buf[0];
                            b0_last      <= (OUT0 == 1);
                            dp_state     <= DP_BWD0;
                        end
                    end
                end

                DP_BWD0: begin
                    if (b0_act_v && b0_act_r) begin
                        if (dp_idx == IN_DIM[15:0] - 16'd1) b0_act_v <= 1'b0;
                        else begin
                            dp_idx   <= dp_idx + 16'd1;
                            b0_act_d <= x_ram_rdata;
                        end
                    end
                    if (b0_gout_v && b0_gout_r) begin
                        if (dp_out_idx == OUT0[15:0] - 16'd1) b0_gout_v <= 1'b0;
                        else begin
                            dp_out_idx <= dp_out_idx + 16'd1;
                            b0_gout_d  <= (NUM_LAYERS == 2)
                                ? g0_buf[dp_out_idx + 16'd1]
                                : lgrad_buf[dp_out_idx + 16'd1];
                            b0_last    <= ((dp_out_idx + 16'd1) == (OUT0[15:0] - 16'd1));
                        end
                    end
                    if (b0_wg_v && b0_wg_r) begin
                        b0_wg_st       <= 2'd1;
                        wg0_cur_g      <= b0_wg_d;
                        /* verilator lint_off WIDTHTRUNC */
                        /* verilator lint_off WIDTHEXPAND */
                        w_sh_rd_bank_q <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (dp_wg_idx >> TW_BADDR_W);
                        vw_rd_bank_q   <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (dp_wg_idx >> TW_BADDR_W);
                        /* verilator lint_on WIDTHEXPAND */
                        /* verilator lint_on WIDTHTRUNC */
                        if (b0_sat) bwd_sat_r <= 1'b1;
                    end
                    if (b0_wg_st == 2'd1) begin
                        /* verilator lint_off WIDTHEXPAND */
                        if (use_momentum) begin
                            mom_in_v <= 1'b1;
                            mom_in_m <= (TW_NBANKS == 1) ? $signed(vw_rdata[0]) : $signed(vw_rdata[vw_rd_bank_q]);
                            mom_in_g <= wg0_cur_g;
                            mom_frz  <= freeze || eff_fmask[0];
                            w0_cur_w <= (TW_NBANKS == 1) ? $signed(w_sh_rdata[0]) : $signed(w_sh_rdata[w_sh_rd_bank_q]);
                            b0_wg_st <= 2'd2;
                        end else begin
                            sgd_p_v  <= 1'b1;
                            sgd_w_in <= (TW_NBANKS == 1) ? $signed(w_sh_rdata[0]) : $signed(w_sh_rdata[w_sh_rd_bank_q]);
                            sgd_m_in <= {OPT_STATE_WIDTH{1'b0}};
                            sgd_g_in <= wg0_cur_g;
                            sgd_frz  <= freeze || eff_fmask[0];
                            b0_wg_st <= 2'd3;
                        end
                        /* verilator lint_on WIDTHEXPAND */
                    end else if (b0_wg_st == 2'd2 && mom_out_v) begin
                        if (mom_out_sat) mom_sat_r <= 1'b1;
                        /* verilator lint_off WIDTHEXPAND */
                        sgd_m_v  <= 1'b1;
                        sgd_w_in <= w0_cur_w;
                        sgd_m_in <= $signed(mom_out_m);
                        sgd_g_in <= wg0_cur_g;
                        sgd_frz  <= freeze || eff_fmask[0];
                        b0_wg_st <= 2'd3;
                        /* verilator lint_on WIDTHEXPAND */
                    end else if (b0_wg_st == 2'd3 && (use_momentum ? sgd_m_ov : sgd_p_ov)) begin
                        if (use_momentum ? sgd_m_sat : sgd_p_sat) opt_sat_r <= 1'b1;
                        dp_w_data  <= use_momentum ? sgd_m_ow : sgd_p_ow;
                        dp_w0_wr   <= 1'b1;
                        dp_w0_addr <= dp_wg_idx[W0_ADDR_W-1:0];
                        dp_wg_idx  <= dp_wg_idx + 16'd1;
                        b0_wg_st   <= 2'd0;
                    end
                    if (b0_gin_v) begin
                        dp_gin_idx <= dp_gin_idx + 16'd1;
                        if (b0_sat) bwd_sat_r <= 1'b1;
                        if (dp_gin_idx == (IN_DIM[15:0] - 16'd1)) begin
                            b0_gin_done_q <= 1'b1;
                        end
                    end
                    if ((b0_gin_done_q || (b0_gin_v && (dp_gin_idx == (IN_DIM[15:0] - 16'd1)))) && (dp_wg_idx == W0_DEPTH[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0]) && !b0_wg_busy) begin
                        b0_gin_done_q <= 1'b0;
                        bwd_done_r    <= 1'b1;
                        dp_state      <= DP_IDLE;
                    end
                end

                DP_MOM: begin
                    if (!dp_sub_wait) begin
                        if (!dp_phase_b && !dp_ram_wait) begin
                            dp_ram_wait   <= 1'b1;
                            /* verilator lint_off WIDTHTRUNC */
                            /* verilator lint_off WIDTHEXPAND */
                            vw_rd_bank_q  <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (opt_idx >> TW_BADDR_W);
                            /* verilator lint_on WIDTHEXPAND */
                            /* verilator lint_on WIDTHTRUNC */
                        end else begin
                            dp_ram_wait <= 1'b0;
                            dp_sub_wait <= 1'b1;
                            mom_in_v    <= 1'b1;
                            if (!dp_phase_b) begin
                                /* verilator lint_off WIDTHEXPAND */
                                mom_in_m <= (TW_NBANKS == 1) ? $signed(vw_rdata[0]) : $signed(vw_rdata[vw_rd_bank_q]);
                                if (opt_idx < W0_DEPTH[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0]) begin
                                    mom_in_g <= {GRAD_WIDTH{1'b0}};
                                    mom_frz  <= opt_freeze || eff_fmask[0];
                                end else begin
                                    /* verilator lint_off WIDTHTRUNC */
                                    mom_in_g <= wg1_buf[opt_idx - W0_DEPTH[15:0]];
                                    /* verilator lint_on WIDTHTRUNC */
                                    mom_frz  <= opt_freeze || eff_fmask_2b[1];
                                end
                                /* verilator lint_on WIDTHEXPAND */
                            end else begin
                            mom_in_m <= vb_mem[opt_idx[B_ADDR_W-1:0]];
                            if (opt_idx < OUT0[15:0]) begin
                                /* verilator lint_off WIDTHTRUNC */
                                mom_in_g <= (NUM_LAYERS == 2) ? g0_buf[opt_idx[B0_ADDR_W-1:0]] : lgrad_buf[opt_idx[B0_ADDR_W-1:0]];
                                /* verilator lint_on WIDTHTRUNC */
                                mom_frz  <= opt_freeze || eff_fmask[0];
                            end else begin
                                /* verilator lint_off WIDTHTRUNC */
                                mom_in_g <= lgrad_buf[opt_idx - OUT0[15:0]];
                                /* verilator lint_on WIDTHTRUNC */
                                mom_frz  <= opt_freeze || eff_fmask_2b[1];
                            end
                        end
                        end
                    end else if (mom_out_v) begin
                        dp_sub_wait <= 1'b0;
                        if (mom_out_sat) mom_sat_r <= 1'b1;
                        if (!dp_phase_b) begin
                            if (opt_idx == TOTAL_W[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0] - {{((W_ADDR_W > 16 ? W_ADDR_W : 16)-1){1'b0}}, 1'b1}) begin
                                if (USE_BIAS != 0) begin
                                    dp_phase_b <= 1'b1;
                                    opt_idx    <= 16'd0;
                                end else begin
                                    mom_done_r <= 1'b1;
                                    dp_state   <= DP_IDLE;
                                end
                            end else begin
                                opt_idx <= opt_idx + 16'd1;
                            end
                        end else begin
                            vb_mem[opt_idx[B_ADDR_W-1:0]] <= $signed(mom_out_m);
                            if (opt_idx == TOTAL_B[15:0] - 16'd1) begin
                                mom_done_r <= 1'b1;
                                dp_state   <= DP_IDLE;
                            end else begin
                                opt_idx <= opt_idx + 16'd1;
                            end
                        end
                    end
                end

                DP_OPT: begin
                    if (!dp_sub_wait) begin
                        if (!dp_phase_b && !dp_ram_wait) begin
                            dp_ram_wait    <= 1'b1;
                            /* verilator lint_off WIDTHTRUNC */
                            /* verilator lint_off WIDTHEXPAND */
                            w_sh_rd_bank_q <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (opt_idx >> TW_BADDR_W);
                            vw_rd_bank_q   <= (TW_NBANKS == 1) ? {TW_BANK_SEL_W{1'b0}} : (opt_idx >> TW_BADDR_W);
                            /* verilator lint_on WIDTHEXPAND */
                            /* verilator lint_on WIDTHTRUNC */
                        end else begin
                            dp_ram_wait <= 1'b0;
                            dp_sub_wait <= 1'b1;
                            if (use_momentum) sgd_m_v <= 1'b1; else sgd_p_v <= 1'b1;
                            if (!dp_phase_b) begin
                                /* verilator lint_off WIDTHEXPAND */
                                sgd_w_in <= (TW_NBANKS == 1) ? $signed(w_sh_rdata[0]) : $signed(w_sh_rdata[w_sh_rd_bank_q]);
                                sgd_m_in <= (TW_NBANKS == 1) ? $signed(vw_rdata[0]) : $signed(vw_rdata[vw_rd_bank_q]);
                                if (opt_idx < W0_DEPTH[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0]) begin
                                    sgd_g_in <= {GRAD_WIDTH{1'b0}};
                                    sgd_frz  <= opt_freeze || eff_fmask[0];
                                end else begin
                                    /* verilator lint_off WIDTHTRUNC */
                                    sgd_g_in <= wg1_buf[opt_idx - W0_DEPTH[15:0]];
                                    /* verilator lint_on WIDTHTRUNC */
                                    sgd_frz  <= opt_freeze || eff_fmask_2b[1];
                                end
                                /* verilator lint_on WIDTHEXPAND */
                            end else begin
                            sgd_w_in <= b_shadow[opt_idx[B_ADDR_W-1:0]];
                            sgd_m_in <= vb_mem[opt_idx[B_ADDR_W-1:0]];
                            if (opt_idx < OUT0[15:0]) begin
                                /* verilator lint_off WIDTHTRUNC */
                                sgd_g_in <= (NUM_LAYERS == 2) ? g0_buf[opt_idx[B0_ADDR_W-1:0]] : lgrad_buf[opt_idx[B0_ADDR_W-1:0]];
                                /* verilator lint_on WIDTHTRUNC */
                                sgd_frz  <= opt_freeze || eff_fmask[0];
                            end else begin
                                /* verilator lint_off WIDTHTRUNC */
                                sgd_g_in <= lgrad_buf[opt_idx - OUT0[15:0]];
                                /* verilator lint_on WIDTHTRUNC */
                                sgd_frz  <= opt_freeze || eff_fmask_2b[1];
                            end
                        end
                        end
                    end else if (use_momentum ? sgd_m_ov : sgd_p_ov) begin : blk_opt_done
                        reg [WEIGHT_WIDTH-1:0] w_new_v;
                        reg                    sat_new_v;
                        w_new_v   = use_momentum ? sgd_m_ow : sgd_p_ow;
                        sat_new_v = use_momentum ? sgd_m_sat : sgd_p_sat;
                        dp_sub_wait <= 1'b0;
                        if (sat_new_v) opt_sat_r <= 1'b1;
                        if (w_new_v == sgd_w_in) opt_zero_r <= opt_zero_r + 16'd1;
                        else opt_wchg_r <= opt_wchg_r + 16'd1;

                        if (!dp_phase_b) begin
                            dp_w_data <= w_new_v;
                            if (opt_idx < W0_DEPTH[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0]) begin
                                dp_w0_wr   <= 1'b1;
                                dp_w0_addr <= opt_idx[W0_ADDR_W-1:0];
                            end else if (NUM_LAYERS == 2) begin : blk_opt_w1
                                /* verilator lint_off UNUSEDSIGNAL */
                                reg [15:0] w1_off_o;
                                /* verilator lint_on UNUSEDSIGNAL */
                                w1_off_o   = opt_idx - W0_DEPTH[15:0];
                                dp_w1_wr   <= 1'b1;
                                dp_w1_addr <= w1_off_o[W1_ADDR_W-1:0];
                            end
                            if (opt_idx == TOTAL_W[(W_ADDR_W > 16 ? W_ADDR_W : 16)-1:0] - {{((W_ADDR_W > 16 ? W_ADDR_W : 16)-1){1'b0}}, 1'b1}) begin
                                if (USE_BIAS != 0) begin
                                    dp_phase_b <= 1'b1;
                                    opt_idx    <= 16'd0;
                                end else begin
                                    opt_done_r <= 1'b1;
                                    dp_state   <= DP_IDLE;
                                end
                            end else begin
                                opt_idx <= opt_idx + 16'd1;
                            end
                        end else begin
                            b_shadow[opt_idx[B_ADDR_W-1:0]] <= $signed(w_new_v);
                            dp_b_data <= w_new_v;
                            if (opt_idx < OUT0[15:0]) begin
                                dp_b0_wr   <= 1'b1;
                                dp_b0_addr <= opt_idx[B0_ADDR_W-1:0];
                            end else if (NUM_LAYERS == 2) begin : blk_opt_b1
                                /* verilator lint_off UNUSEDSIGNAL */
                                reg [15:0] b1_off_o;
                                /* verilator lint_on UNUSEDSIGNAL */
                                b1_off_o   = opt_idx - OUT0[15:0];
                                dp_b1_wr   <= 1'b1;
                                dp_b1_addr <= b1_off_o[B1_ADDR_W-1:0];
                            end
                            if (opt_idx == TOTAL_B[15:0] - 16'd1) begin
                                opt_done_r <= 1'b1;
                                dp_state   <= DP_IDLE;
                            end else begin
                                opt_idx <= opt_idx + 16'd1;
                            end
                        end
                    end
                end

                default: dp_state <= DP_IDLE;
            endcase
            /* verilator lint_on WIDTHTRUNC */
        end
    end

endmodule
