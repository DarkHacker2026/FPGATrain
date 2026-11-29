// SPDX-License-Identifier: CERN-OHL-P-2.0
// Parameterized circular replay buffer with explicit address read and
// deterministic LFSR random sampling (read-first collision semantics).

module ft_replay_buf #(
    parameter DEPTH        = 16,
    parameter SAMPLE_WIDTH = 16,
    parameter ADDR_WIDTH   = 5,
    parameter [31:0] SEED  = 32'h0000A5A5,
    parameter LFSR_WIDTH   = 16
) (
    input  wire                    clk,
    input  wire                    rst,

    input  wire                    wr_valid,
    output wire                    wr_ready,
    input  wire [SAMPLE_WIDTH-1:0] wr_data,

    input  wire                    rd_req_valid,
    output wire                    rd_req_ready,
    input  wire [ADDR_WIDTH-1:0]   rd_addr,
    input  wire                    rd_rand,

    output wire                    rd_valid,
    input  wire                    rd_ready,
    output reg  [SAMPLE_WIDTH-1:0] rd_data,

    output wire                    count_valid,
    input  wire                    count_ready,
    output wire [ADDR_WIDTH-1:0]   count,

    input  wire                    clear,
    output wire                    full,
    output wire                    empty
);

    localparam integer PTR_W  = (DEPTH <= 1) ? 1 : $clog2(DEPTH);
    localparam integer PROD_W = LFSR_WIDTH + ADDR_WIDTH;

    reg [SAMPLE_WIDTH-1:0] mem [0:DEPTH-1];
    reg [PTR_W-1:0]        head_ptr;
    reg [PTR_W-1:0]        wr_ptr;
    reg [ADDR_WIDTH-1:0]   count_q;
    reg                    rd_valid_q;

    /* verilator lint_off UNUSEDSIGNAL */
    wire                  lfsr_valid;
    wire [LFSR_WIDTH-1:0] lfsr_word;
    wire                  _unused_cnt_rdy = count_ready;
    /* verilator lint_on UNUSEDSIGNAL */

    wire rd_req_accept;
    wire lfsr_step = rd_req_accept && rd_rand;

    ft_lfsr #(
        .LFSR_WIDTH(LFSR_WIDTH),
        .SEED(SEED)
    ) u_lfsr (
        .clk(clk),
        .rst(rst),
        .seed_load(1'b0),
        .seed_val({LFSR_WIDTH{1'b0}}),
        .word_valid(lfsr_valid),
        .word_ready(lfsr_step),
        .rand_out(lfsr_word)
    );

    assign count       = count_q;
    assign count_valid = ~rst;
    assign full        = (count_q == DEPTH[ADDR_WIDTH-1:0]);
    assign empty       = (count_q == {ADDR_WIDTH{1'b0}});
    assign wr_ready    = (~rst) && (~clear);
    assign rd_req_ready = (~rst) && (~clear) && (~empty) && ((~rd_valid_q) || rd_ready);
    assign rd_valid    = rd_valid_q;

    assign rd_req_accept = rd_req_valid && rd_req_ready;
    wire wr_accept       = wr_valid && wr_ready;

    // Deterministic LFSR index: (lfsr_word * count) >> LFSR_WIDTH at width LFSR_WIDTH + ADDR_WIDTH
    /* verilator lint_off UNUSEDSIGNAL */
    wire [PROD_W-1:0] rand_prod = {{ADDR_WIDTH{1'b0}}, lfsr_word} * {{LFSR_WIDTH{1'b0}}, count_q};
    wire [ADDR_WIDTH-1:0] rand_off = rand_prod[PROD_W-1:LFSR_WIDTH];
    wire [ADDR_WIDTH-1:0] sel_off  = rd_rand ? rand_off : rd_addr;
    wire [31:0] head_32  = {{(32-PTR_W){1'b0}}, head_ptr};
    wire [31:0] off_32   = {{(32-ADDR_WIDTH){1'b0}}, sel_off} % DEPTH;
    wire [31:0] sum_32   = head_32 + off_32;
    wire [31:0] rd_idx32 = (sum_32 >= DEPTH) ? (sum_32 - DEPTH) : sum_32;
    wire [PTR_W-1:0] rd_idx = rd_idx32[PTR_W-1:0];

    wire [PTR_W-1:0] wr_ptr_next = ({{(32-PTR_W){1'b0}}, wr_ptr} == (DEPTH - 1))
        ? {PTR_W{1'b0}}
        : (wr_ptr + {{(PTR_W-1){1'b0}}, 1'b1});
    wire [PTR_W-1:0] head_ptr_next = ({{(32-PTR_W){1'b0}}, head_ptr} == (DEPTH - 1))
        ? {PTR_W{1'b0}}
        : (head_ptr + {{(PTR_W-1){1'b0}}, 1'b1});
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk) begin
        if (rst) begin
            head_ptr   <= {PTR_W{1'b0}};
            wr_ptr     <= {PTR_W{1'b0}};
            count_q    <= {ADDR_WIDTH{1'b0}};
            rd_valid_q <= 1'b0;
            rd_data    <= {SAMPLE_WIDTH{1'b0}};
        end else if (clear) begin
            head_ptr   <= {PTR_W{1'b0}};
            wr_ptr     <= {PTR_W{1'b0}};
            count_q    <= {ADDR_WIDTH{1'b0}};
            rd_valid_q <= 1'b0;
        end else begin
            if (rd_valid_q && rd_ready) begin
                rd_valid_q <= 1'b0;
            end

            // Read-first semantics: read uses pre-write mem and pre-write pointers
            if (rd_req_accept) begin
                rd_valid_q <= 1'b1;
                rd_data    <= mem[rd_idx];
            end

            if (wr_accept) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr      <= wr_ptr_next;
                if (full) begin
                    head_ptr <= head_ptr_next;
                end else begin
                    count_q <= count_q + {{(ADDR_WIDTH-1){1'b0}}, 1'b1};
                end
            end
        end
    end

endmodule
