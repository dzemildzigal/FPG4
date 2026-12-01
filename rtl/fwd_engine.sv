// fwd_engine.sv
//
// The whole forward engine of one layer, wired from the blocks below it. This file adds NO arithmetic and no
// memory of its own: it is the descriptor registers, the four instantiations, and the bus that joins them.
//
// WHAT A LAYER RUN IS. The tile memory holds the encoded weights and the encoded activation of one layer. The
// descriptor says how many blocks along the reduction axis, how many output elements, how many input rows, and
// where the two areas start. `start` begins the walk, the sequencer reads the tile memory five blocks per step,
// the four lanes reduce sixteen multiplies each, the accumulators land in the store, and `done` says the layer is
// finished. `o_req` then reads the store back through the bias and out.
//
// THE DESCRIPTOR IS FIVE REGISTERS AND NOT A STRUCTURE IN MEMORY. A memory descriptor is the next step, and it
// belongs with the DMA that fetches it, not here. These five are what such a fetch would load.
`timescale 1ns/1ps

module fwd_engine
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 10,
    parameter int unsigned DEPTH = 1024,
    parameter int unsigned LANES = 4,
    parameter scale_fmt_e FMT    = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40   // the point the case's vectors were computed at
)(
    input  logic                    clk,
    input  logic                    clr,

    // the store arrives as a byte stream, seventeen beats per block, through the bridge
    input  logic                    s_valid,
    input  logic [7:0]              s_data,
    output logic                    s_ready,
    input  logic [AW-1:0]           base_addr,
    output logic [31:0]             words_loaded,

    // the descriptor
    input  logic [7:0]              d_kb,
    input  logic [7:0]              d_n,
    input  logic [7:0]              d_m,
    input  logic [AW-1:0]           d_ac_base,
    input  logic [AW-1:0]           d_wc_base,
    input  logic                    start,
    output logic                    busy,
    output logic                    done,

    // the bias, loaded by the processing system, four elements per address
    input  logic                    bw_en,
    input  logic [AW-1:0]           bw_addr,
    input  logic signed [ACC_W-1:0] bw_data[LANES],

    // the way out
    input  logic                    o_req,
    input  logic [AW-1:0]           o_addr,
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr_out,
    output logic signed [ACC_W-1:0] o_data[LANES],
    output logic [7:0]              fires,      // how many fires the sequencer issued, for the bench
    output logic [2:0]              phase,      // the sequencer phase, for the bench
    output logic                    acc_we_seen // one pulse per accumulator write, for the bench
);

    // ------------------------------------------------------------------ the tile memory and its loader
    logic          wr_en;
    logic [AW-1:0] wr_addr;
    payload_t      wr_block[BLOCK];
    scale_t        wr_scale;

    logic          rd_en;
    logic [AW-1:0] rd_addr;
    payload_t      rd_block[BLOCK];
    scale_t        rd_scale;

    dma_bridge #(.AW(AW)) u_bridge (
        .clk(clk), .clr(clr), .base_addr(base_addr), .s_valid(s_valid), .s_data(s_data), .s_ready(s_ready),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale), .words(words_loaded));

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_tile (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_block(rd_block), .rd_scale(rd_scale));

    // ------------------------------------------------------------------ the lanes and the sequencer
    logic                     lane_clr, lane_valid, acc_valid;
    payload_t                 ia[LANES][BLOCK];
    payload_t                 iw[LANES][BLOCK];
    scale_t                   sc_a[LANES];
    scale_t                   sc_w[LANES];
    logic signed [ACC_W-1:0]  acc[LANES];
    logic                     ovf[LANES];
    logic                     nan[LANES];

    logic          acc_we;
    logic [AW-1:0] acc_addr;

    forward_seq #(.LANES(LANES), .AW(AW)) u_seq (
        .clk(clk), .clr(clr), .start(start), .kb_count(d_kb), .n_count(d_n), .m_count(d_m),
        .ac_base(d_ac_base), .wc_base(d_wc_base), .rd_en(rd_en), .rd_addr(rd_addr),
        .rd_block(rd_block), .rd_scale(rd_scale), .lane_clr(lane_clr), .lane_valid(lane_valid),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w), .acc_valid(acc_valid),
        .acc_we(acc_we), .acc_addr(acc_addr), .busy(busy), .done(done), .fires(fires), .phase(phase));

    lane_array #(.FMT(FMT), .P_EXP(P_EXP), .LANES(LANES)) u_lanes (
        .clk(clk), .clr(lane_clr), .in_valid(lane_valid), .ia(ia), .iw(iw),
        .sc_a(sc_a), .sc_w(sc_w), .acc(acc), .ovf(ovf), .nan(nan), .acc_valid(acc_valid));

    // ------------------------------------------------------------------ the accumulator store and the bias
    logic signed [ACC_W-1:0] acc_rd[LANES];
    logic signed [ACC_W-1:0] bias_rd[LANES];

    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(DEPTH)) u_acc (
        .clk(clk), .wr_en(acc_we), .wr_addr(acc_addr), .wr_data(acc), .rd_en(o_req), .rd_addr(o_addr),
        .rd_data(acc_rd));

    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(DEPTH)) u_bias (
        .clk(clk), .wr_en(bw_en), .wr_addr(bw_addr), .wr_data(bw_data), .rd_en(o_req), .rd_addr(o_addr),
        .rd_data(bias_rd));

    assign acc_we_seen = acc_we;

    // ------------------------------------------------------------------ the way out
    // The two stores answer one clock after `o_req`, so out_path is told to look one clock after the request.
    logic req_d;
    always_ff @(posedge clk) begin
        if (clr) req_d <= 1'b0;
        else     req_d <= o_req;
    end

    out_path #(.AW(AW), .LANES(LANES)) u_out (
        .clk(clk), .clr(clr), .req(req_d), .req_addr(o_addr), .bias(bias_rd), .acc(acc_rd),
        .o_valid(o_valid), .o_addr(o_addr_out), .o_data(o_data));

endmodule
