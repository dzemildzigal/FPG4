`timescale 1ns/1ps

// engine_core: THE heart of the machine, one instance. A half-open walker, four lanes and one accumulator store.
//
// ONE WALKER, TWO ADDRESS FORMS. `forward_seq` carries the forward pass's 1-D block blocking and the training
// 16x16 tiled blocking, selected by `st_mode`. The lanes are the same four lanes in both cases and the accumulator
// store is the same store. The forward pass is what the engine does; training is this heart PLUS the mechanisms the
// parent attaches to it (tile encoder, gradient window, record writers, optimizer).
//
// The parent owns the tile memory and feeds the walker its five blocks per fire (`rd_*`). The parent also drives the
// accumulator's read side (`as_rd_en`, `as_rd_addr`); the walker writes it.
//
// NO ARITHMETIC LIVES HERE. Every line is a wire or a register of the three gated blocks below.

module engine_core
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT = SCALE_UE6M2,
    parameter int unsigned LANES = 4,
    parameter int unsigned AW = 15,
    parameter int unsigned ACC_DEPTH = 2048
)(
    input  logic                     clk,
    input  logic                     clr,

    // ---- the walk's description
    input  logic                     start,
    input  logic [7:0]               kb_count,
    input  logic [7:0]               n_count,
    input  logic [7:0]               m_count,
    input  logic [AW-1:0]            ac_base,
    input  logic [AW-1:0]            wc_base,
    input  logic                     w_swap,
    input  logic                     w_stream,
    input  logic [31:0]              wbuf_loaded,
    input  logic [AW-1:0]            w_nst_in,
    input  logic                     st_mode,
    input  logic [AW-1:0]            ac_blk_st,
    input  logic [AW-1:0]            ac_row_st,
    input  logic [AW-1:0]            w_blk_st,
    input  logic [AW-1:0]            w_col_st,
    input  logic [AW-1:0]            ac_grp_st,
    input  logic [AW-1:0]            w_grp_st,
    input  logic [AW-1:0]            acc_base,
    input  logic signed [8:0]        p_exp,

    // ---- the store read port (the parent owns the memory)
    output logic                     rd_en,
    output logic [AW-1:0]            rd_addr_a,
    output logic [AW-1:0]            rd_addr_w[LANES],
    input  payload_t                 rd_block_a[BLOCK],
    input  scale_t                   rd_scale_a,
    input  payload_t                 rd_block_w[LANES][BLOCK],
    input  scale_t                   rd_scale_w[LANES],

    // ---- the fire tap (counting and debug taps read these)
    output logic                     lane_clr,
    output logic                     lane_valid,
    output logic                     lane_last,
    output payload_t                 ia[LANES][BLOCK],
    output payload_t                 iw[LANES][BLOCK],
    output scale_t                   sc_a[LANES],
    output scale_t                   sc_w[LANES],

    // ---- the lanes' answer tap (the collector or the answer store uses it)
    output logic signed [ACC_W-1:0]  acc[LANES],
    output logic                     ovf[LANES],
    output logic                     nan[LANES],
    output logic                     acc_valid,
    output logic                     acc_we,
    output logic [AW-1:0]            acc_addr,

    // ---- the accumulator's read side
    input  logic                     as_rd_en,
    input  logic [AW-1:0]            as_rd_addr,
    output logic signed [ACC_W-1:0]  as_rd_data[LANES],

    output logic                     busy,
    output logic                     done,
    output logic [7:0]               fires,
    output logic [2:0]               phase,
    output logic                     super_done
);

    logic                     acc_last;

    forward_seq #(.LANES(LANES), .AW(AW)) u_seq (
        .clk(clk), .clr(clr), .start(start),
        .kb_count(kb_count), .n_count(n_count), .m_count(m_count),
        .ac_base(ac_base), .wc_base(wc_base),
        .w_swap(w_swap), .w_stream(w_stream), .w_nst_in(w_nst_in), .wbuf_loaded(wbuf_loaded),
        .st_mode(st_mode), .ac_blk_st(ac_blk_st), .ac_row_st(ac_row_st),
        .w_blk_st(w_blk_st), .w_col_st(w_col_st), .ac_grp_st(ac_grp_st), .w_grp_st(w_grp_st),
        .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
        .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a),
        .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
        .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .acc_last(acc_last), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base(acc_base),
        .busy(busy), .done(done), .fires(fires), .phase(phase), .super_done(super_done));

    lane_array #(.FMT(FMT), .LANES(LANES)) u_lanes (
        .clk(clk), .clr(lane_clr), .in_valid(lane_valid), .in_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w), .p_exp(p_exp),
        .acc(acc), .ovf(ovf), .nan(nan), .acc_valid(acc_valid), .acc_last(acc_last));

    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(ACC_DEPTH), .DISTRIB(ACC_DEPTH <= 512)) u_acc (
        .clk(clk), .wr_en(acc_we), .wr_addr(acc_addr), .wr_data(acc),
        .rd_en(as_rd_en), .rd_addr(as_rd_addr), .rd_data(as_rd_data));

endmodule
