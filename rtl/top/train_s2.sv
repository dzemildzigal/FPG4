`timescale 1ns/1ps

// train_s2: stage-2 training top.  It wraps stage2_core and exposes the forward shell's engine ports,
// the descriptor arrays and the host window / record ports.
module train_s2
  import fpg4_pkg::*;
#(
    parameter int unsigned NLAYER = 3,
    parameter int unsigned NLW    = 2,
    parameter int unsigned BLOCK  = 16,
    parameter int unsigned LANES  = 64,
    parameter int unsigned GW     = 48,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned TAW    = 8,
    parameter int unsigned ACC_DEPTH = 2048
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     start,
    input  logic                     mode,
    input  logic [NLAYER-1:0]        rot_mask,
    input  logic                     rec_stall,

    // forward shell engine port
    input  logic                     fwd_start,
    input  logic [7:0]               fwd_kb, fwd_n, fwd_m,
    input  logic [TAW+3:0]           fwd_ac_base, fwd_wc_base,
    input  logic signed [8:0]        fwd_p,
    input  logic                     fwd_wstream,
    input  logic                     wl_start,
    input  logic [31:0]              wl_tiles,
    input  logic [7:0]               wl_kb,
    input  logic                     wl3_beat_valid,
    input  logic [63:0]              wl3_beat_data[3],
    output logic                     wl3_beat_ready,
    output logic [31:0]              wl_super_loaded,
    input  logic [14:0]              fwd_acc_base,
    input  logic                     fwd_ext_rd,
    input  logic                     ext_rd_en,
    input  logic [14:0]              ext_rd_addr,
    output logic signed [GW-1:0]     ext_rd_data[LANES],
    input  logic                     dbg_en,
    input  logic [14:0]              dbg_addr,
    output logic [71:0]              dbg_word,
    output logic                     dbg_lane_valid, dbg_acc_we,
    output logic [14:0]              dbg_acc_addr,
    output logic signed [GW-1:0]     dbg_acc0,
    output logic [31:0]              dbg_first_fire,
    output logic [7:0]               dbg_fires,
    output logic [2:0]               dbg_phase,
    output logic                     walk_busy,
    input  logic                     blk_we,
    input  logic [TAW+3:0]           blk_addr,
    input  payload_t                 blk_data[BLOCK],
    input  scale_t                   blk_scale,
    input  logic [BLOCK-1:0]         blk_msk,
    output logic                     fwd_busy, fwd_done,

    // layer descriptors
    input  logic signed [8:0]        p_z[NLAYER], p_w[NLAYER],
    input  logic [15:0]              n_img[NLAYER], n_feat[NLAYER], n_cls[NLAYER], ng_a[NLAYER],
    input  logic [15:0]              base_a[NLAYER], base_z[NLAYER], base_w[NLAYER],
    input  logic [15:0]              nrec_w[NLAYER],
    input  logic [15:0]              wv_tiles[NLAYER],
    input  logic [RAW-1:0]           rec_base[NLAYER], rec_stride[NLAYER],

    // host dZ window
    input  logic                     wn_wr_en,
    input  logic [2:0]               wn_wr_blk,
    input  logic [3:0]               wn_wr_img,
    input  logic [5:0]               wn_wr_pos,
    input  logic signed [39:0]       wn_wr_val,

    // training weight stream from the 3-port read masters and merge
    output logic                     tr_wload_start,
    output logic [31:0]              tr_wload_tiles,
    output logic [7:0]               tr_wload_kb,
    output logic [31:0]              tr_wload_base,
    output logic [31:0]              tr_wload_beats,
    output logic [31:0]              tr_wload_pbeats,
    output logic [31:0]              tr_wload_poff,
    input  logic                     tr_wbeat_valid,
    input  logic [63:0]              tr_wbeat_data[3],
    output logic                     tr_wbeat_ready,

    // record writer to rec_axi_wr
    output logic                     dwr_en,
    output logic [RAW-1:0]           dwr_addr,
    output logic [63:0]              dwr_data,

    output logic [3:0]               layer_q,
    output logic [31:0]              clocks,
    output logic                     busy,
    output logic                     done,

    // shared encoder / maximum unit, training side
    output logic                     tenc_start,
    output logic signed [8:0]        tenc_p_exp,
    output logic                     tenc_up,
    output logic signed [ACC_W-1:0]  tenc_v[BLOCK],
    output logic                     tenc_vs[BLOCK],
    output logic signed [ACC_W-1:0]  tenc_amax,
    output logic                     tenc_amax_ok,
    input  payload_t                 tenc_p[BLOCK],
    input  scale_t                   tenc_scale,
    input  logic                     tenc_clip,
    input  logic                     tenc_done,
    output logic                     tmax_start,
    output logic                     tmax_valid,
    output logic                     tmax_last,
    output logic signed [ACC_W-1:0]  tmax_v[4],
    input  logic signed [ACC_W-1:0]  tmax_mag,
    input  logic                     tmax_done
);

    logic tr_start;
    logic [NLAYER-1:0] tr_rot;
    logic [NLW:0] tr_nlayer;
    logic tr_busy, tr_done;
    logic [3:0] tr_layer;
    logic [31:0] clk_q;

    assign tr_start  = start && mode;
    assign tr_rot    = rot_mask;
    assign tr_nlayer = (NLW+1)'(NLAYER);

    stage2_core #(
        .BLOCK(BLOCK), .LANES(LANES), .AW(15), .ACC_DEPTH(ACC_DEPTH),
        .NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW), .GW(GW),
        .WL3_DATA_SHARE(1'b1)
    ) u_core (
        .clk(clk), .clr(clr),
        .fwd_start(fwd_start), .fwd_kb(fwd_kb), .fwd_n(fwd_n), .fwd_m(fwd_m),
        .fwd_ac_base(fwd_ac_base), .fwd_wc_base(fwd_wc_base), .fwd_p(fwd_p),
        .fwd_wstream(fwd_wstream), .fwd_acc_base(fwd_acc_base), .fwd_ext_rd(fwd_ext_rd),
        .ext_rd_en(ext_rd_en), .ext_rd_addr(ext_rd_addr), .ext_rd_data(ext_rd_data),
        .blk_we(blk_we), .blk_addr(blk_addr), .blk_data(blk_data), .blk_scale(blk_scale), .blk_msk(blk_msk),
        .wl_start(wl_start), .wl_tiles(wl_tiles), .wl_kb(wl_kb),
        .wl3_beat_valid(wl3_beat_valid), .wl3_beat_data(wl3_beat_data), .wl3_beat_ready(wl3_beat_ready),
        .wl_super_loaded(wl_super_loaded),
        .fwd_busy(fwd_busy), .fwd_done(fwd_done),
        .dbg_lane_valid(dbg_lane_valid), .dbg_acc_we(dbg_acc_we), .dbg_acc_addr(dbg_acc_addr),
        .dbg_acc0(dbg_acc0), .dbg_first_fire(dbg_first_fire), .dbg_fires(dbg_fires),
        .dbg_phase(dbg_phase), .dbg_word(dbg_word), .dbg_en(dbg_en), .dbg_addr(dbg_addr),
        .tr_start(tr_start), .tr_rot(tr_rot), .tr_nlayer(tr_nlayer),
        .p_z(p_z), .p_w(p_w), .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls), .ng_a(ng_a),
        .base_a(base_a), .base_z(base_z), .base_w(base_w), .nrec_w(nrec_w), .wv_tiles(wv_tiles),
        .rec_base(rec_base), .rec_stride(rec_stride),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos), .wn_wr_val(wn_wr_val),
        .tr_wload_start(tr_wload_start), .tr_wload_tiles(tr_wload_tiles), .tr_wload_kb(tr_wload_kb),
        .tr_wload_base(tr_wload_base), .tr_wload_beats(tr_wload_beats),
        .tr_wload_pbeats(tr_wload_pbeats), .tr_wload_poff(tr_wload_poff),
        .tr_wbeat_valid(tr_wbeat_valid), .tr_wbeat_data(tr_wbeat_data), .tr_wbeat_ready(tr_wbeat_ready),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data), .rec_stall(rec_stall),
        .tr_busy(tr_busy), .tr_done(tr_done), .tr_layer(tr_layer),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last),
        .tmax_v(tmax_v), .tmax_mag(tmax_mag), .tmax_done(tmax_done));

    assign busy    = tr_busy;
    assign done    = tr_done;
    assign layer_q = tr_layer;
    always_ff @(posedge clk) begin
        if (clr) clk_q <= 32'd0;
        else if (tr_busy) clk_q <= clk_q + 32'd1;
    end
    assign clocks = clk_q;

endmodule
