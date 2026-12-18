`timescale 1ns/1ps

// train_top: the training pipeline, assembled, as one block beside the inference top `fwd_top`.
//
// THE TWO PIPELINES DO NOT SHARE A DATAPATH, and they should not. `fwd_top` is a streaming engine with no state; this is a
// tile store, an answer store and a sequencer. What they share is the tile FORMAT, the encoders and the DDR bridge, and a
// switch that tried to share more would be a second copy of both.
//
// THE SWITCH IS ONE BIT, and it lives in `train_step`'s `start` gate: `start & mode`. The parent's mode register selects which
// pipeline is started; the other stays idle and holds no state that a step depends on.
//
// THE STORE HAS ONE ROW PORT AND THREE OWNERS, and they are exclusive by phase:
//
//     the stage      the reduction's readback      `rb_tile`, `rb_bank`, `rb_en`   from the sequencer
//     the stage      the two feeders' reads        muxed inside `stage_seq`
//     the rotation   the rectifier's mask read     `mk_tile`, `mk_bank`, `mk_en`  from `dz_chain`
//
// The rotation is a DEPENDENCY of the stage (`dz_chain` reads the answers the stage's reduction wrote), so the two phases cannot
// overlap, and the mux needs no arbitration. The store answers one clock later either way, so the mask's `valid` is the
// store's `row_valid` and nothing else.

module train_top
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned BLOCK  = 16,
    parameter int unsigned LANES  = 4,
    parameter int unsigned DW     = 40,
    parameter int unsigned GW     = 48,
    parameter int unsigned PW     = 7,
    parameter int unsigned NT     = 256,       // tiles: 4,096 block slots = the board's model store (16 banks x 256)
    parameter int unsigned TAW    = 8,         // log2 of NT: the flat block address is {tile, bank}, TAW + 4 bits
    parameter int unsigned NB     = 8,
    parameter int unsigned NF     = 64,
    parameter int unsigned RAW    = 32,
    parameter int unsigned ACC_DEPTH = 2048,
    parameter int unsigned N_HP  = 1
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     start,
    input  logic                     mode,            // one trains, nought leaves the pipeline idle
    input  logic                     rec_stall,       // the DDR record master's buffers are full

    // ---- THE FORWARD PASS: the same engine, 1-D blocking. The parent loads blocks and drains the answers.
    input  logic                     fwd_start,
    input  logic [7:0]               fwd_kb, fwd_n, fwd_m,
    input  logic [TAW+3:0]           fwd_ac_base, fwd_wc_base,
    input  logic signed [8:0]        fwd_p,
    input  logic                     fwd_wstream,
    input  logic                     wl_start,
    input  logic [31:0]              wl_tiles,
    input  logic [7:0]               wl_kb,
    input  logic                     wl_beat_valid,
    input  logic [63:0]              wl_beat_data,
    output logic                     wl_beat_ready,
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
    output logic                     fw_take,
    output logic signed [GW-1:0]     fw_acc[LANES],
    output logic                     fwd_busy, fwd_done,

    // ---- the layer descriptors, as the host writes them
    input  logic signed [8:0]        p_a[NLAYER], p_z[NLAYER], p_w[NLAYER], p_g_dw[NLAYER], p_g_da[NLAYER],
    input  logic [15:0]              n_img[NLAYER], n_feat[NLAYER], n_cls[NLAYER],
    input  logic [15:0]              nb_a[NLAYER], ng_a[NLAYER], ng_w[NLAYER],
    input  logic [15:0]              base_a[NLAYER], base_z[NLAYER], base_w[NLAYER],
    input  logic [RAW-1:0]           rec_base[NLAYER], rec_stride[NLAYER],
    input  logic [15:0]              nrec_w[NLAYER], nrec_a[NLAYER],
    input  logic [15:0]              goff_w, goff_a,
    input  logic [31:0]              opt_nblk_w[NLAYER], opt_nblk_b[NLAYER],
    input  logic [PW-1:0]            opt_P_w[NLAYER], opt_P_b[NLAYER], opt_pg_w[NLAYER], opt_pg_b[NLAYER],
    input  logic signed [47:0]       opt_ct_w[NLAYER], opt_ct_b[NLAYER], opt_at_w[NLAYER], opt_at_b[NLAYER],

    // ---- the operand window: `stage_seq` owns the memory, the parent fills it and acknowledges
    output logic                     win_req,
    output logic [1:0]               win_sel,
    input  logic                     win_ack,
    input  logic                     wn_wr_en,
    input  logic [2:0]               wn_wr_blk,
    input  logic [3:0]               wn_wr_img,
    input  logic [5:0]               wn_wr_pos,
    input  logic signed [DW-1:0]     wn_wr_val,

    // ---- the records, on their way to DDR
    output logic                     dwr_en,
    output logic [RAW-1:0]           dwr_addr,
    output logic [63:0]              dwr_data,

    // ---- the optimizer's walks
    output logic                     opt_start, opt_w_start, opt_b_start,
    output logic [31:0]              opt_nblk,
    output logic [PW-1:0]            opt_P, opt_pg,
    output logic signed [47:0]       opt_ct, opt_at,
    output logic [1:0]               opt_layer,
    output logic                     opt_phase,
    input  logic                     opt_w_done, opt_b_done,

    output logic [3:0]               layer_q,
    output logic [31:0]              clocks,
    output logic                     busy,
    output logic                     done,

    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`), passed through to `stage_seq`.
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
    input  logic signed [ACC_W-1:0]  tmax_mag_now[4],
    input  logic                     tmax_done
);

    // ---- THE STORE IS INSIDE `stage_seq`, and so is the window. This top owns the two memories the parent cannot address,
    // and nothing else: a store here would be a second decode of every address the sequencer already owns.
    logic             mk_en, mk_valid;
    logic [15:0]      mk_tile;
    logic [3:0]       mk_bank;
    logic [BLOCK-1:0] mk_bits;
    payload_t         row_block[BLOCK];
    scale_t           row_scale;
    logic [BLOCK-1:0] row_msk;
    logic             row_valid;

    // ---- the answer store
    logic                    an_wr_en, an_col_en;
    logic [2:0]              an_wr_blk, an_col_blk;
    logic [3:0]              an_wr_img;
    logic [5:0]              an_wr_f0, an_col_pos;
    logic signed [GW-1:0]    an_wr_v[LANES];
    logic signed [GW-1:0]    an_col_vec[BLOCK];
    logic                    an_col_valid;
    logic                    an_rdy;

    ans_store #(.BLOCK(BLOCK), .LANES(LANES), .W(GW), .NB(NB), .NF(NF), .AW(6), .BAW(3), .ZERO_MEM(1'b1)) u_ans (
        .clk(clk), .clr(clr),
        .wr_en(an_wr_en), .wr_blk(an_wr_blk), .wr_img(an_wr_img), .wr_f0(an_wr_f0), .wr_v(an_wr_v),
        .col_en(an_col_en), .col_blk(an_col_blk), .col_pos(an_col_pos),
        .col_vec(an_col_vec), .col_valid(an_col_valid), .n_written(), .ready(an_rdy));

    // ---- the rotation's output
    logic                     dz_en;
    logic [15:0]              dz_img, dz_f0;
    logic signed [GW+3:0]     dz_v[BLOCK];

    // THE OPERAND WINDOW BELONGS TO THE HOST. A 16-clock `dz_fill` used to copy the rotation's last row into the
    // window and take the write mux while it ran; a host fill that landed inside those sixteen clocks was silently
    // dropped, and the two layers of the same step then gave different gradients at a timing-dependent moment
    // (tb_engine_top, 2026-12-16: layer one read 0x0384, layer zero read 0, and the board could not match either).
    // The rotation's dz has NO consumer on this path yet: the next layer's dZ comes from the host window, exactly as
    // its A and W do. Wiring the rotation into the next layer's window (or its store) is the open closed-loop item.

    // ---- the sequencer
    train_step #(.NLAYER(NLAYER), .BLOCK(BLOCK), .LANES(LANES), .DW(DW), .AW(6), .BAW(3), .GAW(2), .TAW(TAW),
                 .NT(NT), .GW(GW), .PW(PW), .RAW(RAW), .ACC_DEPTH(ACC_DEPTH), .N_HP(N_HP))
    u_step (
        .clk(clk), .clr(clr), .start(start & mode), .rec_stall(rec_stall),
        .fwd_start(fwd_start), .fwd_kb(fwd_kb), .fwd_n(fwd_n), .fwd_m(fwd_m),
        .fwd_ac_base(fwd_ac_base), .fwd_wc_base(fwd_wc_base), .fwd_p(fwd_p), .fwd_wstream(fwd_wstream),
        .wl_start(wl_start), .wl_tiles(wl_tiles), .wl_kb(wl_kb),
        .wl_beat_valid(wl_beat_valid), .wl_beat_data(wl_beat_data),
        .wl_beat_ready(wl_beat_ready),
        .wl3_beat_valid(wl3_beat_valid), .wl3_beat_data(wl3_beat_data), .wl3_beat_ready(wl3_beat_ready),
        .wl_super_loaded(wl_super_loaded),
        .fwd_acc_base(fwd_acc_base), .fwd_ext_rd(fwd_ext_rd),
        .ext_rd_en(ext_rd_en), .ext_rd_addr(ext_rd_addr), .ext_rd_data(ext_rd_data),
        .dbg_en(dbg_en), .dbg_addr(dbg_addr), .dbg_word(dbg_word),
        .dbg_lane_valid(dbg_lane_valid), .dbg_acc_we(dbg_acc_we), .dbg_acc_addr(dbg_acc_addr),
        .dbg_acc0(dbg_acc0), .dbg_first_fire(dbg_first_fire), .dbg_fires(dbg_fires),
        .dbg_phase(dbg_phase), .walk_busy(walk_busy),
        .blk_we(blk_we), .blk_addr(blk_addr), .blk_data(blk_data), .blk_scale(blk_scale), .blk_msk(blk_msk),
        .fw_take(fw_take), .fw_acc(fw_acc), .fwd_busy(fwd_busy), .fwd_done(fwd_done),
        .p_a(p_a), .p_z(p_z), .p_w(p_w), .p_g_dw(p_g_dw), .p_g_da(p_g_da),
        .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls),
        .nb_a(nb_a), .ng_a(ng_a), .ng_w(ng_w),
        .base_a(base_a), .base_z(base_z), .base_w(base_w),
        .rec_base(rec_base), .rec_stride(rec_stride), .nrec_w(nrec_w), .nrec_a(nrec_a),
        .goff_w(goff_w), .goff_a(goff_a),
        .opt_nblk_w(opt_nblk_w), .opt_nblk_b(opt_nblk_b),
        .opt_P_w(opt_P_w), .opt_P_b(opt_P_b), .opt_pg_w(opt_pg_w), .opt_pg_b(opt_pg_b),
        .opt_ct_w(opt_ct_w), .opt_ct_b(opt_ct_b), .opt_at_w(opt_at_w), .opt_at_b(opt_at_b),
        .opt_w_start(opt_w_start), .opt_b_start(opt_b_start),
        .win_req(win_req), .win_sel(win_sel), .win_ack(win_ack),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos),
        .wn_wr_val(wn_wr_val),
        .rb_tile(10'd0), .rb_bank(4'd0), .rb_en(1'b0),
        .an_rdy(an_rdy), .an_wr_en(an_wr_en), .an_wr_blk(an_wr_blk), .an_wr_img(an_wr_img), .an_wr_f0(an_wr_f0), .an_wr_v(an_wr_v),
        .an_col_en(an_col_en), .an_col_blk(an_col_blk), .an_col_pos(an_col_pos),
        .an_col_vec(an_col_vec), .an_col_valid(an_col_valid),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .dz_en(dz_en), .dz_img(dz_img), .dz_f0(dz_f0), .dz_v(dz_v),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data),
        .opt_start(opt_start), .opt_nblk(opt_nblk), .opt_P(opt_P), .opt_pg(opt_pg),
        .opt_ct(opt_ct), .opt_at(opt_at), .opt_layer(opt_layer), .opt_phase(opt_phase),
        .opt_w_done(opt_w_done), .opt_b_done(opt_b_done),
        .layer_q(layer_q), .clocks(clocks), .busy(busy), .done(done),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_mag_now(tmax_mag_now), .tmax_done(tmax_done));

endmodule
