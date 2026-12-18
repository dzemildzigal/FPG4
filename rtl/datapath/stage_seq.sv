// stage_seq.sv
//
// ONE LAYER'S WHOLE GRADIENT STAGE, IN `fixp_train.backward_fp4`'s OWN ORDER.
//
// The reference, from the last layer to the first:
//
//     zc, ztc = encode_tiles(pad16(dz), pdz)           dZ tiled ONCE, used by both GEMMs (ADR-033)
//     atc     = encode_tiles(A, PA)                    the layer's input as the forward pass quantized it
//     dw      = block_gemm(atc.T, sa, zc, sw)          A^T dz, reduced along the images
//     wtc     = encode_tiles(pad16(W), PW)             the weight copy tiled TRANSPOSED
//     da      = block_gemm(zc, sa2, wtc.T, sw2)        dz W^T, reduced along the classes
//
// This file owns the ORDER and nothing else. Every arithmetic step is a gated block: `tile_encode` chooses the scale and
// rounds the payloads, `dgemm` runs the eight blocks, and the two feeders read the two orientations out of one store.
//
// TWO GEMMs, ONE REDUCTION UNIT. `dgemm` is reused with the operand ports muxed by `mode`: `mode_w` selects `lane_feeder`
// (reduction along the images, row and quad reads) and its complement selects `da_feeder` (reduction along the classes,
// column and quad reads).
//
// THE WINDOW IS A HANDOFF, NOT A MEMORY THIS FILE FILLS. `tile_encode` reads its operand from `grad_window`'s column port;
// in the machine the forward pass fills it. Here the sequence asks for an operand (`win_req` with `win_sel`), the caller
// fills the window and answers `win_ack`, and only then does the encode start. The caller MUST lower `win_ack` when
// `win_req` falls, because three asks happen in one run and a held acknowledge would pass the second and third at once.
//
// `done` IS A LEVEL, NOT A PULSE (fault 175). Every wait below waits for `busy` to be seen first, then for `done`, so a
// still-high `done` from the previous run cannot end the next one in its first clock.

`timescale 1ns/1ps

module stage_seq
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 4,
    parameter int unsigned DW    = 40,
    parameter int unsigned AW    = 6,
    parameter int unsigned BAW   = 3,
    parameter int unsigned GAW   = 2,
    parameter int unsigned TAW   = 8,
    parameter int unsigned NT    = 256,
    parameter int unsigned GW    = 48,
    parameter int unsigned ACC_DEPTH = 2048,
    parameter int unsigned N_HP  = 1
)(
    input  logic                      clk,
    input  logic                      clr,

    // THE RUN'S DESCRIPTOR: every number is a host-written field (ADR-048), latched in `u_run`
    input  logic                      start,
    input  logic                      hold,
    input  logic signed [8:0]         p_a, p_z, p_w, p_g_dw, p_g_da,
    input  logic [15:0]               n_img, n_feat, n_cls, nb_a, ng_a, ng_w, base_a, base_z, base_w,

    output logic                      busy,
    output logic                      done,

    // THE FORWARD PASS: one walk with the 1-D blocking (`st_mode = 0`), the same walker the gradients use.
    // The parent loads 1-D blocks into the store and drains the answers; no encoder, no window.
    input  logic                      fwd_mode,
    input  logic [7:0]                fwd_kb, fwd_n, fwd_m,
    input  logic [TAW+3:0]            fwd_ac_base, fwd_wc_base,
    input  logic signed [8:0]         fwd_p,
    input  logic                      fwd_wstream,   // batched streamed-weight walk (1-D forward only)
    // THE PACKED WEIGHT LOADER (docs/rtl-plan.md 5.191). The top streams 8+1 beats here; the loader fills the
    // lane-private window and the walker reads it while `lws` is high.
    input  logic                      wl_start,
    input  logic [31:0]               wl_tiles,
    input  logic [7:0]                wl_kb,
    input  logic                      wl_beat_valid,
    input  logic [63:0]               wl_beat_data,
    output logic                      wl_beat_ready,
    // Three-port parallel tuple from `weight_merge3` (used when N_HP == 3).
    input  logic                      wl3_beat_valid,
    input  logic [63:0]               wl3_beat_data[3],
    output logic                      wl3_beat_ready,
    output logic [31:0]               wl_super_loaded,
    input  logic                      blk_we,
    input  logic [TAW+3:0]            blk_addr,
    input  payload_t                  blk_data[BLOCK],
    input  scale_t                    blk_scale,
    input  logic [BLOCK-1:0]          blk_msk,
    output logic                      fw_take,
    output logic signed [GW-1:0]      fw_acc[LANES],
    // THE STREAMING SHELL'S HAND ON THE SAME ENGINE:
    //   `fwd_acc_base`  where this run's answers go in the accumulator store (the shell's image region)
    //   `fwd_ext_rd`    1: the parent owns the answer read port (out_stream reads it while the engine is idle)
    //   `ext_rd_en/addr/data`  that read port
    //   `dbg_en/dbg_addr/dbg_word`  host peek at one store block, borrowed from the flat read port when idle
    //   the rest are taps from the one engine for the register file's counters
    input  logic [14:0]               fwd_acc_base,
    input  logic                      fwd_ext_rd,
    input  logic                      ext_rd_en,
    input  logic [14:0]               ext_rd_addr,
    output logic signed [GW-1:0]      ext_rd_data[LANES],
    input  logic                      dbg_en,
    input  logic [14:0]               dbg_addr,
    output logic [71:0]               dbg_word,
    output logic                      dbg_lane_valid,
    output logic                      dbg_acc_we,
    output logic [14:0]               dbg_acc_addr,
    output logic signed [GW-1:0]      dbg_acc0,
    output logic [31:0]               dbg_first_fire,
    output logic [7:0]                dbg_fires,
    output logic [2:0]                dbg_phase,
    output logic                      walk_busy,

    // THE WINDOW HANDOFF
    output logic                      win_req,
    output logic [1:0]                win_sel,
    input  logic                      win_ack,

    // THE WINDOW'S WRITE PORT
    input  logic                      wn_wr_en,
    input  logic [BAW-1:0]            wn_wr_blk,
    input  logic [3:0]                wn_wr_img,
    input  logic [AW-1:0]             wn_wr_pos,
    input  logic signed [DW-1:0]      wn_wr_val,

    // THE ANSWERS, one set per gradient
    output logic                      dw_take,
    output logic [15:0]               dw_m, dw_n0,
    output logic signed [GW-1:0]      dw_acc[LANES],
    output logic                      da_take,
    output logic [15:0]               da_m, da_n0,
    output logic signed [GW-1:0]      da_acc[LANES],

    // THE STORE, read back by the caller
    // THE RECTIFIER'S MASK READ. The store is inside this file, so the block that reads the mask asks here. The rotation is a
    // dependency of the stage, so the owner of the row port is a phase, not an arbitration.
    input  logic                      mk_en,
    input  logic [TAW-1:0]            mk_tile,
    input  logic [3:0]                mk_bank,
    output logic [BLOCK-1:0]          mk_bits,

    input  logic [TAW-1:0]            rb_tile,
    input  logic [3:0]                rb_bank,
    input  logic                      rb_en,
    output payload_t                  row_block[BLOCK],
    output scale_t                    row_scale,
    output logic [BLOCK-1:0]          row_msk,
    output logic                      row_valid,

    output logic [31:0]               tiles_a, tiles_z, tiles_w,
    output logic [31:0]               clocks,

    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`): the top owns the one instance, because the
    // streaming path also uses it. `tile_encode` drives these and receives its answer.
    output logic                      tenc_start,
    output logic signed [8:0]         tenc_p_exp,
    output logic                      tenc_up,
    output logic signed [ACC_W-1:0]   tenc_v[BLOCK],
    output logic                      tenc_vs[BLOCK],
    output logic signed [ACC_W-1:0]   tenc_amax,
    output logic                      tenc_amax_ok,
    input  payload_t                  tenc_p[BLOCK],
    input  scale_t                    tenc_scale,
    input  logic                      tenc_clip,
    input  logic                      tenc_done,
    output logic                      tmax_start,
    output logic                      tmax_valid,
    output logic                      tmax_last,
    output logic signed [ACC_W-1:0]   tmax_v[4],
    input  logic signed [ACC_W-1:0]   tmax_mag,
    input  logic signed [ACC_W-1:0]   tmax_mag_now[4],
    input  logic                      tmax_done
);

    // ------------------------------------------------------------------ declarations precede use
    typedef enum logic [4:0] {S_IDLE, S_FWD, S_FWD_W, S_FWD_D, S_ASK_A, S_ENC_A, S_ENC_A_W,
                              S_ASK_Z, S_ENC_Z, S_ENC_Z_W,
                              S_ASK_W, S_ENC_W, S_ENC_W_W,
                              S_ENC_Z2, S_ENC_Z2_W,
                              S_DW, S_DW_W, S_DW_D, S_DA, S_DA_W, S_DA_D, S_DONE} state_e;
    state_e st;

    logic [1:0]  enc_sel;
    logic        enc_start, enc_busy, enc_done;
    logic signed [8:0] enc_p;
    logic [GAW:0] enc_ng;
    logic [BAW:0] enc_nb;
    logic [TAW-1:0] enc_base;
    logic        tw_en, tw_sc_en, tw_msk_en;
    logic [TAW-1:0] tw_tile;
    logic [3:0]  tw_bank;
    payload_t    tw_block[BLOCK];
    scale_t      tw_sc;
    logic [BLOCK-1:0] tw_msk;
    logic [31:0] enc_tiles, enc_clips;

    logic        win_en, win_valid;
    logic [BAW-1:0] win_blk;
    logic [AW-1:0]  win_pos;
    logic signed [DW-1:0] win_vec[BLOCK];
    logic signed [DW-1:0] win_row_vec[BLOCK];
    logic        win_col_valid, win_row_valid;

    // A NET THAT IS CONNECTED BY NAME BUT NOT DECLARED IS AN IMPLICIT ONE BIT WIRE, and it reaches the store as `z`
    // rather than as a bank number. `row_bank` did exactly that and the store answered X for every read while its memory
    // held the right words (docs/rtl-plan.md, fault 188).
    logic        tr_q, z2_q, row_en, rb_on;
    logic [15:0] row_tile;
    logic [3:0]  row_bank;
    // the feeder ports are not used by the walker (fault 165: tie every unused input, an unconnected port is z)
    logic [15:0] col_tile, quad_tile;
    logic [3:0]  col_nib, quad_bank[4];
    payload_t    col_block[BLOCK], quad_vec[4][BLOCK];
    scale_t      col_scale, quad_scale;
    logic        col_valid, quad_valid;

    // ---- THE WALKER IS THE INFERENCE WALKER, and its answers go to an ACCUMULATOR STORE, exactly as inference does.
    // `FAW` is the walker's address width: it must cover the accumulator, which holds 2,048 words for the dA pass.
    localparam int unsigned FAW = 15;   // the flat store is NT*16 = 16,384 blocks and the accumulator is 2,048 words
    logic              fs_start, fs_rd_en, fs_busy, fs_done;
    logic [FAW-1:0]    fs_rd_a;
    logic [FAW-1:0]    fs_rd_w[LANES];
    payload_t          fs_blk_a[BLOCK];
    scale_t            fs_sc_a;
    payload_t          fs_blk_w[LANES][BLOCK];
    scale_t            fs_sc_w[LANES];
    logic [7:0]        fs_kb, fs_n, dg_m;
    logic signed [8:0] fs_p;
    logic [FAW-1:0]    fs_ac_base, fs_wc_base, fs_acc_addr, fs_ka, fs_kw;
    logic              fs_acc_we, fs_acc_last, fs_lane_clr, fs_lane_valid, fs_lane_last;
    payload_t          fs_ia[LANES][BLOCK], fs_iw[LANES][BLOCK];
    scale_t            fs_sca[LANES], fs_scw[LANES];
    logic [7:0]        fs_fires;
    logic [2:0]        fs_phase;
    logic              ww_wr_en[LANES];
    logic [8:0]        ww_wr_addr[LANES];
    logic [71:0]       ww_wr_data[LANES];
    logic [8:0]        ww_rd_addr[LANES];
    logic [71:0]       ww_rd_data[LANES];
    logic              ww_wr_en_use[LANES];
    logic [8:0]        ww_wr_addr_use[LANES];
    logic [71:0]       ww_wr_data_use[LANES];
    logic [71:0]       tw_word;
    always_comb begin
        tw_word[71:64] = tw_sc;
        for (int i = 0; i < BLOCK; i++) tw_word[i*4 +: 4] = tw_block[i];
    end
    payload_t          ww_blk_w[LANES][BLOCK];
    scale_t            ww_sc_w[LANES];
    payload_t          fs_blk_w_mux[LANES][BLOCK];
    scale_t            fs_sc_w_mux[LANES];
    logic              fs_super_done;
    logic [71:0]       fl_w_word[4];
    payload_t          fl_blk_w[4][BLOCK];
    scale_t            fl_sc_w_tile[4];


    // the accumulator store and its drain
    logic                 as_rd_en;
    logic [FAW-1:0]       as_rd_addr;
    logic signed [GW-1:0] as_wdata[LANES], as_rdata[LANES];
    logic                 dr_on, dr_start, dr_done, dr_arm, dr_kick, dr_go;
    logic [FAW-1:0]       dr_word;
    logic [7:0]           dr_m, dr_n0, dr_rows, dr_cols;

    logic        mode_w, busy_seen, fwd_mode_q;
    // THE FORWARD RUN'S PARAMETERS ARE LATCHED AT THE START EDGE. The shell's descriptor can move at a layer boundary
    // and the walk reads these for its whole length; latching at `start` makes every field a fact of the run.
    logic [7:0]        lkb, ln, lm;
    logic [FAW-1:0]    lac, lwc, laccb;
    logic              lext;
    logic              lws;
    logic signed [8:0] lp;
    logic [31:0] clk_q;
    logic [31:0] t_a, t_z, t_w;

    // ------------------------------------------------------------------ the window the encoder reads
    grad_window #(.N(64), .DW(DW), .AW(AW), .NB(8), .BAW(BAW)) u_win (
        .clk(clk), .clr(clr),
        .wr_en(wn_wr_en), .wr_blk(wn_wr_blk), .wr_img(wn_wr_img), .wr_pos(wn_wr_pos), .wr_val(wn_wr_val),
        .col_en(win_en), .col_blk(win_blk), .col_pos(win_pos),
        .col_vec(win_vec), .col_valid(win_col_valid),
        .tr_en(tr_q), .row_vec(win_row_vec), .row_valid(win_row_valid));
    assign win_valid = tr_q ? win_row_valid : win_col_valid;

    // ------------------------------------------------------------------ the operand's shape, chosen by `enc_sel`
    always_comb begin
        case (enc_sel)
            2'd0:    begin enc_p = p_a; enc_ng = (GAW+1)'(ng_a); enc_nb = (BAW+1)'(nb_a); enc_base = TAW'(base_a); end
            2'd1:    begin enc_p = p_z; enc_ng = (GAW+1)'(1);    enc_nb = (BAW+1)'(nb_a); enc_base = TAW'(base_z); end
            default: begin enc_p = p_w; enc_ng = (GAW+1)'(ng_w); enc_nb = (BAW+1)'(1);    enc_base = TAW'(base_w); end
        endcase
    end

    tile_encode #(.DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW)) u_enc (
        .clk(clk), .clr(clr), .start(enc_start), .p_exp(enc_p), .up(1'b1),
        .n_groups(enc_ng), .n_blocks(enc_nb), .base(enc_base),
        .busy(enc_busy), .done(enc_done),
        .win_en(win_en), .win_blk(win_blk), .win_pos(win_pos),
        .win_vec(win_vec), .win_row_vec(win_row_vec), .win_row_mode(tr_q), .win_valid(win_valid),
        .tw_en(tw_en), .tw_tile(tw_tile), .tw_bank(tw_bank), .tw_block(tw_block),
        .tw_sc_en(tw_sc_en), .tw_sc_code(tw_sc),
        .tw_msk_en(tw_msk_en), .tw_msk(tw_msk),
        .tiles(enc_tiles), .clips(enc_clips),
        .enc_start_o(tenc_start), .enc_p_exp_o(tenc_p_exp), .enc_up_o(tenc_up),
        .enc_v_o(tenc_v), .enc_vs_o(tenc_vs), .enc_amax_o(tenc_amax), .enc_amax_ok_o(tenc_amax_ok),
        .enc_p_i(tenc_p), .enc_scale_i(tenc_scale), .enc_clip_i(tenc_clip), .enc_done_i(tenc_done),
        .amax_start_o(tmax_start), .amax_valid_o(tmax_valid), .amax_last_o(tmax_last), .amax_v_o(tmax_v),
        .amax_mag_i(tmax_mag), .amax_done_i(tmax_done), .amax_mag_now_i(tmax_mag_now));

    // ------------------------------------------------------------------ the store
    // THREE OWNERS, exclusive by phase: the mask read while the rotation runs, the reduction's readback, the feeders.
    assign row_en   = mk_en ? mk_en : rb_en;
    assign row_tile = mk_en ? mk_tile : rb_tile;
    assign row_bank = mk_en ? mk_bank : rb_bank;

    // THE MASK IS THE STORE'S OWN ANSWER: the store reads the tile and the bank asked for and hands back sixteen bits, one
    // per image, and that is exactly what the rectifier needs.
    assign mk_bits  = row_msk;

    // ONE WRITE PORT, TWO WRITERS BY PHASE: the encoder during a gradient stage, the parent's block loader during a
    // forward pass. They never overlap: a forward run does not start the encoder.
    logic             st_wr_en;
    logic [TAW-1:0]   st_wr_tile;
    logic [3:0]       st_wr_bank;
    payload_t         st_wr_block[BLOCK];
    logic [BLOCK-1:0] st_wr_msk;
    scale_t           st_wr_scale;
    always_comb begin
        if (blk_we) begin
            st_wr_en    = 1'b1;
            st_wr_tile  = blk_addr[TAW+3:4];
            st_wr_bank  = blk_addr[3:0];
            st_wr_block = blk_data;
            st_wr_msk   = blk_msk;
            st_wr_scale = blk_scale;
        end else begin
            st_wr_en    = tw_en;
            st_wr_tile  = tw_tile;
            st_wr_bank  = tw_bank;
            st_wr_block = tw_block;
            st_wr_msk   = tw_msk;
            st_wr_scale = tw_sc;
        end
    end

    logic            fl_en_w;
    logic [TAW+3:0]  fl_addr_w;
    assign fl_en_w   = dbg_en | fs_rd_en;
    assign fl_addr_w = dbg_en ? (TAW+4)'(dbg_addr) : (TAW+4)'(fs_rd_a);

    tile_bank16 #(.NT(NT), .TAW(TAW), .FEEDER(1'b0)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(st_wr_en), .wr_tile(st_wr_tile), .wr_bank(st_wr_bank), .wr_block(st_wr_block), .wr_msk(st_wr_msk),
        .wr_scale(st_wr_scale),
        .row_en(row_en), .row_tile(TAW'(row_tile)), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .col_en(1'b0), .col_tile('0), .col_nib('0),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(1'b0), .quad_tile('0), .quad_bank('{4'd0, 4'd0, 4'd0, 4'd0}),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        // THE JOIN: the walker reads the store five blocks at a time through this port. The host's debug peek borrows it
        // when the walker is idle (a debug read between runs, never during one).
        .fl_en(fl_en_w), .fl_addr_a(fl_addr_w),
        .fl_addr_w('{(TAW+4)'(fs_rd_w[0]), (TAW+4)'(fs_rd_w[1]), (TAW+4)'(fs_rd_w[2]), (TAW+4)'(fs_rd_w[3])}),
        .fl_blk_a(fs_blk_a), .fl_sc_a(fs_sc_a),
        .fl_blk_w('{fl_blk_w[0], fl_blk_w[1], fl_blk_w[2], fl_blk_w[3]}),
        .fl_sc_w('{fl_sc_w_tile[0], fl_sc_w_tile[1], fl_sc_w_tile[2], fl_sc_w_tile[3]}));

    // ------------------------------------------------------------------ the walk's parameters
    always_comb begin
        if (fwd_mode_q) begin
            // THE FORWARD PASS: 1-D blocks of sixteen along K, the inference path's own addressing.
            fs_p = lp; dg_m = lm; fs_n = ln; fs_kb = lkb;
            fs_ac_base = lac; fs_wc_base = lwc;
            fs_ka = '0; fs_kw = '0;
        end else if (mode_w) begin
            fs_p = p_g_dw; dg_m = 8'(n_feat); fs_n = 8'(n_cls);  fs_kb = 8'(nb_a);
            // dW[f][n] = sum over images of A[img][f] * dz[img][n]. The operand SHARED BY THE FOUR LANES is A, because
            // the four lanes differ in the CLASS and A does not depend on it; the per-lane operand is dz.
            fs_ac_base = FAW'(base_a) << 4; fs_wc_base = FAW'(base_z) << 4;
            // THE TILE GRID OF A IS (FEATURE GROUP) BY (IMAGE BLOCK), and the encoder numbers it image-block MINOR, so one
            // feature group is `nb_a` tiles apart. Using the group COUNT here paired every element with the wrong record —
            // measured, the answers were a plain subset of the reference (rtl-plan 5.149).
            fs_ka      = FAW'(ng_a);    // A: ng_a tiles per image block
            fs_kw      = FAW'(1);       // dz: one tile per image block, the class group is the only group
        end else begin
            fs_p = p_g_da; dg_m = 8'(n_img);  fs_n = 8'(n_feat); fs_kb = 8'd1;
            // dA[img][f] = sum over classes of dz[img][n] * W[f][n]: the shared operand is dz, the per-lane one is W.
            fs_ac_base = FAW'(base_z) << 4; fs_wc_base = FAW'(base_w) << 4;
            // dz is the shared operand here and its grid is (class group) by (image block), one class group, so its step
            // is `nb_a` as well; W is one block per feature group, so it steps by one tile.
            fs_ka      = FAW'(ng_a);    // A: ng_a tiles per image block
            fs_kw      = FAW'(1);       // dz: one tile per image block, the class group is the only group
        end
    end

    // ------------------------------------------------------------------ the lane-private weight window and loader
    generate
        if (N_HP == 3) begin : g_wl3
            weight_loader3 #(.LANES(LANES), .AW(9)) u_wload (
                .clk(clk), .clr(clr), .start(wl_start), .n_tiles(wl_tiles), .kb_count(wl_kb),
                .buf_release(fs_super_done),
                .beat_valid(wl3_beat_valid), .beat_ready(wl3_beat_ready), .beat_data(wl3_beat_data),
                .wr_en(ww_wr_en), .wr_addr(ww_wr_addr), .wr_data(ww_wr_data),
                .busy(), .done(), .recs_written(), .tiles_done(), .beats_in(),
                .super_loaded(wl_super_loaded), .buf_free0(), .buf_free1());
            assign wl_beat_ready = 1'b0;
        end else begin : g_wl1
            weight_loader #(.LANES(LANES), .AW(9)) u_wload (
                .clk(clk), .clr(clr), .start(wl_start), .n_tiles(wl_tiles), .kb_count(wl_kb),
                .buf_release(fs_super_done),
                .beat_valid(wl_beat_valid), .beat_ready(wl_beat_ready), .beat_data(wl_beat_data),
                .wr_en(ww_wr_en), .wr_addr(ww_wr_addr), .wr_data(ww_wr_data),
                .busy(), .done(), .recs_written(), .tiles_done(), .beats_in(),
                .super_loaded(wl_super_loaded), .buf_free0(), .buf_free1());
            assign wl3_beat_ready = 1'b0;
        end
    endgenerate

    // Decode the 72-bit records. The four-lane build keeps the old tile-store fallback mux. Above four lanes the
    // window is the weight source; above sixteen lanes the host-window training fixture also fills the window from
    // the encoder so the 16x16 training test can run at LANES=64. The loader path is unchanged when `lws` is high.
    generate
        if (LANES <= 4) begin : g_wmux
            always_comb begin
                for (int l = 0; l < LANES; l++) begin
                    ww_rd_addr[l] = fs_rd_w[l][8:0];
                    for (int i = 0; i < BLOCK; i++) begin
                        ww_blk_w[l][i] = payload_t'(ww_rd_data[l][i*4 +: 4]);
                        fs_blk_w_mux[l][i] = lws ? ww_blk_w[l][i] : fl_blk_w[l % 4][i];
                    end
                    ww_sc_w[l] = scale_t'(ww_rd_data[l][64 +: 8]);
                    fs_sc_w_mux[l] = lws ? ww_sc_w[l] : fl_sc_w_tile[l % 4];
                    ww_wr_en_use[l]   = ww_wr_en[l];
                    ww_wr_addr_use[l] = ww_wr_addr[l];
                    ww_wr_data_use[l] = ww_wr_data[l];
                end
            end
        end else begin : g_wide
            // HOST-WINDOW TRAINING FALLBACK ABOVE FOUR LANES. The streaming path writes the lane window from the
            // loader (`lws` high). The host-window training fixture has no loader start, so it writes the two weight
            // operands straight from the encoder: Z into parity zero (the dW weight) and W into parity one (the dA
            // weight), lanes 0..15 only. This supports the 16x16 fixture; the streaming stage-2 path replaces it.
            logic tw_par;
            assign tw_par = (enc_sel == 2'd2);
            always_comb begin
                for (int l = 0; l < LANES; l++) begin
                    ww_rd_addr[l] = fs_rd_w[l][8:0];
                    for (int i = 0; i < BLOCK; i++) begin
                        ww_blk_w[l][i] = payload_t'(ww_rd_data[l][i*4 +: 4]);
                        fs_blk_w_mux[l][i] = ww_blk_w[l][i];
                    end
                    ww_sc_w[l] = scale_t'(ww_rd_data[l][64 +: 8]);
                    fs_sc_w_mux[l] = ww_sc_w[l];
                    if ((LANES > 16) && (l < 16)) begin
                        if (lws) begin
                            ww_wr_en_use[l]   = ww_wr_en[l];
                            ww_wr_addr_use[l] = ww_wr_addr[l];
                            ww_wr_data_use[l] = ww_wr_data[l];
                        end else begin
                            ww_wr_en_use[l]   = tw_en && (enc_sel != 2'd0) && (tw_tile == enc_base) &&
                                                (tw_bank == 4'(l));
                            ww_wr_addr_use[l] = {tw_par, 1'b0, 7'd0};
                            ww_wr_data_use[l] = tw_word;
                        end
                    end else begin
                        // Lanes above the fixture's sixteen outputs are not part of any record; keep the loader path
                        // unchanged so no wide write multiplexer is built here.
                        ww_wr_en_use[l]   = ww_wr_en[l];
                        ww_wr_addr_use[l] = ww_wr_addr[l];
                        ww_wr_data_use[l] = ww_wr_data[l];
                    end
                end
            end
        end
    endgenerate

    weight_window #(.LANES(LANES), .AW(9)) u_wwin (
        .clk(clk), .wr_en(ww_wr_en_use), .wr_addr(ww_wr_addr_use), .wr_data(ww_wr_data_use),
        .rd_en(fs_rd_en), .rd_addr(ww_rd_addr), .rd_data(ww_rd_data));

    // THE HEART: ONE `engine_core` INSTANCE, THE SAME WALKER AND LANES THE INFERENCE PASS RUNS.
    engine_core #(.FMT(SCALE_UE6M2), .LANES(LANES), .AW(FAW), .ACC_DEPTH(ACC_DEPTH)) u_core (
        .clk(clk), .clr(clr), .start(fs_start),
        .kb_count(fs_kb), .n_count(fs_n), .m_count(dg_m),
        .ac_base(fs_ac_base), .wc_base(fs_wc_base),
        .w_swap(fwd_mode_q ? 1'b0 : !mode_w), .w_stream(lws), .wbuf_loaded(wl_super_loaded), .w_nst_in(fwd_mode_q ? '0 : FAW'(nb_a)),
        // THE STRIDES ARE THE ENCODER'S OWN NUMBERING: `tile = base + image_block * n_groups + group`, bank = position.
        // So one step along the reduction is a whole row of tiles, `16 * n_groups` flat blocks, and one step along the
        // output elements is ONE flat block, because the group is the minor axis.
        .st_mode(!fwd_mode_q), .ac_blk_st(fwd_mode_q ? '0 : FAW'(fs_ka) << 4), .ac_row_st('0),
        .w_blk_st(fwd_mode_q ? '0 : FAW'(fs_kw) << 4), .w_col_st(fwd_mode_q ? '0 : FAW'(1)),
        .ac_grp_st(fwd_mode_q ? '0 : FAW'(16)), .w_grp_st(fwd_mode_q ? '0 : FAW'(16)),
        .acc_base(fwd_mode_q ? laccb : '0), .p_exp(fs_p),
        .rd_en(fs_rd_en), .rd_addr_a(fs_rd_a), .rd_addr_w(fs_rd_w),
        .rd_block_a(fs_blk_a), .rd_scale_a(fs_sc_a),
        .rd_block_w(fs_blk_w_mux), .rd_scale_w(fs_sc_w_mux),
        .lane_clr(fs_lane_clr), .lane_valid(fs_lane_valid), .lane_last(fs_lane_last),
        .ia(fs_ia), .iw(fs_iw), .sc_a(fs_sca), .sc_w(fs_scw),
        .acc(as_wdata), .ovf(), .nan(), .acc_valid(), .acc_we(fs_acc_we), .acc_addr(fs_acc_addr),
        .as_rd_en(as_rd_en), .as_rd_addr(as_rd_addr), .as_rd_data(as_rdata),
        .busy(fs_busy), .done(fs_done), .fires(fs_fires), .phase(fs_phase), .super_done(fs_super_done));

    // THE DRAIN: the store is read back one word per clock in the record's order, rows outer and columns inner.
    // A VALID/READY HANDSHAKE, NOT A FREEZE. `hold` means the writer did not take the word that is on the port. The word
    // must STAY on the port: the read enable must not drop, because a dropped read enable took `dr_v` with it and the word
    // was lost while `dr_word` had already moved on. Measured: 23 records of 64 arrived and the stage reported done.
    logic              dr_v, dr_last_q;
    logic              dr_acc;
    assign dr_acc     = dr_v && !hold;
    // TWO OWNERS BY MODE: the internal drain (block-load forward mode, dW, dA) and the streaming shell's read out.
    logic as_rd_ext;
    assign as_rd_ext  = fwd_mode_q && lext;
    assign as_rd_en   = as_rd_ext ? ext_rd_en   : (dr_on && (!dr_v || dr_acc));
    assign as_rd_addr = as_rd_ext ? FAW'(ext_rd_addr) : dr_word;

    // THE ANSWER IS ONE CLOCK BEHIND THE REQUEST, so the take and its addresses are registered beside the read enable.
    // Announcing the take on the request clock handed the recorder the PREVIOUS word — nought for the first one, and every
    // answer after it belonged to its neighbour (fault 191, the third time in this design).
    logic [7:0]        dr_m_q, dr_n0_q;

    assign dw_take = dr_v && mode_w && !fwd_mode_q;
    assign da_take = dr_v && !mode_w && !fwd_mode_q;
    assign fw_take = dr_v && fwd_mode_q && !hold;
    assign dw_m    = {8'd0, dr_m_q};
    assign dw_n0   = {8'd0, dr_n0_q};
    assign da_m    = {8'd0, dr_m_q};
    assign da_n0   = {8'd0, dr_n0_q};

    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            dw_acc[l]    = as_rdata[l];
            da_acc[l]    = as_rdata[l];
            fw_acc[l]    = as_rdata[l];
            ext_rd_data[l] = as_rdata[l];
        end
    end

    always_comb begin
        dr_rows = fwd_mode_q ? lm : (mode_w ? 8'(n_feat) : 8'(n_img));
        dr_cols = fwd_mode_q ? ln : fs_n;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            dr_on        <= 1'b0;
            dr_done      <= 1'b0;
            dr_word      <= '0;
            dr_m         <= '0;
            dr_n0        <= '0;
        end else if (dr_arm) begin
            // THE ARMING CLOCK: the previous pass's `done` is cleared before this pass kicks, so a level cannot be mistaken
            // for this pass's completion.
            dr_done <= 1'b0;
        end else if (dr_start) begin
            dr_on        <= 1'b1;
            dr_done      <= 1'b0;
            dr_v         <= 1'b0;
            dr_last_q    <= 1'b0;
            dr_word      <= '0;
            dr_m         <= '0;
            dr_n0        <= '0;
        end else if (dr_on) begin
            if (dr_acc && dr_last_q) begin
                // THE LAST WORD WAS TAKEN: that is the completion, not the last read.
                dr_on   <= 1'b0;
                dr_v    <= 1'b0;
                dr_done <= 1'b1;
            end else if (as_rd_en) begin
                dr_v      <= 1'b1;
                dr_m_q    <= dr_m;
                dr_n0_q   <= dr_n0;
                // THE LAST REQUEST IS THE LAST COLUMN OF THE LAST ROW. Comparing row and column
                // counters removes the 8x8 multiply that used to feed dr_last_word; that multiply
                // was the worst path at LANES=32 (9.486 ns from tr_regs to dr_last_word_reg).
                dr_last_q <= ((int'(dr_n0) + LANES) >= int'(dr_cols)) &&
                             ((dr_m + 8'd1) >= dr_rows);
                dr_word   <= dr_word + FAW'(1);
                if ((int'(dr_n0) + LANES) >= int'(dr_cols)) begin
                    dr_n0 <= '0;
                    dr_m  <= dr_m + 8'd1;
                end else begin
                    dr_n0 <= dr_n0 + 8'(LANES);
                end
            end
        end
    end

    // ------------------------------------------------------------------ the ports of the run
    assign busy    = (st != S_IDLE) && (st != S_DONE);
    assign done    = (st == S_DONE);
    assign win_req = (st == S_ASK_A) || (st == S_ASK_Z) || (st == S_ASK_W);
    // THE TRANSPOSED RE-ENCODE IS STILL THE dZ WINDOW. At `S_ENC_Z2` the selector fell to 0 — the ACTIVATION window — so
    // the encoder read tile 0 of the wrong operand and computed its own scale from it (86 became 137).
    assign win_sel = (st == S_ASK_Z || st == S_ENC_Z2 || st == S_ENC_Z2_W) ? 2'd1
                   : (st == S_ASK_W) ? 2'd2 : 2'd0;

    assign tiles_a = t_a;
    assign tiles_z = t_z;
    assign tiles_w = t_w;
    assign clocks  = clk_q;

    // ------------------------------------------------------------------ the order
    always_ff @(posedge clk) begin
        if (clr) clk_q <= '0;
        else if (busy) clk_q <= clk_q + 32'd1;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= S_IDLE;
            enc_sel    <= 2'd0;
            enc_start  <= 1'b0;
            fs_start   <= 1'b0;
            dr_start   <= 1'b0;
            mode_w     <= 1'b1;
            busy_seen  <= 1'b0;
            rb_on      <= 1'b0;
            tr_q       <= 1'b0;
            z2_q       <= 1'b0;
            dr_arm     <= 1'b0;
            dr_kick    <= 1'b0;
            dr_go      <= 1'b0;
            fwd_mode_q <= 1'b0;
            lkb <= '0; ln <= '0; lm <= '0; lac <= '0; lwc <= '0; laccb <= '0; lp <= '0; lext <= 1'b0;
            lws <= 1'b0;
            t_a        <= '0;
            t_z        <= '0;
            t_w        <= '0;
        end else begin
            enc_start <= 1'b0;
            fs_start  <= 1'b0;
            dr_start  <= 1'b0;
            case (st)
                S_IDLE: if (start) begin
                    rb_on <= 1'b0; enc_sel <= 2'd0;
                    // THE TRANSPOSED-RE-ENCODE FLAG IS A FACT OF ONE RUN. It was set after the first dZ encode and
                    // cleared only by `clr`, so the SECOND layer of a step went straight from `S_ASK_Z` into
                    // `S_ENC_Z2`, skipped the W encode and the dW walk, and `train_step` waited for a dW writer that
                    // was never started. Found by tb_engine_top's two-layer step: 6 window fills instead of 8, and
                    // the second step hung in S_STAGE_W (2026-12-16).
                    z2_q <= 1'b0;
                    fwd_mode_q <= fwd_mode;
                    if (fwd_mode) begin
                        lkb   <= fwd_kb;
                        ln    <= fwd_n;
                        lm    <= fwd_m;
                        lac   <= FAW'(fwd_ac_base);
                        lwc   <= FAW'(fwd_wc_base);
                        lp    <= fwd_p;
                        laccb <= FAW'(fwd_acc_base);
                        lext  <= fwd_ext_rd;
                        lws   <= fwd_wstream;
                    end else begin
                        lws   <= 1'b0;
                    end
                    st <= fwd_mode ? S_FWD : S_ASK_A;
                end

                S_FWD: begin
                    fs_start  <= 1'b1;
                    dr_go     <= 1'b0;
                    busy_seen <= 1'b0;
                    st        <= S_FWD_W;
                end
                S_FWD_W: begin
                    fs_start  <= 1'b0;
                    busy_seen <= busy_seen || fs_busy;
                    if (fs_done && (busy_seen || fs_busy)) st <= lext ? S_DONE : S_FWD_D;
                end
                S_FWD_D: begin
                    dr_start <= !dr_on && !dr_start && !dr_go;
                    if (dr_start) dr_go <= 1'b1;
                    if (dr_go && dr_done && !dr_on) begin dr_go <= 1'b0; st <= S_DONE; end
                end

                S_ASK_A:   if (win_ack) st <= S_ENC_A;
                S_ENC_A:   begin enc_sel <= 2'd0; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_A_W; end
                S_ENC_A_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_a <= enc_tiles; st <= S_ASK_Z; end
                end

                // ONE WINDOW, ONE OPERAND AT A TIME. The W fill overwrote dZ, so the transposed re-encode was reading W.
                // Asking for the window again is how the caller hands dZ back (win_req with win_sel = dZ).
                S_ASK_Z:   if (win_ack) st <= z2_q ? S_ENC_Z2 : S_ENC_Z;
                S_ENC_Z:   begin enc_sel <= 2'd1; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_Z_W; end
                S_ENC_Z_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_z <= enc_tiles; z2_q <= 1'b1; st <= S_ASK_W; end
                end

                S_ASK_W:   if (win_ack) st <= S_ENC_W;
                S_ENC_W:   begin enc_sel <= 2'd2; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_W_W; end
                S_ENC_W_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_w <= enc_tiles; st <= S_DW; end
                end

                S_DW: begin
                    mode_w    <= 1'b1;
                    fs_start  <= 1'b1;
                    dr_go     <= 1'b0;
                    busy_seen <= 1'b0;
                    st        <= S_DW_W;
                end
                S_DW_W: begin
                    fs_start  <= 1'b0;
                    busy_seen <= busy_seen || fs_busy;
                    if (fs_done && (busy_seen || fs_busy)) st <= S_DW_D;
                end
                S_DW_D: begin
                    // THE STATE OWNS ITS OWN DRAIN START: `dr_go` says this state has kicked a drain, so a `dr_done` left
                    // over from the previous pass cannot be read as this pass's completion.
                    dr_start <= !dr_on && !dr_start && !dr_go;
                    if (dr_start) dr_go <= 1'b1;
                    if (dr_go && dr_done && !dr_on) begin dr_go <= 1'b0; st <= S_ASK_Z; end
                end

                S_ENC_Z2: begin
                    // THE TRANSPOSED RE-ENCODE: dW reduced over images and read columns; dA reduces over classes and needs
                    // rows. The window hands the encoder the row instead of the column (tr_en) and the same encoder writes
                    // the same tiles in the orientation the next reduction needs. No copy: the read index changes.
                    enc_sel   <= 2'd1;
                    tr_q      <= 1'b1;
                    enc_start <= 1'b1;
                    busy_seen <= 1'b0;
                    st        <= S_ENC_Z2_W;
                end
                S_ENC_Z2_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin tr_q <= 1'b0; st <= S_DA; end
                end

                S_DA: begin
                    mode_w    <= 1'b0;
                    fs_start  <= 1'b1;
                    dr_go     <= 1'b0;
                    busy_seen <= 1'b0;
                    st        <= S_DA_W;
                end
                S_DA_W: begin
                    fs_start  <= 1'b0;
                    busy_seen <= busy_seen || fs_busy;
                    if (fs_done && (busy_seen || fs_busy)) st <= S_DA_D;
                end
                S_DA_D: begin
                    dr_start <= !dr_on && !dr_start && !dr_go;
                    if (dr_start) dr_go <= 1'b1;
                    if (dr_go && dr_done && !dr_on) begin dr_go <= 1'b0; rb_on <= 1'b1; st <= S_DONE; end
                end

                S_DONE: st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ the taps the register file reads
    // ALL OF THEM ARE THE ONE ENGINE'S OWN WIRES. Nothing here is a copy of the arithmetic.
    assign walk_busy      = fs_busy;
    assign dbg_lane_valid = fs_lane_valid;
    assign dbg_acc_we     = fs_acc_we;
    assign dbg_acc_addr   = FAW'(fs_acc_addr);
    assign dbg_acc0       = as_wdata[0];
    assign dbg_fires      = fs_fires;
    assign dbg_phase      = fs_phase;

    // THE HOST'S STORE PEEK, packed exactly as the store's record word: bits 7:0 the scale, then sixteen four-bit
    // payload codes from bit 8 upward (one clock after `dbg_en`).
    logic dbg_d;
    always_ff @(posedge clk) begin
        if (clr) begin
            dbg_d    <= 1'b0;
            dbg_word <= '0;
        end else begin
            dbg_d <= dbg_en;
            if (dbg_d) begin
                dbg_word[7:0] <= fs_sc_a;
                for (int i = 0; i < BLOCK; i++) dbg_word[8 + 4*i +: 4] <= fs_blk_a[i];
            end
        end
    end

    // WHAT THE LANE SAW ON THE FIRST FIRE (the scale codes and the first payload code of each block, lane zero).
    logic ff_done_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            ff_done_q      <= 1'b0;
            dbg_first_fire <= '0;
        end else if (fs_lane_valid && !ff_done_q) begin
            dbg_first_fire <= {8'd0, fs_sca[0], fs_scw[0], fs_ia[0][0], fs_iw[0][0]};
            ff_done_q      <= 1'b1;
        end
    end

endmodule
