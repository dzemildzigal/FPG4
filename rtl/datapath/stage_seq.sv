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
    parameter int unsigned TAW   = 10,
    parameter int unsigned NT    = 1024,
    parameter int unsigned GW    = 48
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
    output logic [31:0]               clocks
);

    // ------------------------------------------------------------------ declarations precede use
    typedef enum logic [3:0] {S_IDLE, S_ASK_A, S_ENC_A, S_ENC_A_W,
                              S_ASK_Z, S_ENC_Z, S_ENC_Z_W,
                              S_ASK_W, S_ENC_W, S_ENC_W_W,
                              S_DW, S_DW_W, S_DA, S_DA_W, S_DONE} state_e;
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

    // A NET THAT IS CONNECTED BY NAME BUT NOT DECLARED IS AN IMPLICIT ONE BIT WIRE, and it reaches the store as `z`
    // rather than as a bank number. `row_bank` did exactly that and the store answered X for every read while its memory
    // held the right words (docs/rtl-plan.md, fault 188).
    logic        row_en, rb_on;
    logic [15:0] row_tile;
    logic [3:0]  row_bank;
    logic [15:0] fd_row_tile;
    logic [3:0]  fd_row_bank;
    logic        fd_row_en;
    logic        col_en, quad_en;
    logic [15:0] col_tile, quad_tile;
    logic [3:0]  col_nib, quad_bank[LANES];
    payload_t    col_block[BLOCK], quad_vec[LANES][BLOCK];
    scale_t      col_scale, quad_scale;
    logic        col_valid, quad_valid;

    logic        ahead, feed, take;
    logic [15:0] a_m, a_n0, r_m, r_n0;
    logic [7:0]  a_b;
    payload_t    ia_lf[LANES][BLOCK], iw_lf[LANES][BLOCK];
    payload_t    ia_df[LANES][BLOCK], iw_df[LANES][BLOCK];
    scale_t      sca_lf[LANES], scw_lf[LANES], sca_df[LANES], scw_df[LANES];
    payload_t    ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t      sc_a[LANES], sc_w[LANES];

    logic        dg_start, dg_busy, dg_done;
    logic [15:0] dg_m, dg_n;
    logic [7:0]  dg_b;
    logic signed [8:0] dg_p;
    logic signed [GW-1:0] acc[LANES];

    logic        mode_w, busy_seen;
    // EACH FEEDER OUTPUTS ITS OWN QUAD REQUEST; THE STORE HAS ONE PORT, so the sequence muxes it (fault: two concurrent drivers
    // on `quad_en` is what xelab refuses, and it is right to).
    logic        quad_en_lf, quad_en_df;
    logic [15:0] quad_tile_lf, quad_tile_df;
    logic [3:0]  quad_bank_lf[LANES], quad_bank_df[LANES];
    always_comb begin
        quad_en   = mode_w ? quad_en_lf : quad_en_df;
        quad_tile = mode_w ? quad_tile_lf : quad_tile_df;
        for (int l = 0; l < LANES; l++) quad_bank[l] = mode_w ? quad_bank_lf[l] : quad_bank_df[l];
    end
    logic [31:0] clk_q;
    logic [31:0] t_a, t_z, t_w;

    // ------------------------------------------------------------------ the window the encoder reads
    grad_window #(.N(64), .DW(DW), .AW(AW), .NB(8), .BAW(BAW)) u_win (
        .clk(clk), .clr(clr),
        .wr_en(wn_wr_en), .wr_blk(wn_wr_blk), .wr_img(wn_wr_img), .wr_pos(wn_wr_pos), .wr_val(wn_wr_val),
        .col_en(win_en), .col_blk(win_blk), .col_pos(win_pos), .col_vec(win_vec), .col_valid(win_valid));

    // ------------------------------------------------------------------ the operand's shape, chosen by `enc_sel`
    always_comb begin
        case (enc_sel)
            2'd0:    begin enc_p = p_a; enc_ng = (GAW+1)'(ng_a); enc_nb = (BAW+1)'(nb_a); enc_base = TAW'(base_a); end
            2'd1:    begin enc_p = p_z; enc_ng = (GAW+1)'(1);    enc_nb = (BAW+1)'(nb_a); enc_base = TAW'(base_z); end
            default: begin enc_p = p_w; enc_ng = (GAW+1)'(ng_w); enc_nb = (BAW+1)'(1);    enc_base = TAW'(base_w); end
        endcase
    end

    tile_encode #(.DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW), .QU(16), .STOCH(1'b0)) u_enc (
        .clk(clk), .clr(clr), .start(enc_start), .p_exp(enc_p), .up(1'b1),
        .n_groups(enc_ng), .n_blocks(enc_nb), .base(enc_base), .seed_bus('0),
        .busy(enc_busy), .done(enc_done),
        .win_en(win_en), .win_blk(win_blk), .win_pos(win_pos), .win_vec(win_vec), .win_valid(win_valid),
        .tw_en(tw_en), .tw_tile(tw_tile), .tw_bank(tw_bank), .tw_block(tw_block),
        .tw_sc_en(tw_sc_en), .tw_sc_code(tw_sc),
        .tw_msk_en(tw_msk_en), .tw_msk(tw_msk),
        .tiles(enc_tiles), .clips(enc_clips));

    // ------------------------------------------------------------------ the store
    // THREE OWNERS, exclusive by phase: the mask read while the rotation runs, the reduction's readback, the feeders.
    assign row_en   = mk_en ? mk_en : (rb_on ? rb_en : fd_row_en);
    assign row_tile = mk_en ? mk_tile : (rb_on ? rb_tile : fd_row_tile);
    assign row_bank = mk_en ? mk_bank : (rb_on ? rb_bank : fd_row_bank);

    // THE MASK IS THE STORE'S OWN ANSWER: the store reads the tile and the bank asked for and hands back sixteen bits, one
    // per image, and that is exactly what the rectifier needs.
    assign mk_bits  = row_msk;

    tile_bank16 #(.NT(NT), .TAW(TAW)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(tw_en), .wr_tile(tw_tile), .wr_bank(tw_bank), .wr_block(tw_block), .wr_msk(tw_msk),
        .sc_en(tw_sc_en), .sc_tile(tw_tile), .sc_code(tw_sc),
        .row_en(row_en), .row_tile(TAW'(row_tile)), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .col_en(col_en), .col_tile(TAW'(col_tile)), .col_nib(col_nib),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(quad_en), .quad_tile(TAW'(quad_tile)), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .fl_en(1'b0), .fl_addr_a('0), .fl_addr_w('{default:'0}), .fl_blk_a(), .fl_sc_a(), .fl_blk_w(), .fl_sc_w());

    // ------------------------------------------------------------------ the two feeders
    logic lf_start, df_start;

    lane_feeder #(.BLOCK(BLOCK), .LANES(LANES)) u_lf (
        .clk(clk), .clr(clr), .start(lf_start),
        .base_a(base_a), .ng_a(ng_a), .base_g(base_z), .ng_g(16'd1),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .row_en(fd_row_en), .row_tile(fd_row_tile), .row_bank(fd_row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_valid(row_valid),
        .quad_en(quad_en_lf), .quad_tile(quad_tile_lf), .quad_bank(quad_bank_lf),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia_lf), .iw(iw_lf), .sc_a(sca_lf), .sc_w(scw_lf),
        .dbg_ta(), .dbg_ba(), .dbg_tg(), .dbg_bg0(), .dbg_issued());

    da_feeder #(.BLOCK(BLOCK), .LANES(LANES)) u_df (
        .clk(clk), .clr(clr), .start(df_start),
        .base_z(base_z), .ng_z(16'd1), .base_w(base_w), .ng_w(ng_w),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .col_en(col_en), .col_tile(col_tile), .col_nib(col_nib),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(quad_en_df), .quad_tile(quad_tile_df), .quad_bank(quad_bank_df),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia_df), .iw(iw_df), .sc_a(sca_df), .sc_w(scw_df),
        .dbg_zt(), .dbg_zp(), .dbg_wt(), .dbg_wbank(), .dbg_issued());

    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            for (int i = 0; i < BLOCK; i++) begin
                ia[l][i] = mode_w ? ia_lf[l][i] : ia_df[l][i];
                iw[l][i] = mode_w ? iw_lf[l][i] : iw_df[l][i];
            end
            sc_a[l] = mode_w ? sca_lf[l] : sca_df[l];
            sc_w[l] = mode_w ? scw_lf[l] : scw_df[l];
        end
    end

    // ------------------------------------------------------------------ the reduction, one instance, two passes
    always_comb begin
        if (mode_w) begin
            dg_p = p_g_dw; dg_m = n_feat; dg_n = n_cls;  dg_b = 8'(nb_a);
        end else begin
            dg_p = p_g_da; dg_m = n_img;  dg_n = n_feat; dg_b = 8'd1;
        end
    end

    dgemm #(.LANES(LANES)) u_dg (
        .clk(clk), .clr(clr), .start(dg_start), .hold(hold), .n_m(dg_m), .n_n(dg_n), .n_b(dg_b), .p_exp(dg_p),
        .busy(dg_busy), .done(dg_done), .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(), .o_n0(), .o_b(), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    // ------------------------------------------------------------------ the ports of the run
    assign busy    = (st != S_IDLE) && (st != S_DONE);
    assign done    = (st == S_DONE);
    assign win_req = (st == S_ASK_A) || (st == S_ASK_Z) || (st == S_ASK_W);
    assign win_sel = (st == S_ASK_Z) ? 2'd1 : (st == S_ASK_W) ? 2'd2 : 2'd0;

    assign dw_take = take && mode_w;
    assign da_take = take && !mode_w;
    assign dw_m    = r_m;
    assign dw_n0   = r_n0;
    assign da_m    = r_m;
    assign da_n0   = r_n0;

    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            dw_acc[l] = acc[l];
            da_acc[l] = acc[l];
        end
    end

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
            dg_start   <= 1'b0;
            lf_start   <= 1'b0;
            df_start   <= 1'b0;
            mode_w     <= 1'b1;
            busy_seen  <= 1'b0;
            rb_on      <= 1'b0;
            t_a        <= '0;
            t_z        <= '0;
            t_w        <= '0;
        end else begin
            enc_start <= 1'b0;
            dg_start  <= 1'b0;
            lf_start  <= 1'b0;
            df_start  <= 1'b0;
            case (st)
                S_IDLE: if (start) begin rb_on <= 1'b0; enc_sel <= 2'd0; st <= S_ASK_A; end

                S_ASK_A:   if (win_ack) st <= S_ENC_A;
                S_ENC_A:   begin enc_sel <= 2'd0; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_A_W; end
                S_ENC_A_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_a <= enc_tiles; st <= S_ASK_Z; end
                end

                S_ASK_Z:   if (win_ack) st <= S_ENC_Z;
                S_ENC_Z:   begin enc_sel <= 2'd1; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_Z_W; end
                S_ENC_Z_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_z <= enc_tiles; st <= S_ASK_W; end
                end

                S_ASK_W:   if (win_ack) st <= S_ENC_W;
                S_ENC_W:   begin enc_sel <= 2'd2; enc_start <= 1'b1; busy_seen <= 1'b0; st <= S_ENC_W_W; end
                S_ENC_W_W: begin
                    busy_seen <= busy_seen || enc_busy;
                    if ((busy_seen || enc_busy) && enc_done) begin t_w <= enc_tiles; st <= S_DW; end
                end

                S_DW: begin
                    mode_w    <= 1'b1;
                    lf_start  <= 1'b1;
                    dg_start  <= 1'b1;
                    busy_seen <= 1'b0;
                    st        <= S_DW_W;
                end
                S_DW_W: begin
                    busy_seen <= busy_seen || dg_busy;
                    if ((busy_seen || dg_busy) && dg_done) st <= S_DA;
                end

                S_DA: begin
                    mode_w    <= 1'b0;
                    df_start  <= 1'b1;
                    dg_start  <= 1'b1;
                    busy_seen <= 1'b0;
                    st        <= S_DA_W;
                end
                S_DA_W: begin
                    busy_seen <= busy_seen || dg_busy;
                    if ((busy_seen || dg_busy) && dg_done) begin rb_on <= 1'b1; st <= S_DONE; end
                end

                S_DONE: st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
