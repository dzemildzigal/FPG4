`timescale 1ns/1ps

// train_step: one training step's order, over the blocks that are already proven.
//
// WHAT A STEP IS, in `fixp_train.train_step`'s own order: for each layer, from the last to the first, reduce the weight
// gradient and the activation gradient from the tile store, write both into the layer's state record, and rotate the
// activation gradient into the previous layer's `dz`. Then walk every tensor's record through the optimizer, once.
//
// THIS FILE OWNS THE ORDER AND NOTHING ELSE. It instantiates the stage sequencer, two record writers, the rotation chain and
// the optimizer walk, and it starts them in the order the reference starts them. Every arithmetic block inside is the one
// with its own bench; this file has no arithmetic of its own.
//
// WHY TWO RECORD WRITERS. The weight gradient and the activation gradient come out of the same reduction pass, in that
// order, one take each clock. A single writer cannot serve them: it would need its `start` between the two, and the two
// streams are not separated by a gap it can see. Two writers, each started before the pass begins and each waiting for its
// own stream, keep both handshakes real.
//
// WHY THE ROTATION IS AFTER THE WRITER. `dz_chain` reads the answer window, which the activation-gradient reduction fills,
// so the rotation for layer L cannot start until layer L's reduction is finished. The order is a dependency, not a choice.

module train_step
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned BLOCK  = 16,
    parameter int unsigned LANES  = 4,
    parameter int unsigned DW     = 40,
    parameter int unsigned AW     = 6,
    parameter int unsigned BAW    = 3,
    parameter int unsigned GAW    = 2,
    parameter int unsigned TAW    = 8,
    parameter int unsigned NT     = 256,       // tiles: 4,096 blocks of sixteen = the board's model store
    parameter int unsigned GW     = 48,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned ACC_DEPTH = 2048,
    parameter int unsigned N_HP  = 1
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     start,
    input  logic                     rec_stall,       // the DDR record master's buffers are full: freeze both writers

    // ---- THE FORWARD PASS: the same engine, 1-D blocking (`st_mode = 0`). The parent loads 1-D blocks into the
    // store and drains the answers; the training step's own sequence is untouched when `fwd_start` is low.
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

    // ---- the layer descriptors, one entry per layer
    input  logic signed [8:0]        p_a[NLAYER], p_z[NLAYER], p_w[NLAYER], p_g_dw[NLAYER], p_g_da[NLAYER],
    input  logic [15:0]              n_img[NLAYER], n_feat[NLAYER], n_cls[NLAYER],
    input  logic [15:0]              nb_a[NLAYER], ng_a[NLAYER], ng_w[NLAYER],
    input  logic [15:0]              base_a[NLAYER], base_z[NLAYER], base_w[NLAYER],
    input  logic [RAW-1:0]           rec_base[NLAYER], rec_stride[NLAYER],
    input  logic [15:0]              nrec_w[NLAYER], nrec_a[NLAYER],
    input  logic [15:0]              goff_w,          // the gradient's first word: 20 weight, 26 bias
    input  logic [15:0]              goff_a,

    // ---- the optimizer's per-layer descriptor: the point, the gradient's point, the constants
    input  logic [31:0]              opt_nblk_w[NLAYER], opt_nblk_b[NLAYER],
    input  logic [PW-1:0]            opt_P_w[NLAYER], opt_P_b[NLAYER],
    input  logic [PW-1:0]            opt_pg_w[NLAYER], opt_pg_b[NLAYER],
    input  logic signed [47:0]       opt_ct_w[NLAYER], opt_ct_b[NLAYER],
    input  logic signed [47:0]       opt_at_w[NLAYER], opt_at_b[NLAYER],
    output logic                     opt_w_start,
    output logic                     opt_b_start,

    // ---- the operand window, handed up to whoever fills it
    output logic                     win_req,
    output logic [1:0]               win_sel,
    input  logic                     win_ack,
    input  logic                     wn_wr_en,
    input  logic [BAW-1:0]           wn_wr_blk,
    input  logic [3:0]               wn_wr_img,
    input  logic [AW-1:0]            wn_wr_pos,
    input  logic signed [DW-1:0]     wn_wr_val,

    // ---- the tile store's readback
    input  logic [TAW-1:0]           rb_tile,
    input  logic [3:0]               rb_bank,
    input  logic                     rb_en,
    // THE STORE IS INSIDE `stage_seq`, so its answers come OUT of this block (fault 194's inverse: a passthrough owned by a
    // child is an output here, and an input only when the parent owns the memory).
    output payload_t                 row_block[BLOCK],
    output scale_t                   row_scale,
    output logic [BLOCK-1:0]         row_msk,
    output logic                     row_valid,

    // ---- the answer window: the reduction's activation-gradient takes go out, the rotation's reads come in
    input  logic                     an_rdy,
    output logic                     an_wr_en,
    output logic [2:0]               an_wr_blk,       // which image block, from the answer's row
    output logic [3:0]               an_wr_img,       // which image inside it
    output logic [5:0]               an_wr_f0,        // the first feature of the lane group, up to sixty
    output logic signed [GW-1:0]     an_wr_v[LANES],
    output logic                     an_col_en,
    output logic [BAW-1:0]           an_col_blk,
    output logic [AW-1:0]            an_col_pos,
    input  logic signed [GW-1:0]     an_col_vec[BLOCK],
    input  logic                     an_col_valid,

    // ---- the stored rectifier mask: asked here, answered by the store inside `stage_seq`
    output logic                     mk_en,
    output logic [15:0]              mk_tile,
    output logic [3:0]               mk_bank,
    output logic [BLOCK-1:0]         mk_bits,
    output logic                     mk_valid,

    // ---- the next layer's dz, straight from the chain
    output logic                     dz_en,
    output logic [15:0]              dz_img,
    output logic [15:0]              dz_f0,
    output logic signed [GW+3:0]     dz_v[BLOCK],

    // ---- the records, on their way to DDR
    output logic                     dwr_en,
    output logic [RAW-1:0]           dwr_addr,
    output logic [63:0]              dwr_data,

    // ---- the optimizer, one walk per tensor
    output logic                     opt_start,
    output logic [31:0]              opt_nblk,
    output logic [PW-1:0]            opt_P,
    output logic [PW-1:0]            opt_pg,
    output logic signed [47:0]       opt_ct,
    output logic signed [47:0]       opt_at,
    output logic [1:0]               opt_layer,
    output logic                     opt_phase,
    input  logic                     opt_w_done,
    input  logic                     opt_b_done,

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

    // TWO BITS PER PHASE: nought idle, one the stage, two the rotation, three the optimizer.
    // S_MUL COMPUTES `stride * nrec_w` FOR THE ACTIVATION WRITER'S BASE, sixteen clocks before each layer's stage.
    // It used to be a combinational 32x16 multiply (`after_w`), which the block design's module-reference synthesis
    // turned into a DSP48E1 and, under -max_dsp 0, into a LUT multiplier of about a thousand LUTs. Sixteen clocks
    // against the stage's twenty-one thousand cost nothing.
    typedef enum logic [3:0] {S_IDLE, S_MUL, S_STAGE, S_STAGE_W, S_ROT, S_ROT_W, S_NEXT, S_OPT, S_OPT_W, S_DONE} state_e;
    state_e st = S_IDLE;

    logic [3:0]  lay;              // the layer this step is on, counted DOWN from NLAYER-1
    logic [31:0] clk_q;

    logic [RAW-1:0] mul_a, mul_acc, da_base_q;
    logic [15:0]    mul_b;
    logic [4:0]     mul_cnt;

    // ---- the stage sequencer
    logic        ss_busy, ss_done;
    logic        ss_dw_take, ss_da_take;
    logic [15:0] ss_dw_m, ss_dw_n0, ss_da_m, ss_da_n0;
    logic signed [GW-1:0] ss_dw_acc[LANES], ss_da_acc[LANES];
    logic [31:0] tiles_a, tiles_z, tiles_w, ss_clocks;

    // ---- ONE shared record writer (dW and dA never write at the same time)
    logic                 grad_rdy, grad_busy, grad_done, grad_wr_en;
    logic [RAW-1:0]       grad_wr_addr;
    logic [63:0]          grad_wr_data;
    logic [15:0]          grad_rec_dbg;
    logic [3:0]           grad_beat_dbg;
    logic                 da_phase, da_pending, cfg_da, start_da, start_grad, use_da_cfg;
    logic                 dw_rdy, da_rdy, dw_fire, da_fire;
    logic                 dw_done, da_done;
    logic [LANES*GW-1:0]  dw_lane_g, da_lane_g;

    // ---- the rotation
    logic        ch_busy, ch_done;

    // the mask's answer is the store's row answer, so its valid is the same signal
    assign mk_valid = row_valid;
    logic [3:0]  ch_blk;

    // ---- the optimizer
    logic        ts_busy, ts_done;

    localparam int unsigned OW = GW + 4;

    // EVERY ANSWER IS LATCHED, because `done` is one clock. A wait state that reads the live signal misses an answer that
    // lands on the clock the state is entered, and a step then waits forever on a block that has already finished
    // (fault 175: `done` is a level, not a pulse — so a caller that cannot see the level takes the edge instead).
    logic ss_ok, dw_ok, da_ok, ch_ok, ts_ok;
    logic [3:0] st_q;

    // The latch clears when a phase is ENTERED, so each phase starts from a clean slate and the FSM never touches these.
    logic start_q;

    always_ff @(posedge clk) begin
        st_q    <= st;
        start_q <= start;
        // THE CLEAR IS ON THE START'S EDGE, NOT ITS LEVEL. A parent that holds `start` high for the whole step — which is what a
        // host's `go` bit does — cleared every answer latch on every clock, and the step then waited for ever on three blocks
        // that had already finished (fault 201).
        if (clr || (start && !start_q)) begin
            ss_ok <= 1'b0; dw_ok <= 1'b0; da_ok <= 1'b0; ch_ok <= 1'b0; ts_ok <= 1'b0;
        end else if (st == S_STAGE && st_q != S_STAGE) begin
            // THE ENTRY CLOCK CLEARS AND DOES NOT LATCH. The writers hold `done` as a LEVEL in S_DONE, left high from
            // the previous layer, and a later `if (da_done) da_ok <= 1` in the same block WON over the clear: layer
            // nought entered S_STAGE_W with dw_ok and da_ok already one and left it when the stage finished, while
            // its dA writer was still writing the last record (10 of 768 record words lost; tb_engine_top found it).
            ss_ok <= 1'b0; dw_ok <= 1'b0; da_ok <= 1'b0;
        end else if (st == S_ROT && st_q != S_ROT) begin
            ch_ok <= 1'b0;
        end else if (st == S_OPT && st_q != S_OPT) begin
            ts_ok <= 1'b0;
        end else begin
            if (ss_done) ss_ok <= 1'b1;
            if (dw_done) dw_ok <= 1'b1;
            if (da_done) da_ok <= 1'b1;
            if (ch_done) ch_ok <= 1'b1;
            if (ts_done) ts_ok <= 1'b1;
        end
    end

    // The activation gradient's record area begins after the weight gradient's, because one layer's weight part is
    // `nrec_w` records of a fixed stride. This is ADR-049's layout in words. The product is `da_base_q`, computed by
    // the S_MUL shift-add below.

    // THE PACING. `grad_rec` takes four values into 64-bit words, so it needs three clocks for every take the reduction
    // issues in one. The take is not dropped: the reduction is held while the writer for that stream is not ready, and the
    // answer stays on its ports until it is taken.
    logic hold;
    // THE TWO CONSUMERS ACCEPT ON ONE CLOCK: a held take was accepted by the ready one and again by the other.
    assign dw_rdy  = grad_rdy && !cfg_da;
    assign da_rdy  = grad_rdy &&  cfg_da;
    assign dw_fire = ss_dw_take && dw_rdy;
    assign da_fire = ss_da_take && da_rdy && an_rdy;
    assign dw_done = grad_done && !cfg_da;
    assign da_done = grad_done &&  cfg_da;
    assign use_da_cfg = da_pending;
    assign start_da   = da_pending && !grad_busy && (st != S_MUL);
    assign start_grad = (st == S_STAGE) || start_da;

    always_comb begin
        // THE ANSWER WINDOW IS A THIRD CONSUMER OF THE dA TAKE: the take is four features written over four clocks, so
        // the stream is held until the window is ready to accept it.
        hold = (ss_dw_take && !dw_rdy) || (ss_da_take && !(da_rdy && an_rdy));
    end

    // THE REDUCTION'S TAKES, gathered into the writer's four-lane shape.
    always_comb begin
        dw_lane_g = '0;
        da_lane_g = '0;
        for (int l = 0; l < LANES; l++) begin
            dw_lane_g[l*GW +: GW] = ss_dw_acc[l];
            da_lane_g[l*GW +: GW] = ss_da_acc[l];
        end
    end

    stage_seq #(.BLOCK(BLOCK), .LANES(LANES), .DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW), .NT(NT), .GW(GW),
                .ACC_DEPTH(ACC_DEPTH), .N_HP(N_HP))
    u_stage (
        .clk(clk), .clr(clr), .start((st == S_STAGE) || fwd_start), .hold(hold),
        .p_a(p_a[lay]), .p_z(p_z[lay]), .p_w(p_w[lay]), .p_g_dw(p_g_dw[lay]), .p_g_da(p_g_da[lay]),
        .n_img(n_img[lay]), .n_feat(n_feat[lay]), .n_cls(n_cls[lay]),
        .nb_a(nb_a[lay]), .ng_a(ng_a[lay]), .ng_w(ng_w[lay]),
        .base_a(base_a[lay]), .base_z(base_z[lay]), .base_w(base_w[lay]),
        // THE FORWARD PASS AND THE GRADIENT STAGES SHARE THIS ONE STAGE SEQUENCER.
        // `fwd_mode` is read on the start edge only, so it is driven by the pulse itself.
        .fwd_mode(fwd_start), .fwd_kb(fwd_kb), .fwd_n(fwd_n), .fwd_m(fwd_m),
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
        .dbg_phase(dbg_phase), .walk_busy(walk_busy), .da_phase(da_phase),
        .blk_we(blk_we), .blk_addr(blk_addr), .blk_data(blk_data), .blk_scale(blk_scale), .blk_msk(blk_msk),
        .fw_take(fw_take), .fw_acc(fw_acc),
        .busy(ss_busy), .done(ss_done),
        .win_req(win_req), .win_sel(win_sel), .win_ack(win_ack),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos), .wn_wr_val(wn_wr_val),
        .dw_take(ss_dw_take), .dw_m(ss_dw_m), .dw_n0(ss_dw_n0), .dw_acc(ss_dw_acc),
        .da_take(ss_da_take), .da_m(ss_da_m), .da_n0(ss_da_n0), .da_acc(ss_da_acc),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits),
        .rb_tile(rb_tile), .rb_bank(rb_bank), .rb_en(rb_en),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .tiles_a(tiles_a), .tiles_z(tiles_z), .tiles_w(tiles_w), .clocks(ss_clocks),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_mag_now(tmax_mag_now), .tmax_done(tmax_done));

    // ONE RECORD WRITER FOR BOTH GRADIENTS. The stream is the same `as_rdata` for dW and dA, and the
    // two passes are sequential, so a second copy of the 768-bit hold and its 12:1 word mux is unused
    // during either pass. It loads the dW configuration on S_STAGE and the dA configuration when the
    // stage sequencer announces the dA walk.
    grad_rec #(.N(16), .GW(GW), .AW(RAW), .LANES(LANES)) u_grad (
        .clk(clk), .clr(clr),
        .start(start_grad), .stall(rec_stall),
        .base(use_da_cfg ? da_base_q : rec_base[lay]),
        .stride(rec_stride[lay]),
        .nrec(use_da_cfg ? nrec_a[lay] : nrec_w[lay]),
        .goff(use_da_cfg ? goff_a : goff_w),
        .vld(dw_fire || da_fire), .lane_g(dw_lane_g),
        .wr_en(grad_wr_en), .wr_addr(grad_wr_addr), .wr_data(grad_wr_data),
        .dbg_rec(grad_rec_dbg), .dbg_beat(grad_beat_dbg),
        .ready(grad_rdy), .busy(grad_busy), .done(grad_done));

    // THE ANSWER WINDOW'S WRITE PORT IS THE REDUCTION'S OTHER CONSUMER: four features of one image, one take each clock.
    assign an_wr_en  = da_fire;
    assign an_wr_blk = ss_da_m[7:4];
    assign an_wr_img = ss_da_m[3:0];
    assign an_wr_f0  = ss_da_n0[5:0];
    always_comb begin
        for (int l = 0; l < LANES; l++) an_wr_v[l] = ss_da_acc[l];
    end

    dz_chain #(.BLOCK(BLOCK), .LANES(LANES), .W(GW), .OW(OW), .GW(GW), .AW(AW), .BAW(BAW)) u_chain (
        .clk(clk), .clr(clr), .start(st == S_ROT),
        .nb_img(nb_a[lay]), .ngrp(16'(n_feat[lay] / BLOCK)), .base_a(base_a[lay]), .ng_a(ng_a[lay]),
        .busy(ch_busy), .done(ch_done),
        .an_col_en(an_col_en), .an_col_blk(an_col_blk), .an_col_pos(an_col_pos),
        .an_col_vec(an_col_vec), .an_col_valid(an_col_valid),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .out_en(dz_en), .out_img(dz_img), .out_f0(dz_f0), .out_v(dz_v),
        .ntake_q(), .clocks());

    // THE OPTIMIZER WALK, over every layer's records.
    train_seq #(.NLAYER(NLAYER), .PW(PW), .AW(48)) u_opt (
        .clk(clk), .clr(clr), .start(st == S_OPT),
        .nblk_w(opt_nblk_w), .nblk_b(opt_nblk_b),
        .P_w(opt_P_w), .pg_w(opt_pg_w), .P_b(opt_P_b), .pg_b(opt_pg_b),
        .ct_w(opt_ct_w), .at_w(opt_at_w), .ct_b(opt_ct_b), .at_b(opt_at_b),
        .w_start(opt_w_start), .b_start(opt_b_start),
        .nblk_o(opt_nblk), .P_o(opt_P), .pg_o(opt_pg), .ct_o(opt_ct), .at_o(opt_at),
        .w_done(opt_w_done), .b_done(opt_b_done),
        .layer_o(opt_layer), .phase_o(opt_phase), .busy(ts_busy), .done(ts_done));

    // THE RECORD WRITERS SHARE ONE DDR PORT. Only one of them is live at a time, because the weight stream finishes before
    // the activation stream starts, so the mux follows the stream that is live and needs no arbitration.
    assign dwr_en   = (st == S_STAGE || st == S_STAGE_W) ? grad_wr_en : 1'b0;
    assign dwr_addr = grad_wr_addr;
    assign dwr_data = grad_wr_data;

    assign layer_q = lay;
    assign fwd_busy = ss_busy;
    assign fwd_done = ss_done;
    assign busy    = (st != S_IDLE) && (st != S_DONE);
    assign done    = (st == S_DONE);

    always_ff @(posedge clk) begin
        if (clr) clk_q <= '0;
        else if (busy) clk_q <= clk_q + 32'd1;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st  <= S_IDLE;
            lay <= '0;              // the layer counter feeds STATUS: unreset it read X before the first step
            mul_a <= '0; mul_b <= '0; mul_acc <= '0; mul_cnt <= '0; da_base_q <= '0;
            cfg_da <= 1'b0; da_pending <= 1'b0;
        end else begin
            if (da_phase) da_pending <= 1'b1;
            if (start_da) begin
                cfg_da     <= 1'b1;
                da_pending <= 1'b0;
            end
            case (st)
                S_IDLE:  if (start) begin
                    lay     <= 4'(NLAYER - 1);
                    mul_a   <= rec_stride[NLAYER - 1];
                    mul_b   <= nrec_w[NLAYER - 1];
                    mul_acc <= '0;
                    mul_cnt <= 5'd0;
                    st      <= S_MUL;
                end
                // sixteen shift-add clocks; the last bit lands in the value latched at the end
                S_MUL: begin
                    if (mul_b[0]) mul_acc <= mul_acc + mul_a;
                    mul_a <= mul_a << 1;
                    mul_b <= {1'b0, mul_b[15:1]};
                    if (mul_cnt == 5'd15) begin
                        da_base_q <= rec_base[lay] + (mul_b[0] ? (mul_acc + mul_a) : mul_acc);
                        cfg_da <= 1'b0;
                        da_pending <= 1'b0;
                        st <= S_STAGE;
                    end else begin
                        mul_cnt <= mul_cnt + 5'd1;
                    end
                end
                // THE STAGE IS DONE WHEN THE REDUCTION AND BOTH WRITERS ARE. A writer that is still flushing at take 1,024
                // has records left, and a step that leaves them unwritten writes the next layer over the top of them.
                S_STAGE: st <= S_STAGE_W;
                // THE LAST LAYER HAS NO LAYER BELOW IT, so it does not rotate at all: the phase is skipped, not entered
                // and abandoned. A phase that is entered still starts its block, and a chain started for the last layer
                // rotates a gradient that nothing will read.
                S_STAGE_W: if (ss_ok && dw_ok && da_ok) st <= (lay == 4'd0) ? S_NEXT : S_ROT;
                S_ROT:   st <= S_ROT_W;
                S_ROT_W: if (ch_ok) st <= S_NEXT;
                S_NEXT:  if (lay == 4'd0) st <= S_OPT;
                         else begin
                             lay     <= lay - 4'd1;
                             mul_a   <= rec_stride[lay - 4'd1];
                             mul_b   <= nrec_w[lay - 4'd1];
                             mul_acc <= '0;
                             mul_cnt <= 5'd0;
                             st      <= S_MUL;
                         end
                S_OPT:   st <= S_OPT_W;
                S_OPT_W: if (ts_ok) st <= S_DONE;
                S_DONE:  if (!start) st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

    assign clocks = clk_q;

endmodule
