`timescale 1ns/1ps

// fwd_engine.sv — THE STREAMING ENGINE = `fwd_shell` + the ONE engine (`train_top`/`stage_seq`/`engine_core`).
//
// This module keeps the port list the inference benches were written against. It owns no arithmetic, no walker, no
// lane and no store of its own: the shell is `fwd_shell`, and the engine inside `train_top` is the same one engine
// that carries training. The training mechanisms exist in this instantiation but never start (`start` tied low).
//
// THE SHIPPED TOP IS `engine_top`, which instantiates `fwd_shell` and `train_top` directly with the training ports
// wired to its host window. This wrapper exists so the streaming benches exercise the shipped shell and the one
// engine without an AXI master.
module fwd_engine
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 12,     // twelve bits for four thousand blocks
    parameter int unsigned DEPTH = 4096,   // the tile memory, four thousand and ninety six blocks
    // THE ACCUMULATOR DEPTH IS NOT THE TILE DEPTH. It holds the answers, four 48 bit accumulators per word, and 1,024
    // words covers 256 images of sixteen outputs. Tying it to the tile depth doubled it for nothing and cost 24 block
    // RAM tiles.
    parameter int unsigned ACC_DEPTH = 1024,
    // THE STRIDE OF ONE IMAGE'S REGION IN THE ACCUMULATOR STORE, and it is not `acc_words`. `acc_words` is the words the
    // LAST layer walks, which is twelve for the fixture, while layers zero and one each write sixteen: every layer of an
    // image writes from the image's own base. A region of `acc_words` therefore hands the next image addresses that this
    // image's own first two layers are still using, and it is harmless only while one image runs at a time.
    // SIXTEEN ADDRESSES IS SIXTY FOUR OUTPUTS, the widest layer this array can hold (`rtl-plan` 5.68, precondition one).
    parameter int unsigned ACC_RGN = 16,
    // THE STRIDE OF ONE IMAGE'S REGION IN THE ENCODER'S OUTPUT, in blocks. A region holds every block the model encodes
    // for one image: two encoded layers of four blocks is eight. (Precondition three.)
    parameter int unsigned ENC_RGN = 8,
    parameter int unsigned LANES = 4,
    parameter scale_fmt_e FMT    = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40   // the point the case's vectors were computed at
)(
    input  logic                    clk,
    input  logic                    clr,

    // the store arrives as a byte stream, seventeen beats per block, through the bridge
    input  logic                    s_valid,
    // A WHOLE BLOCK PER CLOCK, NOT A BYTE. See `axis_block_asm`: seventeen bytes of the stream arrive together.
    input  payload_t                s_block[BLOCK],
    input  scale_t                  s_scale,
    output logic                    s_ready,
    input  logic [AW-1:0]           base_addr,
    // THE RING, carried straight through to the bridge. `win_n` zero is a store load.
    input  logic [AW-1:0]           win_base,
    input  logic [AW-1:0]           win_blk,
    input  logic [4:0]              win_n,
    input  logic                    win_start,
    output logic [4:0]              win_credits,
    output logic [4:0]              win_w,
    output logic [15:0]             win_bcnt,
    // THE ACTIVATION BASE THIS RUN ACTUALLY USED. The gate records it at the start of every run, because a run that
    // starts one clock too early reads the PREVIOUS window and nothing else in the design shows it.
    output logic [AW-1:0]           ac_base_dbg,
    // HOW MANY CLOCKS THE ENGINE SPENT WAITING FOR THE STREAM. Without this number the difference between twelve
    // microseconds of arithmetic and nineteen and a half microseconds per image is a guess, and guessing cost three
    // wrong theories and two builds.
    output logic [31:0]             wait_cycles,
    output logic [31:0]             idle_cycles,
    output logic [31:0]             noreq_cycles,
    output logic [31:0]             tick32,      // a free clock counter, cleared by `clr`
    output logic [31:0]             last_run_at, // the clock of the final finished run
    output logic [31:0]             done_at,     // the clock the processing system could first have seen `done`
    output logic [31:0]             words_loaded,

    // the descriptor
    input  logic [7:0]              d_kb,
    input  logic [7:0]              d_n,
    input  logic [7:0]              d_m,
    input  logic [AW-1:0]           d_ac_base,
    input  logic [AW-1:0]           d_wc_base,
    input  logic signed [8:0]       d_p_exp,     // the layer point, from the descriptor
    input  logic signed [8:0]       d_p_next,    // the next layer's point, for the requantisation between layers
    // HOW MANY IMAGES ONE START RUNS. Zero or one means one image per start, which is the old behaviour and every
    // existing script and bench keeps it. Above one the engine advances the activation window itself.
    // THE IMAGE COUNT IS SIXTEEN BITS. Eight bits made a batch of two hundred and fifty five the largest a single
    // transfer could carry, and the MNIST test set is ten thousand images, so the processing system paid forty one
    // batch setups for a run that needs one.
    input  logic [15:0]             d_img_n,
    input  logic [AW-1:0]           d_acc_words,  // accumulator words one image uses, for the offset of the next one
    // THE LAYER WALK. This block needs two facts from the descriptor that the run registers do not carry: whether the
    // entry it is running ends the model, and where this layer's bias starts in the bias store.
    input  logic                    model_en,    // CTRL bit 5: walk the whole model instead of one layer
    input  logic                    desc_last,   // the entry now addressed ends the model
    input  logic [AW-1:0]           d_bias_base, // first bias word of this layer
    input  logic                    quiet,       // the way out and the encoder hold nothing. Built in `fwd_top`
    output logic                    run_done,    // one clock per finished run, for the ring
    output logic                    img_done,    // one clock per finished image, for the ring's window release
    output logic [AW-1:0]           acc_base_o,  // where this image's answers are, for the read out walk
    // THE WALK NEEDS THREE FACTS ABOUT THE LAYER IT WALKS, and they must be the FACTS OF THE RUN and not of the address the
    // loop has reached. With one context those are the same value. With two they are not. See `rtl-plan` 5.78.
    output logic [AW-1:0]           run_words_o, // accumulator addresses this layer produced
    output logic                    run_last_o,  // this layer is the last of the model
    output logic [AW-1:0]           run_enc_o,   // where this layer's encoder blocks go
    output logic                    acc_over,    // sticky: this batch does not fit the store
    output logic                    batch_done,  // one clock per finished BATCH, the only thing that may start a read out
    // THE WALK IS THE LAST IMAGE OF THE BATCH, as a level, for the walk that is running now. `img_cnt` counts images
    // finished, and it is only ever advanced by the LAST layer of an image, so during the last layer's walk of image i
    // it reads i. `fwd_top` needs this to raise `tlast` once per batch and not once per image.
    output logic                    batch_last_img,
    output logic [3:0]              mlayer,      // the layer being run, which is also its descriptor index
    output logic [7:0]              stall,       // clocks the layer boundary waited, saturating at 255
    input  logic                    relu_en,     // the run time activation choice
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
    input  logic [AW-1:0]           o_addr_in,    // the same address with the image boundary taken out, for the bias
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr_out,
    output logic signed [ACC_W-1:0] o_data[LANES],

    // THE THREE READ BACK PORTS. `dbg_word` is one store word exactly as the tile memory holds it, so the packing can
    // be checked against the bytes that were sent. `raw_acc` is one accumulator lane before the bias and before the
    // way out, so a wrong answer names itself as arithmetic or as the output stage. `fires32` counts sequencer fires
    // without the eight bit wrap of the bench port.
    input  logic [AW-1:0]           dbg_addr,
    input  logic                    dbg_req,
    output logic [71:0]             dbg_word,
    output logic signed [ACC_W-1:0] raw_acc,
    output logic [31:0]             fires32,
    output logic [31:0]             acc_stats,
    output logic [31:0]             busy_cycles,
    output logic [31:0]             wr_pulses,
    output logic [31:0]             first_fire,
    output logic [31:0]             bridge_bytes,
    output logic [31:0]             tick_eng,
    output logic [7:0]              fires,      // how many fires the sequencer issued, for the bench
    output logic [2:0]              phase,      // the sequencer phase, for the bench
    output logic                    acc_we_seen,// one pulse per accumulator write, for the bench

    // ---------------------------------------------------------------- the encoder, added 2026-12-04
    // THE ENCODER TURNS THIS LAYER'S SIXTEEN ANSWERS INTO THE NEXT LAYER'S INPUT BLOCK. It gathers from the way out, so
    // the values it sees already have the bias, the saturation and the activation. ADR-046, and the block is only
    // wired, not proven on silicon yet.
    input  logic                    enc_en,     // CTRL bit 3: gather sixteen answers and encode them
    input  logic                    enc_up,     // CTRL bit 4: the scale rule, 0 nearest, 1 at or above. ADR-032
    input  logic [AW-1:0]           enc_base,   // where the first encoded block is written in the tile memory
    output logic [31:0]             enc_blocks, // how many blocks the encoder finished
    output logic [31:0]             enc_clips,  // how many of those blocks had a value above six scale units
    output logic [31:0]             enc_drops,  // values refused because the sixteen slot buffer was full
    output logic [31:0]             enc_groups, // how many groups the collector accepted, so a shortfall names itself
    output logic [31:0]             enc_lost,   // blocks the encoder finished while the previous one was still unwritten
    output logic                    enc_hold,   // the collector is full, so the read out must wait
    output logic                    enc_pend    // a finished block is waiting to be written
);

    // ------------------------------------------------------------------ THE ONE ENGINE
    // THE HEART IS `stage_seq`'s `engine_core`, inside `train_top`. This module is the streaming shell (`fwd_shell`)
    // PLUS that one engine, with the training mechanisms present but never started (start tied low): the inference
    // benches drive the same shell the shipped top uses, and the engine they exercise is the one engine.
    logic                     eng_start, eng_rd_en, eng_busy, eng_done;
    logic [7:0]               eng_kb, eng_n, eng_m;
    logic                     eng_wstream;
    logic [AW-1:0]            eng_ac_base, eng_wc_base;
    logic [14:0]              eng_acc_base, eng_rd_addr;
    logic signed [8:0]        eng_p_exp;
    logic signed [ACC_W-1:0]  ext_rd_data[LANES];
    logic                     st_we;
    logic [14:0]              st_addr;
    payload_t                 st_block[BLOCK];
    scale_t                   st_scale;
    logic                     tap_lane_valid, tap_lane_last, tap_acc_we, tap_walk_busy;
    logic [14:0]              tap_acc_addr;
    logic signed [ACC_W-1:0]  tap_acc0;
    logic [31:0]              tap_first_fire;
    logic [7:0]               tap_fires;
    logic [2:0]               tap_phase;

    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`). The training side never runs here (`start` tied
    // low), so `sel_train` is tied low; its wires still connect so no port is left open.
    logic signed [8:0]        sh_enc_p_exp;
    logic                     sh_enc_start, sh_enc_up, sh_enc_amax_ok;
    logic signed [ACC_W-1:0]  sh_enc_v[BLOCK];
    logic                     sh_enc_vs[BLOCK];
    logic signed [ACC_W-1:0]  sh_enc_amax, sh_amax_mag;
    logic signed [ACC_W-1:0]  sh_mag_now[4];
    logic                     sh_enc_amax_take, sh_enc_clip, sh_enc_done;
    payload_t                 sh_enc_p[BLOCK];
    scale_t                   sh_enc_scale;
    logic                     sh_max_start, sh_max_valid, sh_max_last, sh_max_clr, sh_amax_done;
    logic signed [ACC_W-1:0]  sh_max_v[4];

    logic signed [8:0]        tenc_p_exp;
    logic                     tenc_start, tenc_up, tenc_amax_ok;
    logic signed [ACC_W-1:0]  tenc_v[BLOCK];
    logic                     tenc_vs[BLOCK];
    logic signed [ACC_W-1:0]  tenc_amax, tmax_mag;
    payload_t                 tenc_p[BLOCK];
    scale_t                   tenc_scale;
    logic                     tenc_clip, tenc_done;
    logic                     tmax_start, tmax_valid, tmax_last, tmax_done;
    logic signed [ACC_W-1:0]  tmax_v[4];
    logic signed [ACC_W-1:0]  ser_unused[4];
    logic                     o_relu_unused;
    logic signed [ACC_W:0]    o_sum_unused[LANES];
    logic signed [ACC_W-1:0]  o_data_shell[LANES];
    generate
        if (LANES == 64) begin : g_out_act
            always_comb for (int k = 0; k < LANES; k++)
                o_data[k] = act_sat(o_sum_unused[k], o_relu_unused);
        end else begin : g_out_pass
            always_comb for (int k = 0; k < LANES; k++)
                o_data[k] = o_data_shell[k];
        end
    endgenerate
    logic                     x_enc_done_unused, x_enc_clip_unused;
    payload_t                 x_enc_p_unused[BLOCK];
    scale_t                   x_enc_scale_unused;
    logic signed [ACC_W-1:0]  x_enc_v_zero[BLOCK];
    logic                     x_enc_vs_zero[BLOCK];
    always_comb begin
        for (int k = 0; k < BLOCK; k++) begin
            x_enc_v_zero[k]  = '0;
            x_enc_vs_zero[k] = 1'b0;
        end
    end

    fwd_shell #(.AW(AW), .ACC_DEPTH(ACC_DEPTH), .ACC_RGN(ACC_RGN), .ENC_RGN(ENC_RGN), .LANES(LANES), .FMT(FMT)) u_shell (
        .clk(clk), .clr(clr),
        .s_valid(s_valid), .s_block(s_block), .s_msk('0), .s_scale(s_scale), .s_ready(s_ready), .base_addr(base_addr),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(win_start),
        .win_credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt),
        .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base), .d_wc_base(d_wc_base), .d_wstream(1'b0),
        .d_w_base(32'd0),
        .d_p_exp(d_p_exp),
        .d_p_next(d_p_next),
        .rot_mask(16'd0),
        .d_img_n(d_img_n), .d_acc_words(d_acc_words),
        .model_en(model_en), .desc_last(desc_last), .d_bias_base(d_bias_base), .quiet(quiet),
        .run_done(run_done), .img_done(img_done), .acc_base_o(acc_base_o),
        .run_words_o(run_words_o), .run_last_o(run_last_o), .run_enc_o(run_enc_o),
        .acc_over(acc_over), .batch_done(batch_done), .batch_last_img(batch_last_img),
        .mlayer(mlayer), .stall(stall), .relu_en(relu_en), .start(start), .busy(busy), .done(done),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .bw_lane_we(1'b0), .bw_lane_addr('0), .bw_lane_idx(7'd0), .bw_lane_data('0),
        .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in), .o_valid(o_valid), .o_addr_out(o_addr_out), .o_data(o_data_shell),
        .o_relu(o_relu_unused), .o_block(), .o_sum(o_sum_unused),
        .o_ser_valid(), .o_ser_idx(), .o_ser_data(ser_unused),
        .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles), .wr_pulses(wr_pulses),
        .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng), .fires(fires), .phase(phase),
        .acc_we_seen(acc_we_seen),
        .words_loaded(words_loaded), .wait_cycles(wait_cycles), .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at), .ac_base_dbg(ac_base_dbg),
        .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base), .enc_blocks(enc_blocks), .enc_clips(enc_clips),
        .enc_drops(enc_drops), .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_hold(enc_hold), .enc_pend(enc_pend),
        .eng_start(eng_start), .eng_kb(eng_kb), .eng_n(eng_n), .eng_m(eng_m), .eng_wstream(eng_wstream),
        .wload_start(), .wload_tiles(), .wload_kb(), .wload_base(), .wload_beats(), .wload_pbeats(), .wload_poff(),
        .eng_ac_base(eng_ac_base), .eng_wc_base(eng_wc_base), .eng_acc_base(eng_acc_base), .eng_p_exp(eng_p_exp),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_walk_busy(tap_walk_busy),
        .eng_rd_en(eng_rd_en), .eng_rd_addr(eng_rd_addr), .eng_rd_data(ext_rd_data),
        .st_we(st_we), .st_addr(st_addr), .st_block(st_block), .st_scale(st_scale),
        .tap_lane_valid(tap_lane_valid), .tap_lane_last(tap_lane_last), .tap_acc_we(tap_acc_we),
        .tap_acc_addr(tap_acc_addr), .tap_acc0(tap_acc0), .tap_first_fire(tap_first_fire),
        .tap_fires(tap_fires), .tap_phase(tap_phase),
        .sh_enc_p_exp(sh_enc_p_exp), .sh_enc_start(sh_enc_start), .sh_enc_up(sh_enc_up),
        .sh_enc_v(sh_enc_v), .sh_enc_vs(sh_enc_vs), .sh_enc_amax(sh_enc_amax), .sh_enc_amax_ok(sh_enc_amax_ok),
        .sh_enc_amax_take(sh_enc_amax_take), .sh_enc_p(sh_enc_p), .sh_enc_scale(sh_enc_scale),
        .sh_enc_clip(sh_enc_clip), .sh_enc_done(sh_enc_done),
        .sh_max_start(sh_max_start), .sh_max_valid(sh_max_valid), .sh_max_last(sh_max_last),
        .sh_max_v(sh_max_v), .sh_max_clr(sh_max_clr),
        .sh_amax_mag(sh_amax_mag), .sh_mag_now(sh_mag_now), .sh_amax_done(sh_amax_done),
        .x_enc_start(1'b0), .x_enc_p_exp(9'sd0), .x_enc_up(1'b0),
        .x_enc_v(x_enc_v_zero), .x_enc_vs(x_enc_vs_zero), .x_enc_amax('0),
        .x_enc_done(x_enc_done_unused), .x_enc_p(x_enc_p_unused),
        .x_enc_scale(x_enc_scale_unused), .x_enc_clip(x_enc_clip_unused));

    train_top #(.NLAYER(2), .BLOCK(BLOCK), .LANES(LANES), .DW(40), .GW(48), .PW(7), .NT(256), .TAW(8), .NB(8), .NF(64), .RAW(32))
    u_train (
        .clk(clk), .clr(clr), .start(1'b0), .mode(1'b0), .rec_stall(1'b0),
        .fwd_start(eng_start), .fwd_kb(eng_kb), .fwd_n(eng_n), .fwd_m(eng_m), .fwd_wstream(eng_wstream),
        .wl_start(1'b0), .wl_tiles('0), .wl_kb('0), .wl_beat_valid(1'b0), .wl_beat_data(64'd0),
        .wl_beat_ready(), .wl3_beat_valid(1'b0), .wl3_beat_data('{default:64'd0}), .wl3_beat_ready(),
        .wl_super_loaded(),
        .fwd_ac_base(14'(eng_ac_base)), .fwd_wc_base(14'(eng_wc_base)), .fwd_p(eng_p_exp),
        .fwd_acc_base(eng_acc_base), .fwd_ext_rd(1'b1),
        .ext_rd_en(eng_rd_en), .ext_rd_addr(eng_rd_addr), .ext_rd_data(ext_rd_data),
        .dbg_en(dbg_req), .dbg_addr(15'(dbg_addr)), .dbg_word(dbg_word),
        .dbg_lane_valid(tap_lane_valid), .dbg_acc_we(tap_acc_we), .dbg_acc_addr(tap_acc_addr),
        .dbg_acc0(tap_acc0), .dbg_first_fire(tap_first_fire), .dbg_fires(tap_fires), .dbg_phase(tap_phase),
        .walk_busy(tap_walk_busy),
        .blk_we(st_we), .blk_addr(14'(st_addr)), .blk_data(st_block), .blk_scale(st_scale), .blk_msk('0),
        .fw_take(), .fw_acc(), .fwd_busy(eng_busy), .fwd_done(eng_done),
        .p_a('{default:'0}), .p_z('{default:'0}), .p_w('{default:'0}), .p_g_dw('{default:'0}), .p_g_da('{default:'0}),
        .n_img('{default:'0}), .n_feat('{default:'0}), .n_cls('{default:'0}),
        .nb_a('{default:'0}), .ng_a('{default:'0}), .ng_w('{default:'0}),
        .base_a('{default:'0}), .base_z('{default:'0}), .base_w('{default:'0}),
        .rec_base('{default:'0}), .rec_stride('{default:'0}),
        .nrec_w('{default:'0}), .nrec_a('{default:'0}), .goff_w('0), .goff_a('0),
        .opt_nblk_w('{default:'0}), .opt_nblk_b('{default:'0}),
        .opt_P_w('{default:'0}), .opt_P_b('{default:'0}), .opt_pg_w('{default:'0}), .opt_pg_b('{default:'0}),
        .opt_ct_w('{default:'0}), .opt_ct_b('{default:'0}), .opt_at_w('{default:'0}), .opt_at_b('{default:'0}),
        .win_req(), .win_sel(), .win_ack(1'b0),
        .wn_wr_en(1'b0), .wn_wr_blk('0), .wn_wr_img('0), .wn_wr_pos('0), .wn_wr_val('0),
        .dwr_en(), .dwr_addr(), .dwr_data(),
        .opt_start(), .opt_w_start(), .opt_b_start(), .opt_nblk(), .opt_P(), .opt_pg(), .opt_ct(), .opt_at(),
        .opt_layer(), .opt_phase(), .opt_w_done(1'b0), .opt_b_done(1'b0),
        .layer_q(), .clocks(), .busy(), .done(),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_mag_now(sh_mag_now), .tmax_done(tmax_done));

    enc_share #(.FMT(FMT), .LANES(BLOCK), .QUNITS(2), .UNITS(LANES)) u_enc (
        .clk(clk), .clr(clr), .s_clr(clr), .s_max_clr(sh_max_clr), .sel_train(1'b0),
        .s_p_exp(sh_enc_p_exp), .s_start(sh_enc_start), .s_up(sh_enc_up),
        .s_v(sh_enc_v), .s_vs(sh_enc_vs), .s_amax(sh_enc_amax), .s_amax_ok(sh_enc_amax_ok),
        .s_amax_take(sh_enc_amax_take), .s_p(sh_enc_p), .s_scale(sh_enc_scale),
        .s_clip(sh_enc_clip), .s_done(sh_enc_done),
        .s_max_start(sh_max_start), .s_max_valid(sh_max_valid), .s_max_last(sh_max_last),
        .s_max_v(sh_max_v), .s_amax_mag(sh_amax_mag), .s_amax_done(sh_amax_done),
        .max_mag_now(sh_mag_now),
        .t_p_exp(tenc_p_exp), .t_start(tenc_start), .t_up(tenc_up),
        .t_v(tenc_v), .t_vs(tenc_vs), .t_amax(tenc_amax), .t_amax_ok(tenc_amax_ok),
        .t_p(tenc_p), .t_scale(tenc_scale), .t_clip(tenc_clip), .t_done(tenc_done),
        .t_max_start(tmax_start), .t_max_valid(tmax_valid), .t_max_last(tmax_last),
        .t_max_v(tmax_v), .t_amax_mag(tmax_mag), .t_amax_done(tmax_done),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

endmodule
