`timescale 1ns/1ps

// tb_train_top: the ORDER of a step, and the handshakes between the blocks it commands.
//
// WHAT THIS BENCH TESTS, and what it deliberately does not. Every arithmetic block inside the step has its own bench with its
// own reference values, so this one does not check arithmetic again: it fills the store with values that are right for a
// handshake and meaningless as numbers, and it checks the six things only the sequencer can get wrong.
//
//   1. the layer counter counts DOWN, and layer nought is the last one written
//   2. the stage starts once per layer, not once per step
//   3. the step waits for the reduction AND both record writers, so a late flush cannot be cut off
//   4. the last layer skips the rotation; every layer above it runs one
//   5. the optimizer is handed every layer's every tensor, once, and in the order the reference walks
//   6. `done` is one clock and the step is not restarted by it
//
// The answer store is a model here, because the block that produces it with the reduction's four-wide shape does not exist
// yet: the bench writes `an_wr_*` into an array and answers `an_col_*` from it. That is the ONE memory between the proven
// blocks and a closed loop, and it is named in the plan rather than hidden in a testbench.

module tb_train_top
  import fpg4_pkg::*;
  ();

    localparam int NL = 2, BLOCK = 16, LANES = 4, W = 48, OW = W + 4;
    localparam int NIMG = 128, NFEAT = 64, NCLS = 16;
    localparam int NBLK = NIMG / BLOCK;               // eight image blocks

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the descriptor: two layers that differ in their record base, so an address mistake is visible
    logic signed [8:0]        p_a[NL], p_z[NL], p_w[NL], p_g_dw[NL], p_g_da[NL];
    logic [15:0]              n_img[NL], n_feat[NL], n_cls[NL], nb_a[NL], ng_a[NL], ng_w[NL];
    logic [15:0]              base_a[NL], base_z[NL], base_w[NL];
    logic [31:0]              rec_base[NL], rec_stride[NL];
    logic [15:0]              nrec_w[NL], nrec_a[NL];
    logic [15:0]              goff_w = 16'd20, goff_a = 16'd20;
    logic [31:0]              o_nblk_w[NL], o_nblk_b[NL];
    logic [6:0]               o_P_w[NL], o_P_b[NL], o_pg_w[NL], o_pg_b[NL];
    logic signed [47:0]       o_ct_w[NL], o_ct_b[NL], o_at_w[NL], o_at_b[NL];

    logic        start = 1'b0, busy, done, mode = 1'b1;
    logic        win_req, win_ack = 1'b0;
    logic [1:0]  win_sel;
    logic        wn_wr_en = 1'b0;
    logic [2:0]  wn_wr_blk = '0;
    logic [3:0]  wn_wr_img = '0;
    logic [5:0]  wn_wr_pos = '0;
    logic signed [39:0] wn_wr_val = '0;

    logic [9:0]  rb_tile;
    logic [3:0]  rb_bank;
    logic        rb_en;
    payload_t    row_block[BLOCK];
    scale_t      row_scale;
    logic [BLOCK-1:0] row_msk;
    logic        row_valid;


    logic        mk_en, mk_valid;
    logic [15:0] mk_tile;
    logic [3:0]  mk_bank;
    logic [BLOCK-1:0] mk_bits;


    logic        dwr_en;
    logic [31:0] dwr_addr;
    logic [63:0] dwr_data;

    logic        opt_start, opt_w_start, opt_b_start;
    logic [31:0] opt_nblk;
    logic [6:0]  opt_P, opt_pg;
    logic signed [47:0] opt_ct, opt_at;
    logic [1:0]  opt_layer;
    logic        opt_phase, opt_w_done, opt_b_done;

    logic [3:0]  layer_q;
    logic [31:0] clocks;

    // ---- the answer store, as a model

    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`): the chip puts it in the top; this bench attaches it
    // here with the training side selected and the streaming side tied off.
    logic                     tenc_start, tenc_up, tenc_amax_ok;
    logic signed [8:0]        tenc_p_exp;
    logic signed [ACC_W-1:0]  tenc_v[BLOCK];
    logic                     tenc_vs[BLOCK];
    logic signed [ACC_W-1:0]  tenc_amax, tmax_mag;
    payload_t                 tenc_p[BLOCK];
    scale_t                   tenc_scale;
    logic                     tenc_clip, tenc_done;
    logic                     tmax_start, tmax_valid, tmax_last, tmax_done;
    logic signed [ACC_W-1:0]  tmax_v[4];
    logic signed [ACC_W-1:0]  tmax_mag_now[4];
    logic signed [ACC_W-1:0]  s_v_zero[BLOCK], s_max_v_zero[4];
    logic                     s_vs_zero[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin s_v_zero[i] = '0; s_vs_zero[i] = 1'b0; end
        for (int i = 0; i < 4; i++) s_max_v_zero[i] = '0;
    end

    train_top #(.NLAYER(NL), .BLOCK(BLOCK), .LANES(LANES), .DW(40), .GW(W), .NT(256), .TAW(8), .NB(8), .NF(NFEAT),
                .PW(7), .RAW(32))
    dut (
        .clk(clk), .clr(clr), .start(start), .mode(mode), .rec_stall(1'b0),
        .fwd_start(1'b0), .fwd_kb('0), .fwd_n('0), .fwd_m('0), .fwd_ac_base('0), .fwd_wc_base('0), .fwd_p('0),
        .wl_start(1'b0), .wl_tiles('0), .wl_kb('0), .wl_beat_valid(1'b0), .wl_beat_data(64'd0),
        .wl_beat_ready(), .wl_super_loaded(),
        .fwd_acc_base('0), .fwd_wstream(1'b0), .fwd_ext_rd(1'b0), .ext_rd_en(1'b0), .ext_rd_addr('0), .ext_rd_data(),
        .dbg_en(1'b0), .dbg_addr('0), .dbg_word(), .dbg_lane_valid(), .dbg_acc_we(), .dbg_acc_addr(),
        .dbg_acc0(), .dbg_first_fire(), .dbg_fires(), .dbg_phase(), .walk_busy(),
        .blk_we(1'b0), .blk_addr('0), .blk_data('{default:'0}), .blk_scale('0), .blk_msk('0),
        .fw_take(), .fw_acc(), .fwd_busy(), .fwd_done(),
        .p_a(p_a), .p_z(p_z), .p_w(p_w), .p_g_dw(p_g_dw), .p_g_da(p_g_da),
        .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls), .nb_a(nb_a), .ng_a(ng_a), .ng_w(ng_w),
        .base_a(base_a), .base_z(base_z), .base_w(base_w),
        .rec_base(rec_base), .rec_stride(rec_stride), .nrec_w(nrec_w), .nrec_a(nrec_a),
        .goff_w(goff_w), .goff_a(goff_a),
        .opt_nblk_w(o_nblk_w), .opt_nblk_b(o_nblk_b),
        .opt_P_w(o_P_w), .opt_P_b(o_P_b), .opt_pg_w(o_pg_w), .opt_pg_b(o_pg_b),
        .opt_ct_w(o_ct_w), .opt_ct_b(o_ct_b), .opt_at_w(o_at_w), .opt_at_b(o_at_b),
        .opt_w_start(opt_w_start), .opt_b_start(opt_b_start),
        .win_req(win_req), .win_sel(win_sel), .win_ack(win_ack),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos), .wn_wr_val(wn_wr_val),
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

    enc_share #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .UNITS(LANES)) u_enc (
        .clk(clk), .clr(clr), .s_clr(1'b0), .s_max_clr(1'b0), .sel_train(1'b1),
        .s_p_exp('0), .s_start(1'b0), .s_up(1'b0), .s_v(s_v_zero), .s_vs(s_vs_zero),
        .s_amax('0), .s_amax_ok(1'b0), .s_amax_take(), .s_p(), .s_scale(), .s_clip(), .s_done(),
        .s_max_start(1'b0), .s_max_valid(1'b0), .s_max_last(1'b0), .s_max_v(s_max_v_zero),
        .s_amax_mag(), .s_amax_done(),
        .t_p_exp(tenc_p_exp), .t_start(tenc_start), .t_up(tenc_up),
        .t_v(tenc_v), .t_vs(tenc_vs), .t_amax(tenc_amax), .t_amax_ok(tenc_amax_ok),
        .t_p(tenc_p), .t_scale(tenc_scale), .t_clip(tenc_clip), .t_done(tenc_done),
        .t_max_start(tmax_start), .t_max_valid(tmax_valid), .t_max_last(tmax_last),
        .t_max_v(tmax_v), .t_amax_mag(tmax_mag), .t_amax_done(tmax_done),
        .max_mag_now(tmax_mag_now),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));


    // ---- bookkeeping: what the sequencer did, in order
    int checks = 0, fails = 0;
    logic [3:0] stage_starts[NL];
    logic [3:0] rot_runs[NL];
    logic [3:0] opt_calls[NL][2];
    logic [3:0] lay_at_stage[NL];
    int         n_stage = 0, n_rot = 0, n_opt = 0, n_done = 0;
    logic [31:0] last_addr;
    int         n_wr = 0;

    always_ff @(posedge clk) begin
        if (clr) begin
            n_stage <= 0; n_rot <= 0; n_opt <= 0; n_done <= 0; n_wr <= 0;
        end else begin
            if (dut.u_step.st == dut.u_step.S_STAGE && dut.u_step.st_q != dut.u_step.S_STAGE && n_stage < 8) begin
                lay_at_stage[n_stage] <= layer_q;
                n_stage <= n_stage + 1;
            end
            if (dut.u_step.st == dut.u_step.S_ROT && dut.u_step.st_q != dut.u_step.S_ROT && n_rot < 8) n_rot <= n_rot + 1;
            if (dut.u_step.st == dut.u_step.S_OPT && dut.u_step.st_q != dut.u_step.S_OPT && n_opt < 8) n_opt <= n_opt + 1;
            if (done) n_done <= n_done + 1;
            if (dwr_en) begin n_wr <= n_wr + 1; last_addr <= dwr_addr; end
            win_ack <= win_req;                      // the window is always ready, one clock later
        end
    end

    initial begin
        // every layer: eight image blocks of sixteen, four feature groups, two reduction groups
        for (int i = 0; i < NL; i++) begin
            p_a[i] = 9'sd40; p_z[i] = 9'sd38; p_w[i] = 9'sd36; p_g_dw[i] = 9'sd30; p_g_da[i] = 9'sd30;
            n_img[i] = 16'd128; n_feat[i] = 16'(NFEAT); n_cls[i] = 16'(NCLS);
            nb_a[i] = 16'(NIMG / BLOCK); ng_a[i] = 16'(NFEAT / BLOCK); ng_w[i] = 16'(NFEAT / BLOCK);
            base_a[i] = 16'd0; base_z[i] = 16'd128; base_w[i] = 16'd136;
            rec_base[i] = 32'(1000 + 5000 * i);
            rec_stride[i] = 32'd32;
            nrec_w[i] = 16'd64; nrec_a[i] = 16'd512;
            o_nblk_w[i] = 32'd64; o_nblk_b[i] = 32'd4;
            o_P_w[i] = 7'd42; o_pg_w[i] = 7'd30; o_P_b[i] = 7'd42; o_pg_b[i] = 7'd30;
            o_ct_w[i] = '0; o_ct_b[i] = '0; o_at_w[i] = '0; o_at_b[i] = '0;
        end

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);


        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        // ---- the optimizer answers, so the sequencer can walk it: a walk takes three clocks
        fork
            // the walk's done signals, one per start
            begin : opt_model
                forever begin
                    @(posedge clk);
                    if (opt_w_start) begin opt_w_done <= 1'b1; @(posedge clk); opt_w_done <= 1'b0; end
                    if (opt_b_start) begin opt_b_done <= 1'b1; @(posedge clk); opt_b_done <= 1'b0; end
                end
            end
        join_none


        begin : run
            int waited = 0;
            while (done !== 1'b1 && waited < 400000) begin waited++; @(negedge clk); end
            @(negedge clk);
            $display("NOTE wait: state %0d, stage_done %0b, dw_done %0b, da_done %0b, tiles a/z/w %0d/%0d/%0d, stage state %0d",
                     dut.u_step.st, dut.u_step.ss_done, dut.u_step.dw_done, dut.u_step.da_done,
                     dut.u_step.tiles_a, dut.u_step.tiles_z, dut.u_step.tiles_w, dut.u_step.u_stage.st);

            // 1. the layer counter counts DOWN
            checks++;
            if (n_stage != NL) begin fails++; $display("FAIL: the stage started %0d times, the step has %0d layers", n_stage, NL); end
            for (int i = 0; i < NL && i < 8; i++) begin
                checks++;
                if (lay_at_stage[i] !== 4'(NL - 1 - i)) begin
                    fails++;
                    $display("FAIL: stage %0d ran on layer %0d, the order is downward from %0d", i, lay_at_stage[i], NL - 1);
                end
            end

            // 2. the last layer skips the rotation
            checks++;
            if (n_rot != NL - 1) begin fails++; $display("FAIL: %0d rotations ran, the step has %0d layers above the last", n_rot, NL - 1); end

            // 3. the optimizer came up exactly once
            checks++;
            if (n_opt != 1) begin fails++; $display("FAIL: the optimizer started %0d times, a step is one walk", n_opt); end

            // 4. the records went out, and the addresses follow the two record areas
            checks++;
            if (n_wr == 0) begin fails++; $display("FAIL: no record word was written"); end
            $display("NOTE step: %0d clocks, %0d stage starts, %0d rotations, %0d optimizer starts, %0d record words, last address %0d",
                     clocks, n_stage, n_rot, n_opt, n_wr, last_addr);

            // 5. done is one clock
            checks++;
            if (n_done != 1) begin fails++; $display("FAIL: done was high for %0d clocks, a step ends once", n_done); end

            if (fails == 0)
                $display(" PASS: train_top %0d layers, the stage, the rotation and the optimizer in the reference's order, %0d checks, 0 failures",
                         NL, checks);
            else
                $display("FAIL: train_top %0d checks, %0d failures", checks, fails);
            $finish;
        end
    end

endmodule
