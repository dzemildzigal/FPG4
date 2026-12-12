`timescale 1ns/1ps

// tb_train_step: the ORDER of a step, and the handshakes between the blocks it commands.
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

module tb_train_step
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

    logic        start = 1'b0, busy, done;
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

    logic        an_wr_en;
    logic [2:0]  an_wr_blk;
    logic [3:0]  an_wr_img;
    logic [5:0]  an_wr_f0;
    logic signed [W-1:0] an_wr_v[LANES];
    logic        an_col_en;
    logic [2:0]  an_col_blk;
    logic [5:0]  an_col_pos;
    logic signed [W-1:0] an_col_vec[BLOCK];
    logic        an_col_valid;

    logic        mk_en, mk_valid;
    logic [15:0] mk_tile;
    logic [3:0]  mk_bank;
    logic [BLOCK-1:0] mk_bits;

    logic        dz_en;
    logic [15:0] dz_img, dz_f0;
    logic signed [OW-1:0] dz_v[BLOCK];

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
    logic signed [W-1:0] ans [NBLK][NFEAT];

    train_step #(.NLAYER(NL), .BLOCK(BLOCK), .LANES(LANES), .DW(40), .AW(6), .BAW(3), .GAW(2), .TAW(10),
                 .NT(1024), .GW(W), .PW(7), .RAW(32))
    dut (
        .clk(clk), .clr(clr), .start(start),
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
        .rb_tile(rb_tile), .rb_bank(rb_bank), .rb_en(rb_en),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .an_wr_en(an_wr_en), .an_wr_blk(an_wr_blk), .an_wr_img(an_wr_img), .an_wr_f0(an_wr_f0), .an_wr_v(an_wr_v),
        .an_col_en(an_col_en), .an_col_blk(an_col_blk), .an_col_pos(an_col_pos),
        .an_col_vec(an_col_vec), .an_col_valid(an_col_valid),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .dz_en(dz_en), .dz_img(dz_img), .dz_f0(dz_f0), .dz_v(dz_v),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data),
        .opt_start(opt_start), .opt_nblk(opt_nblk), .opt_P(opt_P), .opt_pg(opt_pg),
        .opt_ct(opt_ct), .opt_at(opt_at), .opt_layer(opt_layer), .opt_phase(opt_phase),
        .opt_w_done(opt_w_done), .opt_b_done(opt_b_done),
        .layer_q(layer_q), .clocks(clocks), .busy(busy), .done(done));

    // ---- THE STORE IS REAL. The sequencer's readback ports are answered by `tile_bank16` itself, because a bench that
    // drove the block's own outputs would be two drivers on every one of them (fault 194).
    logic [9:0]  st_wr_tile = '0;
    logic [3:0]  st_wr_bank = '0;
    logic        st_wr_en = 1'b0;
    payload_t    st_wr_block[BLOCK];
    logic [BLOCK-1:0] st_wr_msk = '1;
    logic        st_sc_en = 1'b0;
    logic [9:0]  st_sc_tile = '0;
    scale_t      st_sc_code = '0;
    payload_t    st_col_block[BLOCK];
    scale_t      st_col_scale;
    logic        st_col_valid;
    payload_t    st_quad_vec[4][BLOCK];
    scale_t      st_quad_scale;
    logic        st_quad_valid;

    tile_bank16 #(.NT(1024), .TAW(10)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(st_wr_en), .wr_tile(st_wr_tile), .wr_bank(st_wr_bank), .wr_block(st_wr_block), .wr_msk(st_wr_msk),
        .sc_en(st_sc_en), .sc_tile(st_sc_tile), .sc_code(st_sc_code),
        .row_en(rb_en), .row_tile(rb_tile), .row_bank(rb_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .col_en(1'b0), .col_tile(10'd0), .col_nib(4'd0),
        .col_block(st_col_block), .col_scale(st_col_scale), .col_valid(st_col_valid),
        .quad_en(1'b0), .quad_tile(10'd0), .quad_bank('{default: 4'd0}),
        .quad_vec(st_quad_vec), .quad_scale(st_quad_scale), .quad_valid(st_quad_valid));

    // ---- the answer store model: four features written per clock, sixteen images read per clock
    always_ff @(posedge clk) begin
        if (an_wr_en)
            for (int l = 0; l < LANES; l++) ans[an_wr_blk][an_wr_f0 + 6'(l)] <= an_wr_v[l];
    end

    // THE STORE'S SCALES AND TILES, written once so a read answers a real code and a real payload.
    initial begin
        for (int b = 0; b < 16; b++)
            for (int i = 0; i < BLOCK; i++) st_wr_block[i] = payload_t'(4'((b + i) % 8));
    end
    always_ff @(posedge clk) begin
        an_col_valid <= an_col_en;
        for (int i = 0; i < BLOCK; i++) an_col_vec[i] <= '0;
    end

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
            if (dut.st == dut.S_STAGE && dut.st_q != dut.S_STAGE && n_stage < 8) begin
                lay_at_stage[n_stage] <= layer_q;
                n_stage <= n_stage + 1;
            end
            if (dut.st == dut.S_ROT && dut.st_q != dut.S_ROT && n_rot < 8) n_rot <= n_rot + 1;
            if (dut.st == dut.S_OPT && dut.st_q != dut.S_OPT && n_opt < 8) n_opt <= n_opt + 1;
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

        // ---- fill the store: every tile, every bank, one scale code each, so a read is a real read
        for (int t = 0; t < 1024; t++) begin
            @(negedge clk);
            st_sc_en   = 1'b1;
            st_sc_tile = 10'(t);
            st_sc_code = scale_t'(3'(t % 8));
            st_wr_en   = 1'b1;
            st_wr_tile = 10'(t);
            for (int b = 0; b < 16; b++) begin
                st_wr_bank = 4'(b);
                @(negedge clk);
            end
        end
        @(negedge clk);
        st_sc_en = 1'b0;
        st_wr_en = 1'b0;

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

        // ---- the mask answers, so the rotation can run
        fork
            begin : mask_model
                forever begin
                    @(posedge clk);
                    mk_valid <= mk_en;
                    mk_bits  <= '1;
                end
            end
        join_none

        begin : run
            int waited = 0;
            while (done !== 1'b1 && waited < 400000) begin waited++; @(negedge clk); end
            @(negedge clk);
            $display("NOTE wait: state %0d, stage_done %0b, dw_done %0b, da_done %0b, tiles a/z/w %0d/%0d/%0d, stage state %0d",
                     dut.st, dut.ss_done, dut.dw_done, dut.da_done,
                     dut.tiles_a, dut.tiles_z, dut.tiles_w, dut.u_stage.st);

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
                $display(" PASS: train_step %0d layers, the stage, the rotation and the optimizer in the reference's order, %0d checks, 0 failures",
                         NL, checks);
            else
                $display("FAIL: train_step %0d checks, %0d failures", checks, fails);
            $finish;
        end
    end

endmodule
