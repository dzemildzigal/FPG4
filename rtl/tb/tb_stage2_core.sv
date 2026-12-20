`timescale 1ns/1ps
module tb_stage2_core;
    import fpg4_pkg::*;
    localparam int NL = 2;
    localparam int LANES = 64;
    localparam int N = 16;
    localparam int NLW = 2;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // forward side idle
    logic fwd_start = 0;
    logic [7:0] fwd_kb = 0, fwd_n = 0, fwd_m = 0;
    logic [11:0] fwd_ac_base = 0, fwd_wc_base = 0;
    logic signed [8:0] fwd_p = 0;
    logic fwd_wstream = 0;
    logic [14:0] fwd_acc_base = 0;
    logic fwd_ext_rd = 0;
    logic ext_rd_en = 0;
    logic [14:0] ext_rd_addr = 0;
    logic signed [47:0] ext_rd_data[LANES];
    logic blk_we = 0;
    logic [11:0] blk_addr = 0;
    payload_t blk_data[BLOCK];
    scale_t blk_scale = '0;
    logic [BLOCK-1:0] blk_msk = '0;
    logic wl_start = 0;
    logic [31:0] wl_tiles = 0;
    logic [7:0] wl_kb = 0;
    logic wl3_beat_valid = 0;
    logic [63:0] wl3_beat_data[3];
    logic wl3_beat_ready;
    logic [31:0] wl_super_loaded;
    logic fwd_busy, fwd_done;
    logic dbg_lane_valid, dbg_acc_we;
    logic [14:0] dbg_acc_addr;
    logic signed [47:0] dbg_acc0;
    logic [31:0] dbg_first_fire;
    logic [7:0] dbg_fires;
    logic [2:0] dbg_phase;
    logic [71:0] dbg_word;
    logic dbg_en = 0;
    logic [14:0] dbg_addr = 0;

    // training side
    logic tr_start = 0;
    logic [NL-1:0] tr_rot = '0;
    logic [NLW:0] tr_nlayer = 2'd2;
    logic signed [8:0] p_z[NL], p_w[NL];
    logic [15:0] n_img[NL], n_feat[NL], n_cls[NL], ng_a[NL];
    logic [15:0] base_a[NL], base_z[NL], base_w[NL];
    logic [15:0] nrec_w[NL];
    logic [15:0] wv_tiles[NL];
    logic [31:0] rec_stride[NL];
    logic [31:0] rec_base[NL];
    logic wn_wr_en = 0;
    logic [2:0] wn_wr_blk = 0;
    logic [3:0] wn_wr_img = 0;
    logic [5:0] wn_wr_pos = 0;
    logic signed [39:0] wn_wr_val = 0;
    logic tr_wload_start;
    logic [31:0] tr_wload_tiles;
    logic [7:0] tr_wload_kb;
    logic [31:0] tr_wload_base, tr_wload_beats, tr_wload_pbeats, tr_wload_poff;
    logic tr_wbeat_valid = 0;
    logic [63:0] tr_wbeat_data[3];
    logic tr_wbeat_ready;
    logic dwr_en;
    logic [31:0] dwr_addr;
    logic [63:0] dwr_data;
    logic rec_stall = 0;
    logic tr_busy, tr_done;
    logic [3:0] tr_layer;

    logic tenc_start, tenc_up, tenc_amax_ok, tenc_clip, tenc_done;
    logic signed [8:0] tenc_p_exp;
    logic signed [ACC_W-1:0] tenc_v[BLOCK], tenc_amax;
    logic tenc_vs[BLOCK];
    payload_t tenc_p[BLOCK];
    scale_t tenc_scale;
    logic tmax_start, tmax_valid, tmax_last, tmax_done;
    logic signed [ACC_W-1:0] tmax_v[4], tmax_mag;

    stage2_core #(.BLOCK(16), .LANES(64), .AW(15), .ACC_DEPTH(2048), .NLAYER(2), .NLW(2), .PW(7), .RAW(32), .GW(48)) dut (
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
        .dbg_lane_valid(dbg_lane_valid), .dbg_acc_we(dbg_acc_we), .dbg_acc_addr(dbg_acc_addr), .dbg_acc0(dbg_acc0),
        .dbg_first_fire(dbg_first_fire), .dbg_fires(dbg_fires), .dbg_phase(dbg_phase), .dbg_word(dbg_word),
        .dbg_en(dbg_en), .dbg_addr(dbg_addr),
        .tr_start(tr_start), .tr_rot(tr_rot), .tr_nlayer(tr_nlayer),
        .p_z(p_z), .p_w(p_w), .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls), .ng_a(ng_a),
        .base_a(base_a), .base_z(base_z), .base_w(base_w), .nrec_w(nrec_w), .wv_tiles(wv_tiles), .rec_base(rec_base), .rec_stride(rec_stride),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos), .wn_wr_val(wn_wr_val),
        .tr_wload_start(tr_wload_start), .tr_wload_tiles(tr_wload_tiles), .tr_wload_kb(tr_wload_kb),
        .tr_wload_base(tr_wload_base), .tr_wload_beats(tr_wload_beats), .tr_wload_pbeats(tr_wload_pbeats),
        .tr_wload_poff(tr_wload_poff),
        .tr_wbeat_valid(tr_wbeat_valid), .tr_wbeat_data(tr_wbeat_data), .tr_wbeat_ready(tr_wbeat_ready),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data), .rec_stall(rec_stall),
        .tr_busy(tr_busy), .tr_done(tr_done), .tr_layer(tr_layer),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up), .tenc_v(tenc_v), .tenc_vs(tenc_vs),
        .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_done(tmax_done));

    logic signed [ACC_W-1:0] s_v[BLOCK], s_max_v[4];
    logic s_vs[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin s_v[i] = '0; s_vs[i] = 1'b0; end
        for (int i = 0; i < 4; i++) s_max_v[i] = '0;
    end
    enc_share #(.FMT(SCALE_UE6M2), .LANES(16), .QUNITS(1), .UNITS(4)) u_enc (
        .clk(clk), .clr(clr), .s_clr(1'b0), .s_max_clr(1'b0), .sel_train(1'b1),
        .s_p_exp('0), .s_start(1'b0), .s_up(1'b0), .s_v(s_v), .s_vs(s_vs),
        .s_amax('0), .s_amax_ok(1'b0), .s_amax_take(), .s_p(), .s_scale(), .s_clip(), .s_done(),
        .s_max_start(1'b0), .s_max_valid(1'b0), .s_max_last(1'b0), .s_max_v(s_max_v),
        .s_amax_mag(), .s_amax_done(),
        .t_p_exp(tenc_p_exp), .t_start(tenc_start), .t_up(tenc_up),
        .t_v(tenc_v), .t_vs(tenc_vs), .t_amax(tenc_amax), .t_amax_ok(tenc_amax_ok),
        .t_p(tenc_p), .t_scale(tenc_scale), .t_clip(tenc_clip), .t_done(tenc_done),
        .t_max_start(tmax_start), .t_max_valid(tmax_valid), .t_max_last(tmax_last),
        .t_max_v(tmax_v), .t_amax_mag(tmax_mag), .t_amax_done(tmax_done), .max_mag_now(),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

    // records captured from dwr
    logic [63:0] recmem [0:2047];
    integer dwr_cnt = 0;
    always_ff @(posedge clk) begin
        if (dwr_en) begin
            recmem[dwr_addr] <= dwr_data;
            dwr_cnt <= dwr_cnt + 1;
        end
    end

    // fixture storage
    integer ac0[16][16], asc0[16], ac1[16][16], asc1[16], msk1[16][16];
    logic [63:0] tuples[0:5][0:2];
    integer dzv[16][16], exp_dw1[16][16], exp_dw0[16][16], exp_gb1[16], exp_gb0[16];
    integer ntuples, p_w_fix, p_dz_fix;
    integer exp_z0[16][16], exp_z0_sc[16];
    integer checks = 0, fails = 0;
    integer tuple_i = 0;

    task automatic chk(input bit c, input string m);
        checks++;
        if (!c) begin fails++; if (fails < 30) $display("FAIL: %s", m); end
    endtask

    // tuple replay
    always_ff @(posedge clk) begin
        if (clr) begin
            tr_wbeat_valid <= 1'b0;
            tuple_i <= 0;
        end else begin
            if (!tr_wbeat_valid) begin
                if (tuple_i < ntuples) begin
                    tr_wbeat_valid <= 1'b1;
                    tr_wbeat_data[0] <= tuples[tuple_i][0];
                    tr_wbeat_data[1] <= tuples[tuple_i][1];
                    tr_wbeat_data[2] <= tuples[tuple_i][2];
                end else begin
                    tr_wbeat_valid <= 1'b0;
                end
            end else if (tr_wbeat_ready) begin
                if (tuple_i + 1 < ntuples) begin
                    tuple_i <= tuple_i + 1;
                    tr_wbeat_data[0] <= tuples[tuple_i + 1][0];
                    tr_wbeat_data[1] <= tuples[tuple_i + 1][1];
                    tr_wbeat_data[2] <= tuples[tuple_i + 1][2];
                end else begin
                    tuple_i <= tuple_i + 1;
                    tr_wbeat_valid <= 1'b0;
                end
            end
        end
    end

    initial begin
        int fd, fv, k;
        logic [63:0] h0, h1, h2;
        for (int i = 0; i < 2048; i++) recmem[i] = 64'd0;

        fd = $fopen("tb/vec_stage2.txt", "r");
        if (fd == 0) $fatal(1, "no vec_stage2.txt");
        k = $fscanf(fd, "%d %d %d %d %d %d\n", fv, ntuples, p_w_fix, p_dz_fix, fv, fv);
        for (int im = 0; im < 16; im++) begin
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", ac0[im][j]);
            k = $fscanf(fd, "%d", asc0[im]);
        end
        for (int im = 0; im < 16; im++) begin
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", ac1[im][j]);
            k = $fscanf(fd, "%d", asc1[im]);
        end
        for (int im = 0; im < 16; im++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", msk1[im][j]);
        for (int t = 0; t < 6; t++) begin
            k = $fscanf(fd, "%h %h %h", h0, h1, h2);
            tuples[t][0] = h0; tuples[t][1] = h1; tuples[t][2] = h2;
        end
        for (int im = 0; im < 16; im++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", dzv[im][j]);
        for (int c = 0; c < 16; c++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_dw1[c][j]);
        for (int c = 0; c < 16; c++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_dw0[c][j]);
        for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_gb1[j]);
        for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_gb0[j]);
        for (int im = 0; im < 16; im++) begin
            k = $fscanf(fd, "%d", exp_z0_sc[im]);
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_z0[im][j]);
        end
        $fclose(fd);

        // descriptors
        for (int l = 0; l < 2; l++) begin
            p_z[l] = 9'sd0; p_w[l] = 9'sd0;
            n_img[l] = 16'd16; n_feat[l] = 16'd16; n_cls[l] = 16'd16; ng_a[l] = 16'd1;
            base_a[l] = (l == 0) ? 16'd0 : 16'd1024;
            base_z[l] = 16'd0; base_w[l] = 16'd0;
            nrec_w[l] = 16'd16;
            rec_base[l] = (l == 0) ? 32'd1024 : 32'd0;
            rec_stride[l] = (l == 0) ? 32'd1536 : 32'd512;
        end
        wv_tiles[0]=16'd1; wv_tiles[1]=16'd1;
        p_z[1] = 9'(p_dz_fix);
        p_w[1] = 9'(p_w_fix);
        // w_base for layer 1: low 16 in base_z, high 16 in base_w (unused in bench stream)
        base_z[1] = 16'h0000; base_w[1] = 16'h0000;

        repeat (4) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);

        // preload A0 at 0..15 and A1 at 1024..1039 (codes + masks)
        for (int im = 0; im < 16; im++) begin
            int mb;
            mb = 0;
            for (int j = 0; j < 16; j++) if (msk1[im][j] != 0) mb |= (1 << j);
            // A0
            @(negedge clk);
            blk_we = 1'b1; blk_addr = 12'(im); blk_scale = scale_t'(asc0[im] & 8'hFF); blk_msk = 16'd0;
            for (int j = 0; j < 16; j++) blk_data[j] = payload_t'(ac0[im][j] & 4'hF);
            @(posedge clk); @(negedge clk); blk_we = 1'b0;
            // A1
            @(negedge clk);
            blk_we = 1'b1; blk_addr = 12'(1024 + im); blk_scale = scale_t'(asc1[im] & 8'hFF); blk_msk = 16'(mb);
            for (int j = 0; j < 16; j++) blk_data[j] = payload_t'(ac1[im][j] & 4'hF);
            @(posedge clk); @(negedge clk); blk_we = 1'b0;
        end

        // fill host dZ buffer (16 images x 16 classes)
        for (int im = 0; im < 16; im++) begin
            for (int j = 0; j < 16; j++) begin
                @(negedge clk);
                wn_wr_en = 1'b1;
                wn_wr_blk = 3'd0;
                wn_wr_img = 4'(im);
                wn_wr_pos = 6'(j);
                wn_wr_val = 40'(dzv[im][j]);
                @(posedge clk);
            end
        end
        @(negedge clk); wn_wr_en = 1'b0;
        repeat (2) @(posedge clk);

        // start training
        @(negedge clk); tr_start = 1'b1;
        begin : wait_done
            int polls = 0;
            while (!tr_done && polls < 50000) begin
                @(posedge clk);
                polls++;
            end
            if (!tr_done) begin
                $display("FAIL: training hang, state %0d layer %0d polls %0d", dut.st, tr_layer, polls);
                $display("DBG wf_cnt %0d tc_in_ready %b tc_busy %b pu_busy %b w_rec_cnt %0d w_tile %0d nrec %0d tuple_i %0d", dut.wf_cnt, dut.tc_in_ready, dut.tc_busy, dut.pu_busy, dut.w_rec_cnt_q, dut.w_tile_q, dut.tr_nrec_w_q, tuple_i);
                fails++;
            end
        end
        @(negedge clk); tr_start = 1'b0;
        repeat (5) @(posedge clk);

        // compare records
        for (int c = 0; c < 16; c++) begin
            logic [63:0] w[12];
            logic [767:0] rv;
            for (int j = 0; j < 12; j++) w[j] = recmem[c * 32 + 20 + j];
            for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
            for (int k = 0; k < 16; k++) begin
                logic signed [47:0] got;
                got = $signed(rv[k*48 +: 48]);
                chk(got == 48'(exp_dw1[c][k]), $sformatf("layer1 dW rec %0d elem %0d got %0d want %0d", c, k, got, exp_dw1[c][k]));
            end
        end
        begin : bias_checks
            logic [63:0] w[12];
            logic [767:0] rv;
            for (int j = 0; j < 12; j++) w[j] = recmem[512 + 26 + j];
            for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
            for (int k = 0; k < 16; k++) begin
                logic signed [47:0] got;
                got = $signed(rv[k*48 +: 48]);
                chk(got == 48'(exp_gb1[k]), $sformatf("layer1 bias elem %0d got %0d want %0d", k, got, exp_gb1[k]));
            end
            for (int j = 0; j < 12; j++) w[j] = recmem[1024 + 0 * 32 + 20 + j];
            for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
            for (int k = 0; k < 16; k++) begin
                logic signed [47:0] got;
                got = $signed(rv[k*48 +: 48]);
                chk(got == 48'(exp_dw0[0][k]), $sformatf("layer0 dW rec 0 elem %0d got %0d want %0d", k, got, exp_dw0[0][k]));
            end
            for (int j = 0; j < 12; j++) w[j] = recmem[1536 + 26 + j];
            for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
            for (int k = 0; k < 16; k++) begin
                logic signed [47:0] got;
                got = $signed(rv[k*48 +: 48]);
                chk(got == 48'(exp_gb0[k]), $sformatf("layer0 bias elem %0d got %0d want %0d", k, got, exp_gb0[k]));
            end
        end
        for (int c = 1; c < 16; c++) begin
            logic [63:0] w[12];
            logic [767:0] rv;
            for (int j = 0; j < 12; j++) w[j] = recmem[1024 + c * 32 + 20 + j];
            for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
            for (int k = 0; k < 16; k++) begin
                logic signed [47:0] got;
                got = $signed(rv[k*48 +: 48]);
                chk(got == 48'(exp_dw0[c][k]), $sformatf("layer0 dW rec %0d elem %0d got %0d want %0d", c, k, got, exp_dw0[c][k]));
            end
        end
        chk(dwr_cnt == 408, $sformatf("dwr count %0d want 408", dwr_cnt));
        for (int im = 0; im < 16; im++) begin
            logic [71:0] got;
            got = dut.u_act.mem[1600 + im];
            chk(got[71:64] == 8'(exp_z0_sc[im]), $sformatf("z0 row %0d scale got %0d want %0d", im, got[71:64], exp_z0_sc[im]));
            for (int j = 0; j < 16; j++) begin
                chk(got[j*4 +: 4] == 4'(exp_z0[im][j]), $sformatf("z0 row %0d col %0d got %0d want %0d", im, j, got[j*4 +: 4], exp_z0[im][j]));
            end
        end

        if (fails == 0) $display(" PASS: stage2_core %0d checks, dwr %0d", checks, dwr_cnt);
        else $display("FAIL: stage2_core %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
