`timescale 1ns/1ps
module tb_stage2_l3_rot;
    import fpg4_pkg::*;
    localparam int NL = 3;
    localparam int NLW = 2;
    localparam int LANES = 64;
    localparam int N = 16;
    localparam int RECW = 131072;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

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

    logic tr_start = 0;
    logic [NL-1:0] tr_rot = 3'b110;
    logic [NLW:0] tr_nlayer = 3'd3;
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

    stage2_core #(.BLOCK(16), .LANES(64), .AW(15), .ACC_DEPTH(2048), .NLAYER(3), .NLW(2), .PW(7), .RAW(32), .GW(48)) dut (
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

    logic [63:0] recmem [0:RECW-1];
    integer dwr_cnt = 0;
    always_ff @(posedge clk) begin
        if (dwr_en) begin
            recmem[dwr_addr] <= dwr_data;
            dwr_cnt <= dwr_cnt + 1;
        end
    end

    integer ac_s[0:911], ac_c[0:911][0:15];
    integer masks[0:127][0:15]; // A1 64 then A2 64
    logic [63:0] tuples[0:199][0:2];
    integer dzv[16][16];
    integer exp_dw[0:3455][0:15];
    integer exp_gb[0:8][0:15];
    integer ntuples, pz_top, pw1_fix, pw2_fix, loss_fix;
    integer checks = 0, fails = 0;
    integer tuple_i = 0;

    task automatic chk(input bit c, input string m);
        checks++;
        if (!c) begin fails++; if (fails < 20) $display("FAIL: %s", m); end
    endtask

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
                end else tr_wbeat_valid <= 1'b0;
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

    bit dbg_printed = 0;
    always @(posedge clk) begin
        if (!clr && dut.st == 24'd24)
            $display("DBG ADW_INIT lay %0d a %0d..%0d any %b z %0d..%0d any %b pt %0d", dut.cur_lay,
                dut.a_min_q, dut.a_max_q, dut.a_any_q, dut.z_min_q, dut.z_max_q, dut.z_any_q, dut.pt_dw_c);
        if (!clr && dut.st == 24'd39)
            $display("DBG WLOAD_DONE lay %0d z %0d..%0d any %b w %0d..%0d any %b pt %0d", dut.cur_lay,
                dut.z_min_q, dut.z_max_q, dut.z_any_q, dut.w_min_q, dut.w_max_q, dut.w_any_q, dut.pt_da_c);
        if (!clr && dut.st == 24'd46 && dut.cur_lay == 2 && dut.rot_g_q == 0 && dut.rot_img_q == 0)
            $display("DBG ROT_READ addr %0d acc? st %0d", dut.rot_mask_base_q, dut.st);
        if (!clr && dut.st == 24'd47 && dut.cur_lay == 2 && dut.rot_g_q == 3 && dut.rot_img_q == 0)
            $display("DBG G3CAP mask %h as %0d %0d %0d %0d masked %0d %0d %0d %0d scr3 %h scr0 %h ww0 %h ww1 %h",
                dut.act_rd_msk, dut.as_rd_data[0], dut.as_rd_data[1], dut.as_rd_data[2], dut.as_rd_data[3],
                (dut.act_rd_msk[0] ? dut.as_rd_data[0] : 48'd0), (dut.act_rd_msk[1] ? dut.as_rd_data[1] : 48'd0), (dut.act_rd_msk[2] ? dut.as_rd_data[2] : 48'd0), (dut.act_rd_msk[3] ? dut.as_rd_data[3] : 48'd0),
                dut.u_act.mem[1392], dut.u_act.mem[1344],
                dut.u_wwin.g_lane[0].mem[0], dut.u_wwin.g_lane[1].mem[0]);
        if (!clr && dut.st == 24'd47 && dut.cur_lay == 2 && dut.rot_g_q == 0 && dut.rot_img_q == 0)
            $display("DBG ROT_CAP mask %h as %0d %0d %0d %0d masked %0d %0d %0d %0d zrow0 %h zcol0 %h wscr0 %h wscr64 %h",
                dut.act_rd_msk, dut.as_rd_data[0], dut.as_rd_data[1], dut.as_rd_data[2], dut.as_rd_data[3],
                (dut.act_rd_msk[0] ? dut.as_rd_data[0] : 48'd0), (dut.act_rd_msk[1] ? dut.as_rd_data[1] : 48'd0), (dut.act_rd_msk[2] ? dut.as_rd_data[2] : 48'd0), (dut.act_rd_msk[3] ? dut.as_rd_data[3] : 48'd0),
                dut.u_act.mem[1216], dut.u_act.mem[1280], dut.u_act.mem[1344], dut.u_act.mem[1344+64]);
        if (!clr && dut.st == 24'd45 && dut.cur_lay == 2)
            $display("DBG ROT_INIT lay2 g %0d pdz_next %0d", dut.rot_g_q, dut.pdz_next_q);
        if (!clr && dut.tc_out_valid && dut.tc_out_idx == 0 && !dut.scale_cap_q && dut.st == 24'd49 && dut.cur_lay == 2)
            $display("DBG ROT_OUT lay2 g %0d mode %0d scale %0d", dut.rot_g_q, dut.tc_mode_q, dut.tc_out_rec[71:64]);
        if (!clr && dut.st == 24'd54 && dut.cur_lay == 2 && !dbg_printed) begin
            $display("DBG Z1SCALES g0 %0d g1 %0d g2 %0d g3 %0d", dut.u_act.mem[1216][71:64], dut.u_act.mem[1232][71:64], dut.u_act.mem[1248][71:64], dut.u_act.mem[1264][71:64]);
            $display("DBG Z1ROW0 g0 %h g3 %h", dut.u_act.mem[1216], dut.u_act.mem[1264]);
            dbg_printed <= 1'b1;
        end
        if (!clr && dut.st == 24'd54)
            $display("DBG ROT_FIN lay %0d nz %0d..%0d any %b pdz_next %0d", dut.cur_lay,
                dut.nz_min_q, dut.nz_max_q, dut.nz_any_q, dut.pdz_next_q);
    end

    initial begin
        int fd, fv, k;
        logic [63:0] h0, h1, h2;
        for (int i = 0; i < RECW; i++) recmem[i] = 64'd0;
        fd = $fopen("tb/vec_stage2_3l_rot.txt", "r");
        if (fd == 0) $fatal(1, "no vec_stage2_3l.txt");
        k = $fscanf(fd, "%d %d %d %d %d\n", ntuples, pz_top, pw1_fix, pw2_fix, loss_fix);
        for (int r = 0; r < 912; r++) begin
            k = $fscanf(fd, "%d", ac_s[r]);
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", ac_c[r][j]);
        end
        for (int r = 0; r < 128; r++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", masks[r][j]);
        for (int t = 0; t < ntuples; t++) begin
            k = $fscanf(fd, "%h %h %h", h0, h1, h2);
            tuples[t][0] = h0; tuples[t][1] = h1; tuples[t][2] = h2;
        end
        for (int im = 0; im < 16; im++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", dzv[im][j]);
        for (int r = 0; r < 3456; r++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_dw[r][j]);
        for (int r = 0; r < 9; r++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_gb[r][j]);
        $fclose(fd);

        // descriptors: 0:784->64, 1:64->64, 2:64->16
        n_img[0]=16; n_img[1]=16; n_img[2]=16;
        n_feat[0]=784; n_feat[1]=64; n_feat[2]=64;
        n_cls[0]=64; n_cls[1]=64; n_cls[2]=16;
        ng_a[0]=49; ng_a[1]=4; ng_a[2]=4;
        base_a[0]=0; base_a[1]=1024; base_a[2]=1152;
        nrec_w[0]=3136; nrec_w[1]=256; nrec_w[2]=64;
        wv_tiles[0]=16'd0; wv_tiles[1]=16'd16; wv_tiles[2]=16'd16;
        rec_base[0]=16384; rec_base[1]=4096; rec_base[2]=0;
        rec_stride[0]=116736; rec_stride[1]=12288; rec_stride[2]=2048;
        p_z[0]=0; p_z[1]=0; p_z[2]=9'(pz_top);
        p_w[0]=0; p_w[1]=9'(pw1_fix); p_w[2]=9'(pw2_fix);
        for (int l = 0; l < 3; l++) begin base_z[l]=0; base_w[l]=0; end

        repeat (4) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);

        // preload records at their act_store addresses: A0 0..783, A1 1024..1087, A2 1152..1215
        for (int r = 0; r < 912; r++) begin
            int a, mb;
            if (r < 784) begin a = r; mb = 0; end
            else if (r < 848) begin a = 1024 + (r - 784); mb = 0; end
            else begin a = 1152 + (r - 848); mb = 0; end
            @(negedge clk);
            blk_we = 1'b1; blk_addr = 12'(a); blk_scale = scale_t'(ac_s[r] & 8'hFF); blk_msk = 16'd0;
            for (int j = 0; j < 16; j++) begin
                blk_data[j] = payload_t'(ac_c[r][j] & 4'hF);
                if (r >= 784 && r < 848) mb |= (masks[(r - 784)][j] != 0) ? (1 << j) : 0;
                if (r >= 848) mb |= (masks[64 + (r - 848)][j] != 0) ? (1 << j) : 0;
            end
            blk_msk = 16'(mb);
            @(posedge clk); @(negedge clk); blk_we = 1'b0;
        end

        for (int im = 0; im < 16; im++) begin
            for (int j = 0; j < 16; j++) begin
                @(negedge clk);
                wn_wr_en = 1'b1; wn_wr_blk = 0; wn_wr_img = 4'(im); wn_wr_pos = 6'(j); wn_wr_val = 40'(dzv[im][j]);
                @(posedge clk);
            end
        end
        @(negedge clk); wn_wr_en = 1'b0;
        repeat (2) @(posedge clk);

        @(negedge clk); tr_start = 1'b1;
        begin : wait_done
            int polls = 0;
            while (!tr_done && polls < 2000000) begin
                @(posedge clk);
                polls++;
            end
            if (!tr_done) begin
                $display("FAIL: training hang state %0d layer %0d polls %0d", dut.st, tr_layer, polls);
                fails++;
            end else begin
                $display("DONE polls %0d", polls);
            end
        end
        @(negedge clk); tr_start = 1'b0;
        repeat (5) @(posedge clk);

        // compare weight records and bias records
        begin : cmp_w
            int r;
            r = 0;
            for (int l = 2; l >= 0; l--) begin
                int nrec;
                logic [31:0] base;
                nrec = (l == 2) ? 64 : (l == 1) ? 256 : 3136;
                base = (l == 2) ? 0 : (l == 1) ? 4096 : 16384;
                for (int n = 0; n < nrec; n++) begin
                    logic [63:0] w[12];
                    logic [767:0] rv;
                    for (int j = 0; j < 12; j++) w[j] = recmem[base + n * 32 + 20 + j];
                    for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
                    for (int k2 = 0; k2 < 16; k2++) begin
                        logic signed [47:0] got;
                        got = $signed(rv[k2*48 +: 48]);
                        chk(got == 48'(exp_dw[r][k2]), $sformatf("dW layer %0d rec %0d elem %0d got %0d want %0d", l, n, k2, got, exp_dw[r][k2]));
                    end
                    r++;
                end
            end
        end
        begin : cmp_b
            int r;
            r = 0;
            for (int l = 2; l >= 0; l--) begin
                int nrec;
                logic [31:0] base;
                nrec = (l == 2) ? 1 : 4;
                base = (l == 2) ? 2048 : (l == 1) ? 12288 : 116736;
                for (int n = 0; n < nrec; n++) begin
                    logic [63:0] w[12];
                    logic [767:0] rv;
                    for (int j = 0; j < 12; j++) w[j] = recmem[base + n * 32 + 26 + j];
                    for (int j = 0; j < 12; j++) rv[j*64 +: 64] = w[j];
                    for (int k2 = 0; k2 < 16; k2++) begin
                        logic signed [47:0] got;
                        got = $signed(rv[k2*48 +: 48]);
                        chk(got == 48'(exp_gb[r][k2]), $sformatf("bias layer %0d rec %0d elem %0d got %0d want %0d", l, n, k2, got, exp_gb[r][k2]));
                    end
                    r++;
                end
            end
        end
        chk(dwr_cnt == 41580, $sformatf("dwr count %0d want 41580", dwr_cnt));
        if (fails == 0) $display(" PASS: stage2_l3 %0d checks, dwr %0d", checks, dwr_cnt);
        else $display("FAIL: stage2_l3 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
