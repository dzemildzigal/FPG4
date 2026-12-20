`timescale 1ns/1ps

// tb_da_stream: ONE dA GEMM from streamed, fabric-re-encoded weights.
// 16 images x 64 features x 16 classes, LANES=64.
//  * the 4 forward weight tiles run through weight_reencode_loader -> weight_window lanes 0..63 at address 0
//  * the 16 dZ row records sit in a flat activation memory model
//  * engine_core runs the 2-D dA walk with w_stream=1; the 16 accumulator words hold dA[image][0..63]
module tb_da_stream;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int NI = 16, NC = 16, NF = 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // loader + shared encoder
    logic start_ld = 1'b0, ld_done, ld_busy;
    logic signed [8:0] p_w = 9'sd32;
    logic ld_in_valid = 1'b0, ld_in_ready;
    logic [71:0] ld_in_rec = 72'd0;
    logic wr_en[LANES];
    logic [8:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic [31:0] ld_tiles, ld_clips;

    logic enc_start_o, enc_amax_ok_o, enc_clip_i, enc_done_i;
    logic signed [8:0] enc_p_exp_o;
    logic enc_up_o;
    logic signed [ACC_W-1:0] enc_v_o[BLOCK], enc_amax_o;
    logic enc_vs_o[BLOCK];
    payload_t enc_p_i[BLOCK];
    scale_t enc_scale_i;
    logic amax_start_o, amax_valid_o, amax_last_o, amax_done_i;
    logic signed [ACC_W-1:0] amax_v_o[4], amax_mag_i;

    weight_reencode_loader #(.LANES(LANES), .AW(9)) u_ld (
        .clk(clk), .clr(clr), .start(start_ld), .p_exp(p_w), .up(1'b1), .transpose(1'b1),
        .n_out_blocks(16'd1), .n_kb(16'd4),
        .in_valid(ld_in_valid), .in_ready(ld_in_ready), .in_rec(ld_in_rec),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(ld_busy), .done(ld_done), .tiles_done(ld_tiles), .clips(ld_clips),
        .enc_start_o(enc_start_o), .enc_p_exp_o(enc_p_exp_o), .enc_up_o(enc_up_o),
        .enc_v_o(enc_v_o), .enc_vs_o(enc_vs_o), .enc_amax_o(enc_amax_o), .enc_amax_ok_o(enc_amax_ok_o),
        .enc_p_i(enc_p_i), .enc_scale_i(enc_scale_i), .enc_clip_i(enc_clip_i), .enc_done_i(enc_done_i),
        .amax_start_o(amax_start_o), .amax_valid_o(amax_valid_o), .amax_last_o(amax_last_o),
        .amax_v_o(amax_v_o), .amax_mag_i(amax_mag_i), .amax_done_i(amax_done_i));

    logic signed [ACC_W-1:0] s_v[BLOCK], s_max_v[4];
    logic s_vs[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin s_v[i] = '0; s_vs[i] = 1'b0; end
        for (int i = 0; i < 4; i++) s_max_v[i] = '0;
    end
    enc_share #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .UNITS(4)) u_enc (
        .clk(clk), .clr(clr), .s_clr(1'b0), .s_max_clr(1'b0), .sel_train(1'b1),
        .s_p_exp('0), .s_start(1'b0), .s_up(1'b0), .s_v(s_v), .s_vs(s_vs),
        .s_amax('0), .s_amax_ok(1'b0), .s_amax_take(), .s_p(), .s_scale(), .s_clip(), .s_done(),
        .s_max_start(1'b0), .s_max_valid(1'b0), .s_max_last(1'b0), .s_max_v(s_max_v),
        .s_amax_mag(), .s_amax_done(),
        .t_p_exp(enc_p_exp_o), .t_start(enc_start_o), .t_up(enc_up_o),
        .t_v(enc_v_o), .t_vs(enc_vs_o), .t_amax(enc_amax_o), .t_amax_ok(enc_amax_ok_o),
        .t_p(enc_p_i), .t_scale(enc_scale_i), .t_clip(enc_clip_i), .t_done(enc_done_i),
        .t_max_start(amax_start_o), .t_max_valid(amax_valid_o), .t_max_last(amax_last_o),
        .t_max_v(amax_v_o), .t_amax_mag(amax_mag_i), .t_amax_done(amax_done_i),
        .max_mag_now(),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

    // weight window
    logic ww_rd_en;
    logic [8:0] ww_rd_addr[LANES];
    logic [71:0] ww_rd_data[LANES];
    weight_window #(.LANES(LANES), .AW(9)) u_ww (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(ww_rd_en), .rd_addr(ww_rd_addr), .rd_data(ww_rd_data));

    // activation flat memory model (16 dZ row records)
    logic [71:0] act_mem[0:31];
    logic core_rd_en;
    logic [14:0] core_rd_a;
    logic [14:0] core_rd_w[LANES];
    payload_t act_blk[BLOCK];
    scale_t act_sc;
    payload_t ww_blk[LANES][BLOCK];
    scale_t ww_sc[LANES];
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    logic signed [ACC_W-1:0] acc_w[LANES];
    logic signed [ACC_W-1:0] as_data[LANES];
    logic ovf[LANES], nan[LANES];
    logic acc_valid, acc_we;
    logic [14:0] acc_addr;
    logic core_done, core_busy;

    logic [71:0] act_rec_q;
    always_ff @(posedge clk) if (core_rd_en) act_rec_q <= act_mem[core_rd_a[4:0]];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) act_blk[i] = payload_t'(act_rec_q[i*4 +: 4]);
        act_sc = scale_t'(act_rec_q[71:64]);
    end

    always_comb for (int l = 0; l < LANES; l++) ww_rd_addr[l] = core_rd_w[l][8:0];
    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            for (int i = 0; i < BLOCK; i++) ww_blk[l][i] = payload_t'(ww_rd_data[l][i*4 +: 4]);
            ww_sc[l] = scale_t'(ww_rd_data[l][71:64]);
        end
    end

    logic core_start = 1'b0;
    logic as_rd_en = 1'b0;
    logic [14:0] as_rd_addr = '0;
    logic signed [ACC_W-1:0] as_rd_data[LANES];

    engine_core #(.FMT(SCALE_UE6M2), .LANES(LANES), .AW(15), .ACC_DEPTH(32)) u_core (
        .clk(clk), .clr(clr), .start(core_start),
        .kb_count(8'd1), .n_count(8'd64), .m_count(8'd16),
        .ac_base(15'd0), .wc_base(15'd0),
        .w_swap(1'b1), .w_stream(1'b1), .wbuf_loaded(32'hFFFF_FFFF), .w_nst_in(15'd0),
        .st_mode(1'b1),
        .ac_blk_st(15'd16), .ac_row_st(15'd0), .w_blk_st(15'd0), .w_col_st(15'd0),
        .ac_grp_st(15'd16), .w_grp_st(15'd0),
        .acc_base(15'd0), .p_exp(9'sd13),
        .rd_en(core_rd_en), .rd_addr_a(core_rd_a), .rd_addr_w(core_rd_w),
        .rd_block_a(act_blk), .rd_scale_a(act_sc),
        .rd_block_w(ww_blk), .rd_scale_w(ww_sc),
        .lane_clr(), .lane_valid(), .lane_last(), .ia(ia), .iw(iw), .sc_a(), .sc_w(),
        .acc(acc_w), .ovf(ovf), .nan(nan), .acc_valid(acc_valid), .acc_we(acc_we), .acc_addr(acc_addr),
        .as_rd_en(as_rd_en), .as_rd_addr(as_rd_addr), .as_rd_data(as_rd_data),
        .busy(core_busy), .done(core_done), .fires(), .phase(), .super_done());

    assign ww_rd_en = core_rd_en;

    // fixture storage
    logic [71:0] fwd_rec[0:127];
    logic [71:0] dz_rec[0:31];
    longint exp_da[0:15][0:63];
    int nfwd;
    int checks = 0, fails = 0;
    task automatic chk(input bit c, input string m);
        checks++; if (!c) begin fails++; $display("FAIL: %s", m); end
    endtask

    initial begin
        int fd, k, v;
        int sc, cc;
        fd = $fopen("tb/vec_da_stream.txt", "r");
        if (fd == 0) $fatal(1, "no vec_da_stream.txt");
        k = $fscanf(fd, "%d %d %d %d %d %d\n", v, v, v, v, v, v);
        nfwd = 64;
        for (int t = 0; t < 64; t++) begin
            logic [71:0] rec;
            rec = 72'd0;
            k = $fscanf(fd, "%d", sc);
            rec[71:64] = 8'(sc);
            for (int i = 0; i < 16; i++) begin k = $fscanf(fd, "%d", cc); rec[i*4 +: 4] = 4'(cc); end
            fwd_rec[t] = rec;
        end
        for (int i = 0; i < 16; i++) begin
            logic [71:0] rec;
            rec = 72'd0;
            k = $fscanf(fd, "%d", sc);
            rec[71:64] = 8'(sc);
            for (int j = 0; j < 16; j++) begin k = $fscanf(fd, "%d", cc); rec[j*4 +: 4] = 4'(cc); end
            dz_rec[i] = rec;
            act_mem[i] = rec;
        end
        for (int i = 0; i < 16; i++)
            for (int f = 0; f < 64; f++) k = $fscanf(fd, "%d", exp_da[i][f]);
        $fclose(fd);

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);
        // load 64 forward weight records through the reencode loader
        @(negedge clk); start_ld = 1'b1;
        @(negedge clk); start_ld = 1'b0;
        for (int t = 0; t < 64; t++) begin
            ld_in_valid = 1'b1; ld_in_rec = fwd_rec[t];
            @(posedge clk);
            while (!ld_in_ready) @(posedge clk);
            @(negedge clk);
            ld_in_valid = 1'b0;
        end
        begin : wait_ld
            int w = 0;
            while ((ld_done !== 1'b1) && w < 200000) begin @(posedge clk); w++; end
            chk(ld_done === 1'b1, "loader never finished");
        end
        chk(ld_tiles == 32'd4, $sformatf("loader tiles %0d want 4", ld_tiles));
        repeat (2) @(posedge clk);

        // run dA walk
        @(negedge clk); core_start = 1'b1;
        @(negedge clk); core_start = 1'b0;
        begin : wait_core
            int w = 0;
            while ((core_done !== 1'b1) && w < 5000) begin @(posedge clk); w++; end
            chk(core_done === 1'b1, "engine never finished");
        end
        repeat (3) @(posedge clk);

        // drain 16 accumulator words
        for (int m = 0; m < 16; m++) begin
            @(negedge clk);
            as_rd_en = 1'b1; as_rd_addr = 15'(m);
            @(posedge clk);
            @(negedge clk);
            as_rd_en = 1'b0;
            for (int l = 0; l < LANES; l++) begin
                chk(longint'($signed(as_rd_data[l])) == exp_da[m][l],
                    $sformatf("dA[%0d][%0d] got %0d want %0d", m, l,
                              longint'($signed(as_rd_data[l])), exp_da[m][l]));
            end
        end

        if (fails == 0) $display(" PASS: da_stream %0d checks", checks);
        else $display("FAIL: da_stream %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
