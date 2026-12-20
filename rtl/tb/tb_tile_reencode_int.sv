`timescale 1ns/1ps
module tb_tile_reencode_int;
    import fpg4_pkg::*;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1, start = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b0, int_mode = 1'b1, emit_both = 1'b1;
    logic int_valid = 1'b0, int_ready;
    logic [3:0] int_row = '0, int_col = '0;
    logic signed [ACC_W-1:0] int_d = '0;
    logic out_col;
    logic in_valid = 1'b0, in_ready;
    logic [71:0] in_rec = '0;
    logic busy, done;
    logic [31:0] tiles, clips;
    logic out_valid, out_ready = 1'b1;
    logic [71:0] out_rec;
    logic [3:0] out_idx;
    logic enc_start_o, enc_amax_ok_o, enc_clip_i, enc_done_i;
    logic signed [8:0] enc_p_exp_o;
    logic enc_up_o;
    logic signed [ACC_W-1:0] enc_v_o[BLOCK], enc_amax_o;
    logic enc_vs_o[BLOCK];
    payload_t enc_p_i[BLOCK];
    scale_t enc_scale_i;
    logic amax_start_o, amax_valid_o, amax_last_o, amax_done_i;
    logic signed [ACC_W-1:0] amax_v_o[4], amax_mag_i;

    tile_reencode dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .int_mode(int_mode), .int_valid(int_valid), .int_ready(int_ready), .int_row(int_row), .int_col(int_col), .int_d(int_d),
        .emit_both(emit_both), .out_col(out_col),
        .in_valid(in_valid), .in_ready(in_ready), .in_rec(in_rec),
        .busy(busy), .done(done), .tiles(tiles), .clips(clips),
        .out_valid(out_valid), .out_ready(out_ready), .out_rec(out_rec), .out_idx(out_idx),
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
        .t_max_v(amax_v_o), .t_amax_mag(amax_mag_i), .t_amax_done(amax_done_i), .max_mag_now(),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

    longint T[16][16];
    int wrow[16][16], wcol[16][16], tscale;
    int checks = 0, fails = 0;
    task automatic chk(input bit c, input string m);
        checks++; if (!c) begin fails++; $display("FAIL: %s", m); end
    endtask

    initial begin
        int fd, k, v;
        fd = $fopen("tb/vec_reencode_int.txt", "r");
        if (fd == 0) $fatal(1, "no vec_reencode_int.txt");
        k = $fscanf(fd, "%d %d %d\n", v, v, tscale);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", T[i][j]);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", wrow[i][j]);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", wcol[i][j]);
        $fclose(fd);

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        // send 16 rows of 16 values, one scalar value per accepted clock
        for (int r = 0; r < 16; r++) begin
            for (int j = 0; j < 16; j++) begin
                @(negedge clk);
                int_valid = 1'b1; int_row = 4'(r); int_col = 4'(j); int_d = ACC_W'(T[r][j]);
                @(posedge clk);
                while (!int_ready) @(posedge clk);
            end
        end
        @(negedge clk);
        int_valid = 1'b0;

        // collect 32 records: first 16 row orientation, then 16 column orientation
        begin : collect
            int got = 0, w = 0;
            while (got < 32 && w < 50000) begin
                @(posedge clk);
                w++;
                if (out_valid && out_ready) begin
                    int sc = int'(out_rec[71:64]);
                    chk(sc == tscale, $sformatf("pad %0d rec %0d scale %0d want %0d", got/16, got%16, sc, tscale));
                    chk(out_idx == 4'(got % 16), $sformatf("pad %0d idx %0d", got/16, out_idx));
                    chk(out_col === 1'(got / 16), $sformatf("rec %0d out_col %0b", got, out_col));
                    for (int j = 0; j < 16; j++) begin
                        int code = int'(out_rec[j*4 +: 4]);
                        int want = (got < 16) ? wrow[got][j] : wcol[got-16][j];
                        chk(code == want, $sformatf("rec %0d j %0d got %0d want %0d", got, j, code, want));
                    end
                    got++;
                end
            end
            chk(got == 32, $sformatf("records %0d want 32", got));
        end
        @(posedge clk);
        chk(tiles == 32'd1, $sformatf("tiles %0d want 1", tiles));
        if (fails == 0) $display(" PASS: tile_reencode_int %0d checks", checks);
        else $display("FAIL: tile_reencode_int %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
