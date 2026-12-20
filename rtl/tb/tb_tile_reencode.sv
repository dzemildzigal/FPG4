`timescale 1ns/1ps
module tb_tile_reencode;
    import fpg4_pkg::*;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0, up = 1'b1, transpose = 1'b0;
    logic signed [8:0] p_exp = 9'd40;
    logic in_valid = 1'b0, in_ready;
    logic [71:0] in_rec = 72'd0;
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

    logic signed [ACC_W-1:0] int_zero[BLOCK];
    always_comb for (int i = 0; i < BLOCK; i++) int_zero[i] = '0;
    tile_reencode dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .int_mode(1'b0), .int_valid(1'b0), .int_ready(), .int_row(4'd0), .int_v(int_zero),
        .emit_both(1'b0), .out_col(),
        .in_valid(in_valid), .in_ready(in_ready), .in_rec(in_rec),
        .busy(busy), .done(done), .tiles(tiles), .clips(clips),
        .out_valid(out_valid), .out_ready(out_ready), .out_rec(out_rec), .out_idx(out_idx),
        .enc_start_o(enc_start_o), .enc_p_exp_o(enc_p_exp_o), .enc_up_o(enc_up_o),
        .enc_v_o(enc_v_o), .enc_vs_o(enc_vs_o), .enc_amax_o(enc_amax_o), .enc_amax_ok_o(enc_amax_ok_o),
        .enc_p_i(enc_p_i), .enc_scale_i(enc_scale_i), .enc_clip_i(enc_clip_i), .enc_done_i(enc_done_i),
        .amax_start_o(amax_start_o), .amax_valid_o(amax_valid_o), .amax_last_o(amax_last_o),
        .amax_v_o(amax_v_o), .amax_mag_i(amax_mag_i), .amax_done_i(amax_done_i));

    // shared encoder, training side selected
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
        .t_max_v(amax_v_o), .t_amax_mag(amax_mag_i), .t_amax_done(amax_done_i));

    int fails = 0, checks = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    int fsc[0:15];
    int fcode[0:15][0:15];
    int tscale;
    int want_row[0:15][0:15];
    int want_tr[0:15][0:15];

    task automatic read_vec();
        int fd, got;
        fd = $fopen("tb/vec_reencode.txt", "r");
        if (fd == 0) $fatal(1, "no vec_reencode.txt");
        got = $fscanf(fd, "%d %d", p_exp, up);
        for (int i = 0; i < 16; i++) begin
            got = $fscanf(fd, "%d", fsc[i]);
            for (int j = 0; j < 16; j++) got = $fscanf(fd, "%d", fcode[i][j]);
        end
        got = $fscanf(fd, "%d", tscale);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) got = $fscanf(fd, "%d", want_row[i][j]);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) got = $fscanf(fd, "%d", want_tr[i][j]);
        $fclose(fd);
    endtask

    task automatic run_tile(input bit tr);
        int got_recs;
        logic [71:0] rec;
        begin
            got_recs = 0;
            transpose = tr;
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            // send 16 forward records, one per accepted clock
            for (int i = 0; i < 16; i++) begin
                rec = {8'(fsc[i]), 64'd0};
                for (int j = 0; j < 16; j++) rec[j*4 +: 4] = 4'(fcode[i][j]);
                in_valid = 1'b1; in_rec = rec;
                @(posedge clk);
                while (!in_ready) @(posedge clk);
                @(negedge clk);
                in_valid = 1'b0;
            end
            // collect 16 output records
            while (got_recs < 16) begin
                @(posedge clk);
                if (out_valid && out_ready) begin
                    int idx, sc, code;
                    idx = int'(out_idx);
                    sc = int'(out_rec[71:64]);
                    chk(out_idx == 4'(got_recs), $sformatf("record index %0d want %0d", out_idx, got_recs));
                    chk(sc == tscale, $sformatf("tr %0b rec %0d scale %0d want %0d", tr, idx, sc, tscale));
                    for (int j = 0; j < 16; j++) begin
                        code = int'(out_rec[j*4 +: 4]);
                        chk(code == (tr ? want_tr[got_recs][j] : want_row[got_recs][j]),
                            $sformatf("tr %0b rec %0d code %0d got %0d want %0d", tr, got_recs, j, code,
                                      tr ? want_tr[got_recs][j] : want_row[got_recs][j]));
                    end
                    got_recs++;
                end
            end
            repeat (3) @(posedge clk);
            chk(tiles == (tr ? 2 : 1), $sformatf("tiles %0d after tr %0b", tiles, tr));
        end
    endtask

    initial begin
        read_vec();
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        run_tile(1'b0);
        repeat (5) @(posedge clk);
        run_tile(1'b1);
        if (fails == 0) $display(" PASS: tile_reencode %0d checks", checks);
        else $display("FAIL: tile_reencode %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
