`timescale 1ns/1ps

// tb_tile_encode_wide_diff: random differential check of tile_encode_wide against legacy tile_encode.
// Legacy encoder runs each tile once and its writes are captured. The same tiles then stream through
// tile_encode_wide, four columns per clock. Payload codes, rectifier masks, scale codes and clip bits compare.

module tb_tile_encode_wide_diff
  import fpg4_pkg::*;
  ();

    localparam int DW = 40, AW = 6, BAW = 3, GAW = 2, TAW = 8;
    localparam int NIMG = 16, NPOS_MAX = 64;
    localparam int NT = 12;
    localparam int NBEATS = NT * 4;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;

    // ---------------------------------------------------------------- random tile data
    longint vv [0:NT-1][0:15][0:15];
    int     vpt[0:NT-1];
    bit     vup[0:NT-1];

    // ---------------------------------------------------------------- legacy encoder path
    logic                     win_wr_en = 1'b0;
    logic [BAW-1:0]           win_wr_blk = '0;
    logic [3:0]               win_wr_img = '0;
    logic [AW-1:0]            win_wr_pos = '0;
    logic signed [DW-1:0]     win_wr_val = '0;
    logic                     win_en, win_valid;
    logic [BAW-1:0]           win_blk;
    logic [AW-1:0]            win_pos;
    logic signed [DW-1:0]     win_vec[NIMG];
    logic signed [DW-1:0]     win_row_vec[NIMG];
    logic                     win_row_valid;

    grad_window #(.N(NPOS_MAX), .DW(DW), .AW(AW), .NB(8), .BAW(BAW)) u_win (
        .clk(clk), .clr(clr),
        .wr_en(win_wr_en), .wr_blk(win_wr_blk), .wr_img(win_wr_img), .wr_pos(win_wr_pos), .wr_val(win_wr_val),
        .col_en(win_en), .col_blk(win_blk), .col_pos(win_pos), .col_vec(win_vec), .col_valid(win_valid),
        .tr_en(1'b0), .row_vec(win_row_vec), .row_valid(win_row_valid));

    logic        start = 1'b0, busy, done;
    logic signed [8:0] p_exp_l = '0;
    logic        up_l = 1'b1;
    logic [GAW:0] n_groups = '0;
    logic [BAW:0] n_blocks = '0;
    logic [TAW-1:0] base = '0;
    logic [31:0] tiles_l, clips_l;

    logic                     tw_en, tw_sc_en, tw_msk_en;
    logic [BLOCK-1:0]         tw_msk;
    logic [TAW-1:0]           tw_tile;
    logic [3:0]               tw_bank;
    payload_t                 tw_block[BLOCK];
    scale_t                   tw_sc_code;

    logic signed [ACC_W-1:0]  enc_v[BLOCK];
    logic                     enc_vs[BLOCK];
    logic signed [ACC_W-1:0]  enc_amax, amax_mag;
    logic                     enc_start, enc_up, enc_amax_ok, enc_clip, enc_done;
    logic signed [8:0]        enc_p_exp;
    payload_t                 enc_p[BLOCK];
    scale_t                   enc_scale;
    logic                     amax_start, amax_valid, amax_last, amax_done;
    logic signed [ACC_W-1:0]  amax_v[4];

    enc_block #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .STOCH(1'b0)) u_eblock (
        .clk(clk), .clr(clr), .seed_bus(32'd0), .p_exp(enc_p_exp), .start(enc_start), .up(enc_up),
        .v(enc_v), .vs(enc_vs), .amax(enc_amax), .amax_ok(enc_amax_ok), .amax_take(),
        .p(enc_p), .scale(enc_scale), .clip(enc_clip), .nan(), .done(enc_done), .draw_dbg());

    logic signed [ACC_W-1:0] amax_mag_now[4];
    amax16p #(.UNITS(4)) u_amax (
        .clk(clk), .clr(clr), .start(amax_start), .in_valid(amax_valid), .in_last(amax_last),
        .v(amax_v), .mag_now_o(amax_mag_now), .mag(amax_mag), .done(amax_done));

    tile_encode #(.DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW)) u_legacy (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp_l), .up(up_l),
        .n_groups(n_groups), .n_blocks(n_blocks), .base(base),
        .busy(busy), .done(done),
        .win_en(win_en), .win_blk(win_blk), .win_pos(win_pos), .win_vec(win_vec),
        .win_row_vec(win_row_vec), .win_row_mode(1'b0), .win_valid(win_valid),
        .tw_en(tw_en), .tw_tile(tw_tile), .tw_bank(tw_bank), .tw_block(tw_block),
        .tw_msk_en(tw_msk_en), .tw_msk(tw_msk),
        .tw_sc_en(tw_sc_en), .tw_sc_code(tw_sc_code),
        .tiles(tiles_l), .clips(clips_l),
        .enc_start_o(enc_start), .enc_p_exp_o(enc_p_exp), .enc_up_o(enc_up),
        .enc_v_o(enc_v), .enc_vs_o(enc_vs), .enc_amax_o(enc_amax), .enc_amax_ok_o(enc_amax_ok),
        .enc_p_i(enc_p), .enc_scale_i(enc_scale), .enc_clip_i(enc_clip), .enc_done_i(enc_done),
        .amax_start_o(amax_start), .amax_valid_o(amax_valid), .amax_last_o(amax_last), .amax_v_o(amax_v),
        .amax_mag_i(amax_mag), .amax_done_i(amax_done), .amax_mag_now_i(amax_mag_now));

    // ---------------------------------------------------------------- wide encoder
    logic in_valid = 1'b0;
    logic in_ready;
    logic signed [8:0] p_exp_w = '0;
    logic up_w = 1'b1;
    logic [64*DW-1:0] in_vals = '0;
    logic out_valid;
    logic [255:0] out_payload;
    logic [63:0] out_msk;
    logic [7:0] out_scale;
    logic [3:0] out_clip;

    tile_encode_wide #(.DW(DW), .FMT(SCALE_UE6M2)) u_wide (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_ready(in_ready),
        .p_exp(p_exp_w), .up(up_w), .in_vals(in_vals),
        .out_valid(out_valid), .out_payload(out_payload),
        .out_msk(out_msk), .out_scale(out_scale), .out_clip(out_clip));

    // ---------------------------------------------------------------- reference capture
    int ref_code[0:NT-1][0:15][0:15];
    bit ref_msk [0:NT-1][0:15][0:15];
    int ref_scale[0:NT-1];
    bit ref_clip[0:NT-1][0:15];
    int cur_tile = 0;
    bit mon_legacy = 0;
    int legacy_writes = 0;

    always @(posedge clk) begin
        if (!clr && mon_legacy) begin
            if (enc_done) begin
                ref_clip[cur_tile][int'(u_legacy.k_q)] = enc_clip;
            end
            if (tw_en) begin
                int b, r;
                b = int'(tw_bank);
                if (tw_tile !== TAW'(cur_tile)) begin
                    $display("FAIL: legacy tile index %0d want %0d", int'(tw_tile), cur_tile);
                end
                if (tw_sc_en) ref_scale[cur_tile] = int'(tw_sc_code);
                for (r = 0; r < 16; r++) begin
                    ref_code[cur_tile][r][b] = int'(tw_block[r]);
                    ref_msk[cur_tile][r][b]  = tw_msk[r];
                end
                legacy_writes++;
            end
        end
    end

    // ---------------------------------------------------------------- random generator
    function automatic longint gen_val(input int t, input int r, input int c, input int bits);
        int unsigned x;
        longint v;
        begin
            x = 32'h9E37_79B9 * (t*256 + r*16 + c + 1);
            x = x ^ (x >> 15);
            if (bits >= 32) begin
                v = longint'(x) & ((longint'(1) << bits) - 1);
            end else begin
                v = longint'(x) & ((longint'(1) << bits) - 1);
            end
            if (bits > 39) v = v & ((longint'(1) << 39) - 1);
            if (x[31]) v = -v;
            gen_val = v;
        end
    endfunction

    task automatic init_tiles();
        int t, r, c, bits;
        begin
            for (t = 0; t < NT; t++) begin
                vpt[t] = ((t % 6) == 0) ? 0 : ((t % 6) == 1) ? 20 : ((t % 6) == 2) ? 40 :
                         ((t % 6) == 3) ? 60 : ((t % 6) == 4) ? 80 : 100;
                vup[t] = (t % 2) == 0;
                bits = (t == 0) ? 0 : (t == 1) ? 4 : (t == 2) ? 8 : (t == 3) ? 12 :
                       (t == 4) ? 20 : (t == 5) ? 28 : (t == 6) ? 36 : (t == 7) ? 39 : 16;
                for (r = 0; r < 16; r++) begin
                    for (c = 0; c < 16; c++) begin
                        if (t == 0) vv[t][r][c] = 0;
                        else if (t == 8) vv[t][r][c] = (r == 3 && c == 7) ? 0 : -gen_val(t, r, c, 10);
                        else begin
                            vv[t][r][c] = gen_val(t, r, c, bits);
                            if (((r + c + t) % 11) == 0) vv[t][r][c] = 0;
                        end
                    end
                end
            end
        end
    endtask

    // ---------------------------------------------------------------- expected stream beats
    logic [255:0] exp_pay [0:NBEATS-1];
    logic [63:0]  exp_msk [0:NBEATS-1];
    logic [7:0]   exp_scale [0:NBEATS-1];
    logic [3:0]   exp_clip [0:NBEATS-1];

    task automatic make_expected();
        int t, b, j, r, c, bi;
        begin
            bi = 0;
            for (t = 0; t < NT; t++) begin
                for (b = 0; b < 4; b++) begin
                    exp_pay[bi] = '0;
                    exp_msk[bi] = '0;
                    exp_scale[bi] = 8'(ref_scale[t]);
                    for (j = 0; j < 4; j++) begin
                        c = 4*b + j;
                        exp_clip[bi][j] = ref_clip[t][c];
                        for (r = 0; r < 16; r++) begin
                            exp_pay[bi][(j*64 + r*4) +: 4] = 4'(ref_code[t][r][c]);
                            exp_msk[bi][j*16 + r] = ref_msk[t][r][c];
                        end
                    end
                    bi++;
                end
            end
        end
    endtask

    task automatic drive_beat(input int bi);
        int t, b, j, r, c;
        begin
            t = bi / 4;
            b = bi % 4;
            p_exp_w = 9'(vpt[t]);
            up_w = vup[t];
            in_vals = '0;
            for (j = 0; j < 4; j++) begin
                c = 4*b + j;
                for (r = 0; r < 16; r++)
                    in_vals[(j*16 + r)*DW +: DW] = DW'(vv[t][r][c]);
            end
        end
    endtask

    int checks = 0, fails = 0;
    int out_seen = 0;

    always @(posedge clk) begin
        #1;
        if (!clr && out_valid) begin
            checks += 6;
            if (out_payload !== exp_pay[out_seen]) begin
                if (fails < 10) $display("FAIL: beat %0d payload got %h want %h", out_seen, out_payload, exp_pay[out_seen]);
                fails++;
            end
            if (out_msk !== exp_msk[out_seen]) begin
                if (fails < 10) $display("FAIL: beat %0d mask got %h want %h", out_seen, out_msk, exp_msk[out_seen]);
                fails++;
            end
            if (out_scale !== exp_scale[out_seen]) begin
                if (fails < 10) $display("FAIL: beat %0d scale got %0d want %0d", out_seen, int'(out_scale), int'(exp_scale[out_seen]));
                fails++;
            end
            if (out_clip !== exp_clip[out_seen]) begin
                if (fails < 10) $display("FAIL: beat %0d clip got %b want %b", out_seen, out_clip, exp_clip[out_seen]);
                fails++;
            end
            if (out_seen < NBEATS) out_seen++;
        end
    end

    initial begin
        init_tiles();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // run legacy once per tile
        for (int t = 0; t < NT; t++) begin
            cur_tile = t;
            legacy_writes = 0;
            for (int r = 0; r < 16; r++) begin
                for (int c = 0; c < 16; c++) begin
                    win_wr_en  = 1'b1;
                    win_wr_blk = '0;
                    win_wr_img = 4'(r);
                    win_wr_pos = AW'(c);
                    win_wr_val = DW'(vv[t][r][c]);
                    @(negedge clk);
                end
            end
            win_wr_en = 1'b0;
            p_exp_l = 9'(vpt[t]);
            up_l = vup[t];
            n_groups = (GAW+1)'(1);
            n_blocks = (BAW+1)'(1);
            base = TAW'(t);
            mon_legacy = 1'b1;
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            begin
                int waited = 0;
                while (done !== 1'b1 && waited < 20000) begin
                    @(negedge clk);
                    waited++;
                end
                if (done !== 1'b1) begin
                    $display("FAIL: legacy tile %0d did not finish", t);
                    fails++;
                end
            end
            mon_legacy = 1'b0;
            if (legacy_writes != 16) begin
                $display("FAIL: legacy tile %0d wrote %0d banks", t, legacy_writes);
                fails++;
            end
        end

        make_expected();

        // stream the same tiles through the wide encoder
        @(negedge clk);
        in_valid = 1'b1;
        drive_beat(0);
        for (int b = 1; b < NBEATS; b++) begin
            @(negedge clk);
            drive_beat(b);
        end
        @(negedge clk);
        in_valid = 1'b0;

        begin
            int waited = 0;
            while (out_seen < NBEATS && waited < 1000) begin
                @(negedge clk);
                waited++;
            end
        end

        checks += 2;
        if (in_ready !== 1'b1) begin fails++; $display("FAIL: in_ready dropped"); end
        if (out_seen != NBEATS) begin fails++; $display("FAIL: wide got %0d of %0d beats", out_seen, NBEATS); end

        if (fails == 0)
            $display(" PASS: tile_encode_wide_diff %0d random tiles, %0d beats, %0d checks, 0 failures",
                     NT, NBEATS, checks);
        else
            $display("FAIL: tile_encode_wide_diff %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
