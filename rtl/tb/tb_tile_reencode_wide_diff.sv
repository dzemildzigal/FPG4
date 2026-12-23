`timescale 1ns/1ps

// Random differential bench: tile_reencode_wide against the legacy tile_reencode.
// Each tile uses a random point, random scales, random payload codes, random up and transpose flags.
module tb_tile_reencode_wide_diff;
    import fpg4_pkg::*;

    localparam int NTRY = 10;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // wide DUT
    logic w_valid = 1'b0, w_ready;
    logic signed [8:0] w_p = 9'sd40;
    logic w_up = 1'b1, w_tr = 1'b0;
    logic [1151:0] w_tile = '0;
    logic w_out_valid;
    logic [1023:0] w_out_pay;
    logic [7:0] w_out_scale;
    logic w_out_clip;

    tile_reencode_wide u_w (
        .clk(clk), .clr(clr),
        .in_valid(w_valid), .in_ready(w_ready),
        .p_exp(w_p), .up(w_up), .transpose(w_tr), .in_tile(w_tile),
        .out_valid(w_out_valid), .out_payload(w_out_pay),
        .out_scale(w_out_scale), .out_clip(w_out_clip));

    // legacy DUT with shared encoder
    logic l_start = 1'b0;
    logic signed [8:0] l_p = 9'sd40;
    logic l_up = 1'b1, l_tr = 1'b0;
    logic l_in_valid = 1'b0, l_in_ready;
    logic [71:0] l_in_rec = 72'd0;
    logic l_out_valid, l_out_ready = 1'b1;
    logic [71:0] l_out_rec;
    logic [3:0] l_out_idx;
    logic l_busy, l_done;
    logic [31:0] l_tiles, l_clips;
    logic enc_start_o, enc_amax_ok_o, enc_clip_i, enc_done_i;
    logic signed [8:0] enc_p_exp_o;
    logic enc_up_o;
    logic signed [ACC_W-1:0] enc_v_o[BLOCK], enc_amax_o;
    logic enc_vs_o[BLOCK];
    payload_t enc_p_i[BLOCK];
    scale_t enc_scale_i;
    logic amax_start_o, amax_valid_o, amax_last_o, amax_done_i;
    logic signed [ACC_W-1:0] amax_v_o[4], amax_mag_i;

    tile_reencode u_l (
        .clk(clk), .clr(clr), .start(l_start), .p_exp(l_p), .up(l_up), .transpose(l_tr),
        .int_mode(1'b0), .int_valid(1'b0), .int_ready(), .int_row(4'd0), .int_col(4'd0), .int_d('0),
        .emit_both(1'b0), .out_col(),
        .in_valid(l_in_valid), .in_ready(l_in_ready), .in_rec(l_in_rec),
        .busy(l_busy), .done(l_done), .tiles(l_tiles), .clips(l_clips),
        .out_valid(l_out_valid), .out_ready(l_out_ready), .out_rec(l_out_rec), .out_idx(l_out_idx),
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
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

    int checks = 0, fails = 0;
    task automatic chk(input bit c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    int unsigned lfsr = 32'hC001_D00D;
    function automatic int unsigned rnd();
        lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
        rnd = lfsr;
    endfunction

    logic w_pending = 1'b0;
    logic [1023:0] w_got_pay;
    logic [7:0] w_got_scale;
    logic w_got_clip;
    logic w_got_flag = 1'b0;

    always @(posedge clk) begin
        if (!clr && w_out_valid && w_pending) begin
            w_got_pay <= w_out_pay;
            w_got_scale <= w_out_scale;
            w_got_clip <= w_out_clip;
            w_got_flag <= 1'b1;
        end
    end

    int tile_sc [16];
    int tile_code [16][16];
    int got_idx;
    logic [1023:0] exp_pay;
    int exp_scale;
    logic exp_clip;

    initial begin
        int p_choices [9];
        int psel, up_val, tr_val;
        int e_max, e_pick, m_pick, sc, npick;
        int clips_before;
        logic [1151:0] tvec;
        logic [1023:0] l_pay;

        p_choices[0] = -100; p_choices[1] = -20; p_choices[2] = 0;
        p_choices[3] = 20;   p_choices[4] = 40;  p_choices[5] = 60;
        p_choices[6] = 80;   p_choices[7] = 100; p_choices[8] = 120;

        repeat (4) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        for (int t = 0; t < NTRY; t++) begin
            // Build one random tile whose decoded magnitudes stay inside 48 bits.
            psel = int'(rnd() % 9);
            l_p = 9'(p_choices[psel]);
            up_val = int'(rnd() & 1);
            tr_val = int'(rnd() & 1);
            l_up = 1'(up_val);
            l_tr = 1'(tr_val);

            tvec = '0;
            for (int r = 0; r < 16; r++) begin
                // Keep decoded values inside the signed 48-bit accumulator range:
                // max product is 84 (< 2^7), so E <= 40 keeps the top bit at 46 or lower.
                if (p_choices[psel] < 0) e_max = 0;
                else if (p_choices[psel] + 6 > 63) e_max = 63;
                else e_max = p_choices[psel] + 6;
                e_pick = int'(rnd() % (e_max + 1));
                m_pick = int'(rnd() & 3);
                sc = (e_pick << 2) | m_pick;
                tile_sc[r] = sc;
                tvec[r*72 + 64 +: 8] = 8'(sc);
                for (int c = 0; c < 16; c++) begin
                    // Occasional zero rows and zero records.
                    if ((r == 5) && (t == 2)) tile_code[r][c] = 0;
                    else tile_code[r][c] = int'(rnd() & 15);
                    tvec[r*72 + c*4 +: 4] = 4'(tile_code[r][c]);
                end
            end

            // Send one tile to the wide DUT.
            @(negedge clk);
            w_valid = 1'b1;
            w_p = l_p; w_up = l_up; w_tr = l_tr; w_tile = tvec;
            w_pending = 1'b1;
            w_got_flag = 1'b0;
            @(negedge clk);
            w_valid = 1'b0;

            // Run the legacy DUT on the same tile.
            clips_before = int'(l_clips);
            l_start = 1'b1;
            @(negedge clk);
            l_start = 1'b0;
            for (int r = 0; r < 16; r++) begin
                logic [71:0] rec;
                rec = 72'd0;
                rec[71:64] = 8'(tile_sc[r]);
                for (int c = 0; c < 16; c++) rec[c*4 +: 4] = 4'(tile_code[r][c]);
                l_in_valid = 1'b1;
                l_in_rec = rec;
                @(posedge clk);
                while (!l_in_ready) @(posedge clk);
                @(negedge clk);
                l_in_valid = 1'b0;
            end

            exp_pay = '0;
            exp_scale = 0;
            got_idx = 0;
            begin : collect_legacy
                int w = 0;
                while ((got_idx < 16) && (w < 50000)) begin
                    @(posedge clk);
                    w++;
                    if (l_out_valid && l_out_ready) begin
                        exp_pay[int'(l_out_idx)*64 +: 64] = l_out_rec[63:0];
                        if (got_idx == 0) exp_scale = int'(l_out_rec[71:64]);
                        got_idx++;
                    end
                end
                chk(got_idx == 16, $sformatf("tile %0d legacy records %0d", t, got_idx));
            end
            repeat (3) @(posedge clk);
            exp_clip = (int'(l_clips) != clips_before);

            // Wait for the wide DUT tile.
            begin : wait_wide
                int w = 0;
                while (!w_got_flag && (w < 2000)) begin @(posedge clk); w++; end
                chk(w_got_flag, $sformatf("tile %0d wide output missing", t));
            end
            w_pending = 1'b0;

            chk(int'(w_got_scale) == exp_scale,
                $sformatf("tile %0d scale %0d want %0d", t, w_got_scale, exp_scale));
            chk(w_got_clip === exp_clip,
                $sformatf("tile %0d clip %0b want %0b", t, w_got_clip, exp_clip));
            for (int r = 0; r < 16; r++) begin
                if (w_got_pay[r*64 +: 64] !== exp_pay[r*64 +: 64])
                    chk(1'b0, $sformatf("tile %0d row %0d got %016x want %016x", t, r,
                        w_got_pay[r*64 +: 64], exp_pay[r*64 +: 64]));
                else
                    chk(1'b1, "");
            end
        end

        if (fails == 0) $display(" PASS: tile_reencode_wide_diff %0d random tiles, %0d checks, 0 failures", NTRY, checks);
        else            $display("FAIL: tile_reencode_wide_diff %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
