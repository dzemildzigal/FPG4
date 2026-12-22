`timescale 1ns/1ps
// tb_rate_codec: Phase 1 baseline rate measurement for tile_reencode.
//
// The source presents 16 forward records (72 bits each) and keeps in_valid high until the DUT
// accepts all 16 beats. The sink keeps out_ready high and accepts every output record. The bench
// prints the measured span, gaps, bytes per clock, and source stalls. The strict rate-contract
// gate turns on after the generalized tile codec replaces this baseline block.

module tb_rate_codec;
    import fpg4_pkg::*;

    logic clk = 1'b0;
    always #2 clk = ~clk;              // 250 MHz target clock
    logic clr = 1'b1;
    logic start = 1'b0, up = 1'b1, transpose = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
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

    tile_reencode dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .int_mode(1'b0), .int_valid(1'b0), .int_ready(), .int_row(4'd0), .int_col(4'd0), .int_d('0),
        .emit_both(1'b0), .out_col(),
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

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    function automatic logic [71:0] rec_for(input int row);
        logic [71:0] r;
        r = {8'h54, 64'd0};
        for (int j = 0; j < 16; j++)
            r[j*4 +: 4] = 4'((row + j) & 7);
        rec_for = r;
    endfunction

    int in_beats = 0, out_beats = 0;
    int src_stall = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int start_cyc = 0, done_cyc = 0;
    logic done_seen = 1'b0;

    always @(posedge clk) begin
        if (!clr) begin
            if (done) done_seen <= 1'b1;
            if (in_valid && in_ready) in_beats <= in_beats + 1;
            if (in_valid && !in_ready) src_stall <= src_stall + 1;
            if (out_valid && out_ready) begin
                if (out_beats == 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                out_beats <= out_beats + 1;
            end
        end
    end

    initial begin
        int sent;
        int span, total_cycles, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;
        start_cyc = cyc;

        sent = 0;
        in_valid = 1'b1;
        in_rec = rec_for(0);
        while (sent < 16) begin
            @(posedge clk);
            if (in_ready) sent++;
            @(negedge clk);
            if (sent < 16) begin
                in_valid = 1'b1;
                in_rec = rec_for(sent);
            end else begin
                in_valid = 1'b0;
            end
        end

        begin : wait_out
            int w;
            w = 0;
            while ((!done_seen || out_beats < 16) && w < 5000) begin
                @(posedge clk);
                w++;
            end
            done_cyc = cyc;
        end

        chk(in_beats == 16, $sformatf("input beats %0d", in_beats));
        chk(out_beats == 16, $sformatf("output beats %0d", out_beats));
        chk(done_seen, "done pulse seen");
        chk(tiles == 32'd1, $sformatf("tiles %0d", tiles));

        span = last_out_cyc - first_out_cyc + 1;
        total_cycles = done_cyc - start_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 9.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;  // bytes per clock at 250 MHz -> GB/s

        $display("RATE codec_tile72 width_bits 72 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d total_cycles %0d",
                 out_beats, span, gaps, bpc, gbps, src_stall, total_cycles);
        $display("NOTE codec baseline: input beats 16, source stalls %0d, input-to-output total %0d clocks",
                 src_stall, total_cycles);

        if (fails == 0)
            $display(" PASS: rate_codec baseline %0d checks", checks);
        else
            $display("FAIL: rate_codec %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
