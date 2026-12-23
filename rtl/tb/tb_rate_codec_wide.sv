`timescale 1ns/1ps

module tb_rate_codec_wide;
    import fpg4_pkg::*;

    localparam int NT = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;              // 250 MHz
    logic clr = 1'b1;
    logic in_valid = 1'b0, in_ready;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b0;
    logic [1151:0] in_tile = '0;
    logic out_valid;
    logic [1023:0] out_payload;
    logic [7:0] out_scale;
    logic out_clip;

    tile_reencode_wide dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_ready(in_ready),
        .p_exp(p_exp), .up(up), .transpose(transpose), .in_tile(in_tile),
        .out_valid(out_valid), .out_payload(out_payload),
        .out_scale(out_scale), .out_clip(out_clip));

    // Every row uses scale 54 (p=40, up=1), so all values decode exactly on the grid.
    // Each row has a code-7 value. The tile maximum is 9216 and scale_snap returns 54 again.
    // Re-encoding under the same scale is the identity on the payload codes.
    function automatic logic [3:0] cell_nib(input int s, input int r, input int c);
        int k;
        logic sg;
        begin
            k = 1 + ((s + r*5 + c*3) % 7);
            if (c == 0) k = 7;
            sg = ((s + r + c) & 1) && (k != 0);
            cell_nib = {sg, 3'(k)};
        end
    endfunction

    function automatic logic [1023:0] make_pay(input int s);
        logic [1023:0] p;
        begin
            p = '0;
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    p[r*64 + c*4 +: 4] = cell_nib(s, r, c);
            make_pay = p;
        end
    endfunction

    function automatic logic [1151:0] make_tile(input int s);
        logic [1151:0] t;
        begin
            t = '0;
            for (int r = 0; r < 16; r++) begin
                t[r*72 + 64 +: 8] = 8'd54;
                for (int c = 0; c < 16; c++)
                    t[r*72 + c*4 +: 4] = cell_nib(s, r, c);
            end
            make_tile = t;
        end
    endfunction

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_in_cyc = -1, first_out_cyc = -1, last_out_cyc = -1;
    int value_errors = 0, scale_errors = 0, clip_errors = 0, stalls = 0;

    always @(posedge clk) begin
        if (!clr) begin
            if (in_valid && first_in_cyc < 0) first_in_cyc <= cyc;
            if (in_valid && !in_ready) stalls <= stalls + 1;
            if (out_valid) begin
                if (out_beats == 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                if (out_payload !== make_pay(out_beats)) value_errors <= value_errors + 1;
                if (out_scale !== 8'd54) scale_errors <= scale_errors + 1;
                if (out_clip !== 1'b0) clip_errors <= clip_errors + 1;
                out_beats <= out_beats + 1;
            end
        end
    end

    int checks = 0, fails = 0;
    task automatic chk(input bit c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    initial begin
        int sent;
        int span, gaps, latency;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        sent = 0;
        while (sent < NT) begin
            @(negedge clk);
            in_valid = 1'b1;
            in_tile = make_tile(sent);
            sent++;
        end
        @(negedge clk);
        in_valid = 1'b0;

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < NT) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == NT, $sformatf("output beats %0d want %0d", out_beats, NT));
        chk(value_errors == 0, $sformatf("payload errors %0d", value_errors));
        chk(scale_errors == 0, $sformatf("scale errors %0d", scale_errors));
        chk(clip_errors == 0, $sformatf("clip errors %0d", clip_errors));
        chk(stalls == 0, $sformatf("source stalls %0d", stalls));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        latency = first_out_cyc - first_in_cyc;
        bytes = real'(out_beats) * 1032.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE tile_codec_wide width_bits 1032 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
                 out_beats, span, gaps, bpc, gbps, stalls);
        $display("NOTE tile_codec_wide: one 16 by 16 TILE16 tile every clock, fixed latency %0d clocks", latency);

        if (fails == 0)
            $display(" PASS: rate_codec_wide %0d checks", checks);
        else
            $display("FAIL: rate_codec_wide %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
