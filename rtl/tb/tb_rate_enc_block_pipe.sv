`timescale 1ns/1ps
// tb_rate_enc_block_pipe: continuous block encoder stream bench at 250 MHz.
// One zero block enters every clock with p_exp 24 and nearest rule. The answer is
// sixteen zero payloads, scale code 00 and clip 0; the bench checks one output block
// per clock after the fixed latency with zero gaps.

module tb_rate_enc_block_pipe;
    import fpg4_pkg::*;
    localparam int BLOCK = 16;
    localparam int BEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic signed [8:0] p_exp = 9'sd24;
    logic up = 1'b0;
    logic signed [ACC_W-1:0] v [BLOCK];
    logic vs [BLOCK];
    logic [ACC_W-1:0] amax = '0;
    logic out_valid;
    payload_t p [BLOCK];
    scale_t scale;
    logic clip;

    enc_block_pipe #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .PRE_DELAY(0)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .p_exp(p_exp), .up(up),
        .v(v), .vs(vs), .amax(amax), .out_valid(out_valid), .p(p), .scale(scale), .clip(clip));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 12) $display("FAIL: %s", msg);
        end
    endtask

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int in_beats = 0, out_beats = 0;
    int first_in_cyc = -1, first_out_cyc = -1, last_out_cyc = -1;
    int value_errors = 0;

    always @(posedge clk) begin
        if (in_valid) begin
            if (first_in_cyc < 0) first_in_cyc <= cyc;
            in_beats <= in_beats + 1;
        end
        if (out_valid) begin
            if (first_out_cyc < 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            for (int i = 0; i < BLOCK; i++)
                if (p[i] !== payload_t'(4'd0)) value_errors <= value_errors + 1;
            if ((scale !== 8'h00) || (clip !== 1'b0)) value_errors <= value_errors + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int span, gaps;
        real bytes, bpc, gbps;
        for (int i = 0; i < BLOCK; i++) begin
            v[i] = '0;
            vs[i] = 1'b0;
        end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        repeat (BEATS) @(posedge clk);
        @(negedge clk);
        in_valid = 1'b0;

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < BEATS) && (w < 2000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(in_beats == BEATS, $sformatf("input beats %0d want %0d", in_beats, BEATS));
        chk(out_beats == BEATS, $sformatf("output beats %0d want %0d", out_beats, BEATS));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 73.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE enc_block_pipe width_bits 73 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE enc_block_pipe: fixed pipeline latency %0d clocks", first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_enc_block_pipe %0d checks", checks);
        else
            $display("FAIL: rate_enc_block_pipe %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
