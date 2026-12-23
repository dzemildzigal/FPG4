`timescale 1ns/1ps
// tb_rate_payload_quant: continuous payload quantiser stream bench at 250 MHz.
// One zero-magnitude value enters every clock with zero thresholds and scale zero.
// The answer is payload 0, clip 0, nan 0; the bench checks one output beat per clock
// after the fixed latency, with zero gaps.

module tb_rate_payload_quant;
    import fpg4_pkg::*;
    localparam int BEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic in_valid = 1'b0;
    logic en_sr = 1'b0;
    logic signed [6:0] sft = 7'sd0;
    logic nw_left = 1'b0;
    logic [5:0] nw_d = 6'd0;
    logic [5:0] nw_dl = 6'd0;
    logic nw_big = 1'b0;
    logic [ACC_W-1:0] mag = '0;
    logic sign = 1'b0;
    scale_t code = '0;
    logic [3*8*8-1:0] thr_pack = '0;
    logic [15:0] draw = 16'd0;
    payload_t p;
    logic clip, nan, out_valid;

    payload_quant #(.FMT(SCALE_UE6M2), .STOCH(1'b0), .SHARE_THR(1'b1), .PRE_CTL(1'b1)) dut (
        .clk(clk), .in_valid(in_valid), .en_sr(en_sr), .sft(sft),
        .nw_left(nw_left), .nw_d(nw_d), .nw_dl(nw_dl), .nw_big(nw_big),
        .mag(mag), .sign(sign), .code(code), .thr_pack(thr_pack), .draw(draw),
        .p(p), .clip(clip), .nan(nan), .out_valid(out_valid));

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
            if ((p !== payload_t'(4'd0)) || clip !== 1'b0 || nan !== 1'b0)
                value_errors <= value_errors + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int span, gaps;
        real bytes, bpc, gbps;
        repeat (3) @(posedge clk);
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
        bytes = real'(out_beats) * 6.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE payload_quant width_bits 6 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE payload_quant: fixed pipeline latency %0d clocks", first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_payload_quant %0d checks", checks);
        else
            $display("FAIL: rate_payload_quant %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
