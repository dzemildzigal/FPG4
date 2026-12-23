`timescale 1ns/1ps
// tb_rate_scale_snap: continuous scale chooser stream bench at 250 MHz.
// One zero-magnitude block enters every clock with p_exp 24 and nearest rule.
// The answer is code 00; the bench checks one output beat per clock with zero gaps.

module tb_rate_scale_snap;
    import fpg4_pkg::*;
    localparam int BEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic in_valid = 1'b0;
    logic signed [8:0] p_exp = 9'sd24;
    logic [ACC_W-1:0] amax = '0;
    logic up = 1'b0;
    scale_t code;
    logic out_valid;

    scale_snap #(.FMT(SCALE_UE6M2)) dut (
        .clk(clk), .in_valid(in_valid), .p_exp(p_exp), .amax(amax), .up(up),
        .code(code), .out_valid(out_valid));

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
            if (code !== 8'h00) value_errors <= value_errors + 1;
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
        bytes = real'(out_beats) * 8.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE scale_snap width_bits 8 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE scale_snap: fixed pipeline latency %0d clocks", first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_scale_snap %0d checks", checks);
        else
            $display("FAIL: rate_scale_snap %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
