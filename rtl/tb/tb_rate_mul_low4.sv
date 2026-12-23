`timescale 1ns/1ps
// tb_rate_mul_low4: continuous narrow-operand stream bench for opt_mul_low4 at 250 MHz.
// One signed 64x64 low-64 multiply enters every clock. Both operands stay inside one
// 16-bit limb so the shared unit accepts one request per clock. Every response matches
// the exact product and tag.

module tb_rate_mul_low4;
    localparam int BEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic req_valid = 1'b0;
    logic req_ready;
    logic signed [63:0] req_a = 64'sd0, req_b = 64'sd0;
    logic [3:0] req_tag = 4'd0;
    logic [31:0] req_md = 32'd0;
    logic rsp_valid;
    logic signed [63:0] rsp_p;
    logic [3:0] rsp_tag;
    logic [31:0] rsp_md;

    opt_mul_low4 dut (
        .clk(clk), .clr(clr),
        .req_valid(req_valid), .req_ready(req_ready),
        .req_a(req_a), .req_b(req_b), .req_tag(req_tag), .req_md(req_md),
        .rsp_valid(rsp_valid), .rsp_p(rsp_p), .rsp_tag(rsp_tag), .rsp_md(rsp_md));

    logic signed [63:0] exp_p [0:BEATS-1];
    logic [3:0] exp_tag [0:BEATS-1];
    logic [31:0] exp_md [0:BEATS-1];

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
    int stall_cycles = 0;

    always @(posedge clk) begin
        if (!clr) begin
            if (req_valid && req_ready) begin
                if (first_in_cyc < 0) first_in_cyc <= cyc;
                in_beats <= in_beats + 1;
            end else if (req_valid && !req_ready) begin
                stall_cycles <= stall_cycles + 1;
            end
            if (rsp_valid) begin
                if (first_out_cyc < 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                if ((rsp_p !== exp_p[out_beats]) ||
                    (rsp_tag !== exp_tag[out_beats]) ||
                    (rsp_md !== exp_md[out_beats]))
                    value_errors <= value_errors + 1;
                out_beats <= out_beats + 1;
            end
        end
    end

    initial begin
        int sent, span, gaps, w;
        real bytes, bpc, gbps;
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        sent = 0;
        @(negedge clk);
        req_valid = 1'b1;
        while (sent < BEATS) begin
            logic signed [63:0] aa, bb;
            aa = 64'($signed((sent % 4001) - 2000));
            bb = 64'($signed(((sent * 7) % 2001) - 1000));
            req_a = aa;
            req_b = bb;
            req_tag = 4'(sent & 15);
            req_md = 32'(sent);
            exp_p[sent] = aa * bb;
            exp_tag[sent] = 4'(sent & 15);
            exp_md[sent] = 32'(sent);
            @(posedge clk);
            if (req_ready) sent++;
            @(negedge clk);
            if (sent == BEATS) req_valid = 1'b0;
        end

        w = 0;
        while ((out_beats < BEATS) && (w < 2000)) begin
            @(posedge clk);
            w++;
        end

        chk(in_beats == BEATS, $sformatf("input beats %0d want %0d", in_beats, BEATS));
        chk(out_beats == BEATS, $sformatf("output beats %0d want %0d", out_beats, BEATS));
        chk(stall_cycles == 0, $sformatf("input stall cycles %0d", stall_cycles));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 100.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE opt_mul_low4 width_bits 100 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
                 out_beats, span, gaps, bpc, gbps, stall_cycles);
        $display("NOTE opt_mul_low4: fixed pipeline latency %0d clocks", first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_mul_low4 %0d checks", checks);
        else
            $display("FAIL: rate_mul_low4 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
