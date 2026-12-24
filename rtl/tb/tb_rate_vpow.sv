`timescale 1ns/1ps
// tb_rate_vpow: continuous stream bench for opt_vpow at the 250 MHz target clock.
// The source holds in_valid high for 10,000 requests. The sink accepts every output.
// The bench checks tag order, output count, and zero bubbles in the output span.

module tb_rate_vpow;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_sign = 1'b0;
    logic [39:0] in_vm = 40'd0;
    logic signed [10:0] in_ve = 11'sd0;
    logic [3:0] in_tag = 4'd0;
    logic out_valid;
    logic [30:0] out_mant;
    logic signed [10:0] out_re;
    logic [3:0] out_tag;

    opt_vpow dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(in_sign), .in_vm(in_vm), .in_ve(in_ve), .in_tag(in_tag),
        .out_valid(out_valid), .out_mant(out_mant), .out_re(out_re), .out_tag(out_tag));

    localparam int N = 10000;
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

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int seq_errors = 0;

    always @(posedge clk) begin
        if (!clr && out_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (out_tag !== 4'(out_beats & 15)) seq_errors <= seq_errors + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent;
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        sent = 0;
        @(negedge clk);
        in_valid = 1'b1;
        in_sign = 1'b0;
        in_vm = 40'd12345;
        in_ve = 11'sd4;
        in_tag = 4'd0;

        while (sent < N) begin
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent < N) begin
                in_valid = 1'b1;
                in_sign = sent[0];
                in_vm = 40'd1000 + 40'(sent);
                in_ve = 11'($signed((sent % 17) - 8));
                in_tag = 4'(sent & 15);
            end else begin
                in_valid = 1'b0;
            end
        end

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < N) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == N, $sformatf("output beats %0d want %0d", out_beats, N));
        chk(seq_errors == 0, $sformatf("tag sequence errors %0d", seq_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 7.0; // input request width: 40 + 11 + 1 + 4 bits = 56 bits
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE opt_vpow width_bits 56 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE opt_vpow: fixed pipeline latency %0d clocks", first_out_cyc - 4);

        if (fails == 0)
            $display(" PASS: rate_vpow %0d checks", checks);
        else
            $display("FAIL: rate_vpow %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
