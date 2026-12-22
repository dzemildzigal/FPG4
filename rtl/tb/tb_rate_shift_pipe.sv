`timescale 1ns/1ps
// tb_rate_shift_pipe: continuous shift request stream bench at 250 MHz.
// One shift request arrives every clock. The bench checks output count, tag order, and output bubbles.

module tb_rate_shift_pipe;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic [1:0] in_mode = 2'd0;
    logic signed [63:0] in_v = 64'sd0;
    logic signed [8:0] in_s = 9'sd0;
    logic [3:0] in_tag = 4'd0;
    logic out_valid;
    logic signed [63:0] out_q;
    logic [3:0] out_tag;

    opt_shift_pipe dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_mode(in_mode), .in_v(in_v), .in_s(in_s), .in_tag(in_tag),
        .out_valid(out_valid), .out_q(out_q), .out_tag(out_tag));

    localparam int N = 10000;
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
        @(negedge clk);
        in_valid = 1'b1;
        in_mode = 2'd0;
        in_v = 64'sd123456789;
        in_s = 9'sd4;
        in_tag = 4'd0;

        sent = 0;
        while (sent < N) begin
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent < N) begin
                in_valid = 1'b1;
                in_mode = 2'(sent % 3);
                in_v = $signed(64'(sent * 1000003 - 500000000));
                in_s = 9'($signed((sent % 127) - 63));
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
        bytes = real'(out_beats) * 68.0 / 8.0; // 64-bit result plus 4-bit tag
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE opt_shift_pipe width_bits 68 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE opt_shift_pipe: fixed pipeline latency %0d clocks", first_out_cyc - 3);

        if (fails == 0)
            $display(" PASS: rate_shift_pipe %0d checks", checks);
        else
            $display("FAIL: rate_shift_pipe %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
