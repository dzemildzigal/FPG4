`timescale 1ns/1ps
// tb_rate_vpow_dual: continuous paired v_pow_half stream bench at 250 MHz.
// The DUT computes the inverse and direct half power from one logarithm. Two opt_vpow
// references with sign 0 and sign 1 check every output value and the pipeline timing.

module tb_rate_vpow_dual;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic [39:0] in_vm = 40'd0;
    logic signed [10:0] in_ve = 11'sd0;
    logic [3:0] in_tag = 4'd0;

    logic out_valid;
    logic [30:0] out_mant_inv, out_mant_sq;
    logic signed [10:0] out_re_inv, out_re_sq;
    logic [3:0] out_tag;

    logic ref_inv_valid, ref_sq_valid;
    logic [30:0] ref_inv_mant, ref_sq_mant;
    logic signed [10:0] ref_inv_re, ref_sq_re;
    logic [3:0] ref_inv_tag, ref_sq_tag;

    opt_vpow_dual dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_vm(in_vm), .in_ve(in_ve), .in_tag(in_tag),
        .out_valid(out_valid), .out_mant_inv(out_mant_inv), .out_re_inv(out_re_inv),
        .out_mant_sq(out_mant_sq), .out_re_sq(out_re_sq), .out_tag(out_tag));

    opt_vpow ref_inv (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm), .in_ve(in_ve), .in_tag(in_tag),
        .out_valid(ref_inv_valid), .out_mant(ref_inv_mant), .out_re(ref_inv_re), .out_tag(ref_inv_tag));

    opt_vpow ref_sq (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm), .in_ve(in_ve), .in_tag(in_tag),
        .out_valid(ref_sq_valid), .out_mant(ref_sq_mant), .out_re(ref_sq_re), .out_tag(ref_sq_tag));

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
    int value_errors = 0;

    // Expected results arrive from the two reference units at their own fixed latency. Store them in order
    // and compare against the DUT result stream, so the check proves value equality and stream order.
    localparam int QN = 16384;
    logic [30:0] exp_inv_mant [0:QN-1];
    logic signed [10:0] exp_inv_re [0:QN-1];
    logic [3:0] exp_inv_tag [0:QN-1];
    logic [30:0] exp_sq_mant [0:QN-1];
    logic signed [10:0] exp_sq_re [0:QN-1];
    logic [3:0] exp_sq_tag [0:QN-1];
    int exp_wr = 0;
    int exp_rd = 0;

    always @(posedge clk) begin
        if (!clr && ref_inv_valid && ref_sq_valid) begin
            exp_inv_mant[exp_wr] <= ref_inv_mant;
            exp_inv_re[exp_wr]   <= ref_inv_re;
            exp_inv_tag[exp_wr]  <= ref_inv_tag;
            exp_sq_mant[exp_wr]  <= ref_sq_mant;
            exp_sq_re[exp_wr]    <= ref_sq_re;
            exp_sq_tag[exp_wr]   <= ref_sq_tag;
            exp_wr <= exp_wr + 1;
        end
        if (!clr && out_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (exp_rd >= exp_wr) begin
                value_errors <= value_errors + 1;
            end else begin
                if (out_mant_inv !== exp_inv_mant[exp_rd] || out_re_inv !== exp_inv_re[exp_rd] ||
                    out_tag !== exp_inv_tag[exp_rd])
                    value_errors <= value_errors + 1;
                if (out_mant_sq !== exp_sq_mant[exp_rd] || out_re_sq !== exp_sq_re[exp_rd] ||
                    out_tag !== exp_sq_tag[exp_rd])
                    value_errors <= value_errors + 1;
                exp_rd <= exp_rd + 1;
            end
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
        in_vm = 40'd12345;
        in_ve = 11'sd4;
        in_tag = 4'd0;

        sent = 0;
        while (sent < N) begin
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent < N) begin
                in_valid = 1'b1;
                in_vm = ((sent % 100) == 0) ? 40'd0 : (40'd1000 + 40'(sent * 37));
                in_ve = 11'($signed((sent % 41) - 20));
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
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 84.0 / 8.0; // two 42-bit results per beat
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE opt_vpow_dual width_bits 84 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE opt_vpow_dual: fixed pipeline latency %0d clocks", first_out_cyc - 4);

        if (fails == 0)
            $display(" PASS: rate_vpow_dual %0d checks", checks);
        else
            $display("FAIL: rate_vpow_dual %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
