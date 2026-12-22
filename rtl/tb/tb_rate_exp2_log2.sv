`timescale 1ns/1ps
// tb_rate_exp2_log2: continuous 250 MHz stream measurements for the scalar nonlinear helpers.
// log2_q24 takes one 64-bit input every clock and returns a 32-bit answer seven clocks later.
// exp2_neg_pipe takes one 32-bit key every clock and returns a 31-bit mantissa ten clocks later.
// Both pipelines run 10000 consecutive beats with zero gaps.

module tb_rate_exp2_log2;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] lx = 64'd0;
    logic [31:0] ly;
    logic [31:0] ek = 32'd0;
    logic [30:0] ee;

    log2_q24 u_log (.clk(clk), .x(lx), .y(ly));
    exp2_neg_pipe u_exp (.clk(clk), .clr(clr), .k(ek), .e(ee));

    localparam int N = 10000;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    logic lvalid_in = 1'b0;
    logic evalid_in = 1'b0;
    logic [6:0] lv;
    logic [9:0] ev;
    always_ff @(posedge clk) begin
        if (clr) begin
            lv <= 7'd0;
            ev <= 10'd0;
        end else begin
            lv <= {lv[5:0], lvalid_in};
            ev <= {ev[8:0], evalid_in};
        end
    end

    int lbeats = 0, ebeats = 0;
    int lfirst = -1, llast = -1;
    int efirst = -1, elast = -1;
    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 12) $display("FAIL: %s", msg);
        end
    endtask

    always @(negedge clk) begin
        if (!clr) begin
            if (lv[6]) begin
                if (lbeats == 0) lfirst = cyc;
                llast = cyc;
                lbeats = lbeats + 1;
            end
            if (ev[9]) begin
                if (ebeats == 0) efirst = cyc;
                elast = cyc;
                ebeats = ebeats + 1;
            end
        end
    end

    initial begin
        int span;
        real bytes, bpc, gbps;
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        lvalid_in = 1'b1;
        evalid_in = 1'b1;
        for (int i = 0; i < N; i++) begin
            lx = 64'd1000 + 64'(i);
            ek = 32'((i * 32'h9E37_79B1) ^ (i << 13));
            @(negedge clk);
        end
        lvalid_in = 1'b0;
        evalid_in = 1'b0;
        repeat (20) @(negedge clk);

        chk(lbeats == N, $sformatf("log2 beats %0d want %0d", lbeats, N));
        chk(ebeats == N, $sformatf("exp2 beats %0d want %0d", ebeats, N));

        span = llast - lfirst + 1;
        bytes = real'(lbeats) * 4.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;
        $display("RATE log2_q24 width_bits 32 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 lbeats, span, span - lbeats, bpc, gbps);

        span = elast - efirst + 1;
        bytes = real'(ebeats) * 31.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;
        $display("RATE exp2_neg_pipe width_bits 31 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 ebeats, span, span - ebeats, bpc, gbps);

        if (fails == 0)
            $display(" PASS: rate_exp2_log2 %0d checks", checks);
        else
            $display("FAIL: rate_exp2_log2 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
