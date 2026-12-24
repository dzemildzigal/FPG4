`timescale 1ns/1ps

// tb_rate_softmax_row_stream: continuous one-row-per-clock rate check at 250 MHz.

module tb_rate_softmax_row_stream;

    localparam int N  = 10;
    localparam int ZW = 48;
    localparam int Q  = 30;
    localparam int NB = 10000;
    localparam logic [Q:0] PEQ = 31'd107374182;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_ready;
    logic signed [ZW-1:0] z[N];
    logic [7:0] target, frac, batch_shift;
    logic [N-1:0] valid = {N{1'b1}};
    logic out_valid;
    logic [Q:0] p[N];
    logic signed [Q+1:0] dz[N];
    logic dead, tiny_true;
    logic [31:0] loss_q24;
    logic [63:0] loss_sum;
    logic [31:0] rows, dead_rows, tiny_rows;

    softmax_row_stream #(.N(N), .ZW(ZW), .Q(Q)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .in_ready(in_ready),
        .z(z), .target(target), .frac(frac), .batch_shift(batch_shift), .valid(valid),
        .out_valid(out_valid), .p(p), .dz(dz), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum), .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));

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
    int seq_errors = 0;

    always @(posedge clk) begin
        if (!clr && in_valid && in_ready) begin
            if (first_in_cyc < 0) first_in_cyc <= cyc;
            in_beats <= in_beats + 1;
        end
        if (!clr && out_valid) begin
            int tgt_o;
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            tgt_o = out_beats & 1;
            for (int i = 0; i < N; i++) begin
                checks++;
                if (p[i] !== PEQ) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: p[%0d] beat %0d got %08h want %08h", i, out_beats, p[i], PEQ);
                end
                checks++;
                if (i == tgt_o) begin
                    if (dz[i] !== -32'sd966367642) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: dz[%0d] beat %0d got %08h want -966367642", i, out_beats, dz[i]);
                    end
                end else begin
                    if (dz[i] !== 32'sd107374182) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: dz[%0d] beat %0d got %08h want 107374182", i, out_beats, dz[i]);
                    end
                end
            end
            if (dead !== 1'b0 || tiny_true !== 1'b0) seq_errors <= seq_errors + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent;
        int span, gaps;
        real bytes, bpc, gbps;
        for (int i = 0; i < N; i++) z[i] = '0;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        frac = 8'd16;
        batch_shift = 8'd0;

        sent = 0;
        while (sent < NB) begin
            target = 8'(sent & 1);
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent >= NB) in_valid = 1'b0;
        end

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < NB) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(in_beats == NB, $sformatf("input beats %0d want %0d", in_beats, NB));
        chk(out_beats == NB, $sformatf("output beats %0d want %0d", out_beats, NB));
        chk(seq_errors == 0, $sformatf("dead/tiny errors %0d", seq_errors));
        chk((first_out_cyc - first_in_cyc) == 62, $sformatf("latency %0d want 62", first_out_cyc - first_in_cyc));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * (real'(N * (Q + 1) + N * (Q + 2) + 32) / 8.0);
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE softmax_row_stream width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 N * (Q + 1) + N * (Q + 2) + 32, out_beats, span, gaps, bpc, gbps);
        $display("NOTE softmax_row_stream: input bits %0d (%0.3f GB/s), output bits %0d, fixed latency %0d clocks",
                 N * ZW, real'(N * ZW) / 8.0 * 0.25, N * (Q + 1) + N * (Q + 2) + 32,
                 first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_softmax_row_stream %0d checks", checks);
        else
            $display("FAIL: rate_softmax_row_stream %0d failures of %0d", fails, checks);
        $finish;
    end

endmodule
