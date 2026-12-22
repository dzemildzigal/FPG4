`timescale 1ns/1ps
// tb_rate_out_stream: continuous output stream bench for out_stream at 250 MHz.
// Fake block source answers each request with four 16-lane blocks, one per clock.
// The sink accepts every 64-bit stream beat. The bench checks beat count, last flag, and data-span rate.

module tb_rate_out_stream;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int AW = 12;
    localparam int NROWS = 256;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic stall = 1'b0;
    logic start = 1'b0;
    logic [15:0] img_n = 16'(NROWS);
    logic [AW-1:0] acc_words = AW'(1);
    logic [AW-1:0] base = '0;
    logic ends_packet = 1'b1;
    logic o_req;
    logic [AW-1:0] o_addr, o_addr_in;
    logic o_valid = 1'b0;
    logic [1:0] o_blk = 2'd0;
    logic signed [ACC_W:0] o_sum [LANES];
    logic o_relu = 1'b0;
    logic ser_valid = 1'b0;
    logic [7:0] ser_idx = 8'd0;
    logic signed [ACC_W-1:0] ser_data [4];
    logic m_valid;
    logic [63:0] m_data;
    logic m_last;
    logic m_ready = 1'b1;
    logic busy;
    logic [31:0] sent, stalls, clocks_busy;

    out_stream #(.AW(AW), .LANES(LANES)) dut (
        .clk(clk), .clr(clr), .stall(stall),
        .start(start), .img_n(img_n), .acc_words(acc_words), .base(base), .ends_packet(ends_packet),
        .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in), .o_valid(o_valid), .o_blk(o_blk),
        .o_sum(o_sum), .o_relu(o_relu), .ser_valid(ser_valid), .ser_idx(ser_idx), .ser_data(ser_data),
        .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
        .busy(busy), .sent(sent), .stalls(stalls), .clocks_busy(clocks_busy));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    initial begin
        for (int l = 0; l < LANES; l++) o_sum[l] = '0;
        for (int l = 0; l < 4; l++) ser_data[l] = '0;
    end

    // Fake block source: one request -> four consecutive block beats.
    int src_cnt = 0;
    always @(negedge clk) begin
        o_valid = 1'b0;
        if (!clr) begin
            if (src_cnt > 0) begin
                o_valid = 1'b1;
                o_blk = 2'(4 - src_cnt);
                for (int i = 0; i < LANES; i++) o_sum[i] = (ACC_W+1)'(i * 3 - 100);
                src_cnt = src_cnt - 1;
            end else if (o_req) begin
                src_cnt = 4;
            end
        end
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int last_seen = 0;

    always @(posedge clk) begin
        if (!clr && m_valid && m_ready) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (m_last) last_seen <= last_seen + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int span, gaps, total_beats;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        total_beats = NROWS * (LANES / 2);
        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < total_beats) && (w < 100000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == total_beats, $sformatf("output beats %0d want %0d", out_beats, total_beats));
        chk(last_seen == 1, $sformatf("m_last count %0d want 1", last_seen));
        chk(stalls == 0, $sformatf("internal stall count %0d", stalls));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 8.0; // 64-bit stream beat
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE out_stream width_bits 64 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
                 out_beats, span, gaps, bpc, gbps, stalls);
        $display("NOTE out_stream: rows %0d, busy clocks %0d, total sent %0d", NROWS, clocks_busy, sent);

        if (fails == 0)
            $display(" PASS: rate_out_stream %0d checks", checks);
        else
            $display("FAIL: rate_out_stream %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
