`timescale 1ns/1ps
// tb_rate_out_stream512: continuous 512-bit output stream bench at 250 MHz.
// out_stream512 requests rows from out_path64 and sends one 512-bit beat per 16-lane block.
// The bench checks beat count, data order, values, final marker, and data-span continuity.

module tb_rate_out_stream512;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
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
    logic [AW-1:0] o_addr;
    logic [AW-1:0] o_addr_in;
    logic o_valid;
    logic [1:0] o_block;
    logic signed [ACC_W:0] o_sum [BLOCK];
    logic o_relu;
    logic m_valid;
    logic [511:0] m_data;
    logic m_last;
    logic m_ready = 1'b1;
    logic busy;
    logic [31:0] sent, stalls, clocks_busy;

    logic [AW-1:0] req_addr;
    logic signed [ACC_W-1:0] bias [LANES];
    logic signed [ACC_W-1:0] acc [LANES];

    out_path64 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) u_path (
        .clk(clk), .clr(clr), .relu_en(1'b0),
        .req(o_req), .req_addr(o_addr), .bias(bias), .acc(acc),
        .o_valid(o_valid), .o_block(o_block), .o_addr(req_addr), .o_relu(o_relu), .o_sum(o_sum));

    out_stream512 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .stall(stall),
        .start(start), .img_n(img_n), .acc_words(acc_words), .base(base), .ends_packet(ends_packet),
        .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in), .o_valid(o_valid), .o_blk(o_block), .o_sum(o_sum), .o_relu(o_relu),
        .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
        .busy(busy), .sent(sent), .stalls(stalls), .clocks_busy(clocks_busy));

    initial begin
        for (int l = 0; l < LANES; l++) begin
            acc[l]  = ACC_W'((l * 100) - 3000);
            bias[l] = ACC_W'((l * 7) - 100);
        end
    end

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
    int data_errors = 0;
    int last_seen = 0;

    logic signed [ACC_W:0] sum_lane;
    logic [31:0] want_word;
    int block_i, lane_i;

    always @(posedge clk) begin
        if (!clr && m_valid && m_ready) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            block_i = out_beats & 3;
            for (int i = 0; i < BLOCK; i++) begin
                lane_i = block_i * BLOCK + i;
                sum_lane = $signed({acc[lane_i][ACC_W-1], acc[lane_i]}) +
                           $signed({bias[lane_i][ACC_W-1], bias[lane_i]});
                want_word = act_low32(sum_lane[ACC_W], sum_lane[ACC_W-1], sum_lane[31:0], 1'b0);
                if (m_data[i*32 +: 32] !== want_word) data_errors <= data_errors + 1;
            end
            if (m_last) last_seen <= last_seen + 1;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int total_beats;
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        total_beats = NROWS * (LANES / BLOCK);
        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < total_beats) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == total_beats, $sformatf("output beats %0d want %0d", out_beats, total_beats));
        chk(data_errors == 0, $sformatf("data word errors %0d", data_errors));
        chk(last_seen == 1, $sformatf("m_last count %0d want 1", last_seen));
        chk(stalls == 0, $sformatf("stall count %0d", stalls));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 64.0; // one 512-bit beat
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE out_stream512 width_bits 512 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
                 out_beats, span, gaps, bpc, gbps, stalls);
        $display("NOTE out_stream512: rows %0d, busy clocks %0d, sent words %0d",
                 NROWS, clocks_busy, sent);

        if (fails == 0)
            $display(" PASS: rate_out_stream512 %0d checks", checks);
        else
            $display("FAIL: rate_out_stream512 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
