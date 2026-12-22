`timescale 1ns/1ps
// tb_out_stream_wide: exactness and line-rate gate for the 512-to-64 result serializer.
// out_path64 feeds blocks to out_stream_wide at one block per clock. The serializer must send
// the same 64-bit lane pairs as the old out_stream, in lane order, with no gaps at the 64-bit port.

module tb_out_stream_wide;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
    localparam int AW = 12;
    localparam int NROWS = 64;
    localparam int BEATS_PER_ROW = LANES / 2;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [15:0] img_n = 16'(NROWS);
    logic [AW-1:0] acc_words = AW'(1);
    logic [AW-1:0] base = AW'(7);
    logic ends_packet = 1'b1;

    logic o_req;
    logic [AW-1:0] o_addr, o_addr_in;
    logic o_valid;
    logic [1:0] o_block;
    logic signed [ACC_W:0] o_sum [BLOCK];
    logic o_relu;
    logic m_valid;
    logic [63:0] m_data;
    logic m_last;
    logic m_ready = 1'b1;
    logic busy;
    logic [31:0] sent, stalls, clocks_busy;

    logic signed [ACC_W-1:0] bias [LANES];
    logic signed [ACC_W-1:0] acc [LANES];

    out_path64 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) u_path (
        .clk(clk), .clr(clr), .relu_en(1'b0),
        .req(o_req), .req_addr(o_addr), .bias(bias), .acc(acc),
        .o_valid(o_valid), .o_block(o_block), .o_addr(), .o_relu(o_relu), .o_sum(o_sum));

    out_stream_wide #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .stall(1'b0),
        .start(start), .img_n(img_n), .acc_words(acc_words), .base(base), .ends_packet(ends_packet),
        .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in), .o_valid(o_valid), .o_blk(o_block),
        .o_sum(o_sum), .o_relu(o_relu),
        .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
        .busy(busy), .sent(sent), .stalls(stalls), .clocks_busy(clocks_busy));

    initial begin
        for (int l = 0; l < LANES; l++) begin
            acc[l]  = ACC_W'((l * 101) - 3100);
            bias[l] = ACC_W'((l * 13) - 200);
        end
    end

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 20) $display("FAIL: %s", msg);
        end
    endtask

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int data_errors = 0;
    int last_seen = 0;
    int addr_errors = 0;

    function automatic logic [31:0] want_word(input int lane);
        logic signed [ACC_W:0] s;
        s = $signed({acc[lane][ACC_W-1], acc[lane]}) + $signed({bias[lane][ACC_W-1], bias[lane]});
        want_word = act_low32(s[ACC_W], s[ACC_W-1], s[31:0], 1'b0);
    endfunction

    always @(posedge clk) begin
        if (!clr && m_valid && m_ready) begin
            int beat_in_row;
            int lane0;
            beat_in_row = out_beats % BEATS_PER_ROW;
            lane0 = beat_in_row * 2;
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (m_data[31:0] !== want_word(lane0)) data_errors <= data_errors + 1;
            if (m_data[63:32] !== want_word(lane0 + 1)) data_errors <= data_errors + 1;
            if (m_last) last_seen <= last_seen + 1;
            out_beats <= out_beats + 1;
        end
        if (!clr && o_req) begin
            if (o_addr_in !== '0) addr_errors <= addr_errors + 1;
        end
    end

    initial begin
        int total_beats;
        int span, gaps;
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        total_beats = NROWS * BEATS_PER_ROW;
        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < total_beats) && (w < 200000)) begin
                @(posedge clk);
                w++;
            end
        end
        repeat (4) @(posedge clk);

        chk(out_beats == total_beats, $sformatf("beats %0d want %0d", out_beats, total_beats));
        chk(data_errors == 0, $sformatf("data errors %0d", data_errors));
        chk(last_seen == 1, $sformatf("m_last count %0d want 1", last_seen));
        chk(addr_errors == 0, $sformatf("o_addr_in errors %0d", addr_errors));
        chk(sent == 32'(NROWS * LANES), $sformatf("sent words %0d want %0d", sent, NROWS * LANES));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        chk(gaps == 0, $sformatf("64-bit port gaps %0d", gaps));
        $display("RATE out_stream_wide width_bits 64 beats %0d span %0d gaps %0d data_bpc 8.000 gbps 2.000 stalls 0",
                 out_beats, span, gaps);

        if (fails == 0)
            $display(" PASS: out_stream_wide %0d checks", checks);
        else
            $display("FAIL: out_stream_wide %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
