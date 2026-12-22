`timescale 1ns/1ps
// tb_rate_out_path64: continuous block stream bench for out_path64 at 250 MHz.
// The source issues one row request every four clocks. The DUT produces one 16-lane block per clock.
// The sink accepts every block. The bench checks block order, address order, and sum values.

module tb_rate_out_path64;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
    localparam int AW = 8;
    localparam int NROWS = 256;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic relu_en = 1'b0;
    logic req = 1'b0;
    logic [AW-1:0] req_addr = '0;
    logic signed [ACC_W-1:0] bias [LANES];
    logic signed [ACC_W-1:0] acc [LANES];
    logic o_valid;
    logic [1:0] o_block;
    logic [AW-1:0] o_addr;
    logic o_relu;
    logic signed [ACC_W:0] o_sum [BLOCK];

    out_path64 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .relu_en(relu_en),
        .req(req), .req_addr(req_addr), .bias(bias), .acc(acc),
        .o_valid(o_valid), .o_block(o_block), .o_addr(o_addr), .o_relu(o_relu), .o_sum(o_sum));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    initial begin
        for (int l = 0; l < LANES; l++) begin
            acc[l]  = ACC_W'((l * 100) - 3000);
            bias[l] = ACC_W'((l * 7) - 100);
        end
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1, first_req_cyc = -1;
    int seq_errors = 0;
    int sum_errors = 0;

    always @(posedge clk) begin
        if (!clr && o_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (o_block !== 2'(out_beats & 3)) seq_errors <= seq_errors + 1;
            if (o_addr !== AW'(out_beats >> 2)) seq_errors <= seq_errors + 1;
            for (int i = 0; i < BLOCK; i++) begin
                if (o_sum[i] !== ($signed({{1{acc[(out_beats & 3) * BLOCK + i][ACC_W-1]}}, acc[(out_beats & 3) * BLOCK + i]}) +
                                   $signed({{1{bias[(out_beats & 3) * BLOCK + i][ACC_W-1]}}, bias[(out_beats & 3) * BLOCK + i]})))
                    sum_errors <= sum_errors + 1;
            end
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int p;
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        p = 0;
        while (p < NROWS) begin
            @(negedge clk);
            req = 1'b1;
            req_addr = AW'(p);
            if (p == 0) first_req_cyc = cyc;
            p++;
            @(negedge clk);
            req = 1'b0;
            repeat (2) @(negedge clk);
        end

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < NROWS * (LANES / BLOCK)) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == NROWS * (LANES / BLOCK),
            $sformatf("output beats %0d want %0d", out_beats, NROWS * (LANES / BLOCK)));
        chk(seq_errors == 0, $sformatf("sequence/address errors %0d", seq_errors));
        chk(sum_errors == 0, $sformatf("sum errors %0d", sum_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 16.0 * 49.0 / 8.0; // one 16-lane block of 49-bit sums
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE out_path64 width_bits 784 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE out_path64: one row every 4 clocks, fixed input-to-output latency %0d clocks",
                 first_out_cyc - first_req_cyc);

        if (fails == 0)
            $display(" PASS: rate_out_path64 %0d checks", checks);
        else
            $display("FAIL: rate_out_path64 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
