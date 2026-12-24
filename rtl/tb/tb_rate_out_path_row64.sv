`timescale 1ns/1ps
// tb_rate_out_path_row64: continuous row read-out at 250 MHz.
// One full 64-lane row request every clock, all four blocks in parallel. The bench
// checks every sum on every clock, zero gaps in the output span, and fixed latency.

module tb_rate_out_path_row64;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int AW    = 8;
    localparam int N     = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;
    logic relu_en = 1'b0;
    logic req = 1'b0;
    logic [AW-1:0] req_addr = '0;
    logic signed [ACC_W-1:0] bias[LANES];
    logic signed [ACC_W-1:0] acc[LANES];
    logic o_valid;
    logic [AW-1:0] o_addr;
    logic o_relu;
    logic signed [ACC_W:0] o_sum[LANES];

    out_path_row64 #(.AW(AW), .LANES(LANES)) dut (
        .clk(clk), .clr(clr), .relu_en(relu_en), .req(req), .req_addr(req_addr),
        .bias(bias), .acc(acc), .o_valid(o_valid), .o_addr(o_addr), .o_relu(o_relu), .o_sum(o_sum));

    logic signed [ACC_W:0] exp_sum[LANES];
    always_comb begin
        for (int l = 0; l < LANES; l++)
            exp_sum[l] = {acc[l][ACC_W-1], acc[l]} + {bias[l][ACC_W-1], bias[l]};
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

    always @(posedge clk) begin
        if (!clr && o_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int span, gaps;
        real bytes, bpc, gbps;
        for (int l = 0; l < LANES; l++) begin
            acc[l]  = '0;
            bias[l] = '0;
        end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);

        for (int i = 0; i < N; i++) begin
            req = 1'b1;
            req_addr = AW'(i);
            relu_en = 1'(i & 1);
            for (int l = 0; l < LANES; l++) begin
                acc[l]  = ACC_W'((i * 17 + l * 31) - 5000);
                bias[l] = ACC_W'((i * 7 - l * 13) + 100);
            end
            @(negedge clk);
            checks++;
            if (o_valid !== 1'b1) begin
                fails++;
                if (fails <= 12) $display("FAIL: beat %0d gave no valid", i);
            end
            chk(o_addr === AW'(i), $sformatf("beat %0d address %0d", i, o_addr));
            chk(o_relu === 1'(i & 1), $sformatf("beat %0d relu %b", i, o_relu));
            for (int l = 0; l < LANES; l++) begin
                checks++;
                if (o_sum[l] !== exp_sum[l]) begin
                    fails++;
                    if (fails <= 12)
                        $display("FAIL: beat %0d lane %0d got %0d want %0d",
                                 i, l, longint'(o_sum[l]), longint'(exp_sum[l]));
                end
            end
        end

        req = 1'b0;
        @(negedge clk);
        chk(o_valid === 1'b0, "valid did not clear after the last request");
        @(negedge clk);

        chk(out_beats == N, $sformatf("output beats %0d want %0d", out_beats, N));
        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        chk(gaps == 0, $sformatf("output gaps %0d", gaps));

        bytes = real'(out_beats) * real'(LANES * (ACC_W + 1)) / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE out_path_row64 width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 LANES * (ACC_W + 1), out_beats, span, gaps, bpc, gbps);
        $display("NOTE out_path_row64: fixed pipeline latency 1 clock");

        if (fails == 0)
            $display(" PASS: rate_out_path_row64 %0d checks", checks);
        else
            $display("FAIL: rate_out_path_row64 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
