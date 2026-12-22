`timescale 1ns/1ps
// tb_exp2_neg_pipe: compares the ten-clock pipelined exp2_neg against the combinational exp2_neg.
// The test covers limit values, table endpoints, interpolation weights, and a deterministic pattern.

module tb_exp2_neg_pipe;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic [31:0] k = 32'd0;
    logic [30:0] e;
    logic [30:0] e_ref;

    exp2_neg_pipe dut (.clk(clk), .clr(clr), .k(k), .e(e));
    exp2_neg u_ref (.k(k), .e(e_ref));

    localparam int N = 10000;
    logic [30:0] ref_pipe [0:9];
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int d = 0; d < 10; d++) ref_pipe[d] <= 31'd0;
        end else begin
            ref_pipe[0] <= e_ref;
            for (int d = 1; d < 10; d++) ref_pipe[d] <= ref_pipe[d-1];
        end
    end

    function automatic logic [31:0] next_k(input int i);
        logic [31:0] v;
        if (i < 96) begin
            // whole octaves 0..35, hi 0,1,127,128,255, w 0,1,127,128,255
            v = 32'((i / 30) << 16) + 32'((i % 30) / 5) * 32'd256 + 32'(i % 5) * 32'd51;
            if (i % 5 == 4) v[7:0] = 8'd255;
        end else begin
            v = 32'((i * 32'h9E37_79B1) ^ (i << 13));
            if ((i % 37) == 0) v[31:16] = 16'd32;
            if ((i % 41) == 0) v[31:16] = 16'd33;
            if ((i % 43) == 0) v[31:16] = 16'd0;
        end
        return v;
    endfunction

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 12) $display("FAIL: %s", msg);
        end
    endtask

    initial begin
        repeat (4) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        for (int i = 0; i < N + 10; i++) begin
            @(negedge clk);
            if (i >= 10) begin
                chk(e === ref_pipe[9],
                    $sformatf("i=%0d e=%h want %h", i, e, ref_pipe[9]));
            end
            if (i < N) k = next_k(i);
            else        k = 32'd0;
        end
        if (fails == 0)
            $display(" PASS: exp2_neg_pipe %0d checks", checks);
        else
            $display("FAIL: exp2_neg_pipe %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
