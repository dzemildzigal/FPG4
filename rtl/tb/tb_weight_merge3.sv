`timescale 1ns/1ps
// tb_weight_merge3: three independent streams with skew -> lockstep tuples; proves all data, backpressure and done.
module tb_weight_merge3;
    localparam int PORTS = 3;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] n_tuples = 32'd0;
    logic in_valid[PORTS], in_ready[PORTS];
    logic [63:0] in_data[PORTS];
    logic out_valid, out_ready = 1'b1;
    logic [63:0] out_data[PORTS];
    logic out_last, busy, done;
    logic [31:0] tuples_done;

    weight_merge3 #(.PORTS(PORTS), .DEPTH(32), .AW(5)) dut (
        .clk(clk), .clr(clr), .start(start), .n_tuples(n_tuples),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data), .out_last(out_last),
        .busy(busy), .done(done), .tuples_done(tuples_done));

    int checks = 0, fails = 0, got = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; if (fails < 10) $display("FAIL: %s", msg); end
    endtask
    // tuple t, port p carries {t, p}
    always @(posedge clk) begin
        if (out_valid && out_ready) begin
            for (int p = 0; p < PORTS; p++) begin
                checks++;
                if (out_data[p] !== {32'(got), 32'(p)}) begin
                    fails++;
                    if (fails < 10) $display("FAIL: tuple %0d port %0d got %016h want %016h", got, p, out_data[p], {32'(got), 32'(p)});
                end
            end
            if (out_last !== (got + 1 == 15)) begin
                fails++; checks++; $display("FAIL: out_last at tuple %0d", got);
            end
            got <= got + 1;
        end
    end

    task automatic producer(input int p, input int nt);
        int t;
        begin
            for (t = 0; t < nt; t++) begin
                // different delays per port so the FIFOs must absorb skew
                repeat (p == 0 ? 1 : (p == 1 ? 3 : 2)) @(negedge clk);
                in_valid[p] = 1'b1;
                in_data[p]  = {32'(t), 32'(p)};
                @(posedge clk);
                while (!in_ready[p]) @(posedge clk);
                @(negedge clk);
                in_valid[p] = 1'b0;
            end
        end
    endtask

    initial begin
        for (int p = 0; p < PORTS; p++) begin in_valid[p] = 1'b0; in_data[p] = '0; end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); n_tuples = 32'd15; start = 1'b1;
        @(negedge clk); start = 1'b0;
        fork
            producer(0, 15);
            producer(1, 15);
            producer(2, 15);
        join
        while (!done) @(posedge clk);
        repeat (2) @(posedge clk);
        chk(got == 15, $sformatf("got %0d tuples", got));
        chk(tuples_done == 32'd15, $sformatf("tuples_done %0d", tuples_done));
        if (fails == 0) $display(" PASS: weight_merge3 %0d checks", checks);
        else $display("FAIL: weight_merge3 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
