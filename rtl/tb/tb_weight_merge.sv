`timescale 1ns/1ps
module tb_weight_merge;
    localparam int PORTS = 3;
    localparam int GB = 9;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] total_groups = 32'd0;
    logic in_valid[PORTS], in_ready[PORTS];
    logic [63:0] in_data[PORTS];
    logic out_valid, out_ready = 1'b1, out_last;
    logic [63:0] out_data;
    logic busy, done;
    logic [31:0] groups_done, beats_done;

    weight_merge #(.PORTS(PORTS), .GROUP_BEATS(GB), .DEPTH(16)) dut (
        .clk(clk), .clr(clr), .start(start), .total_groups(total_groups),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data), .out_last(out_last),
        .busy(busy), .done(done), .groups_done(groups_done), .beats_done(beats_done));

    // Expected: global beat index b -> group g=b/GB, beat j=b%GB, port p=g%PORTS, group number within port q=g/PORTS.
    // Data pattern encodes g and j: {32'(g), 32'(j)}.
    int checks = 0, fails = 0;
    int got_beats = 0;
    logic checking = 1'b0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    always @(posedge clk) begin
        if (checking && out_valid && out_ready) begin
            int b, g, j;
            logic [63:0] w;
            b = got_beats;
            g = b / GB;
            j = b % GB;
            w = {32'(g), 32'(j)};
            if (out_data !== w) begin
                fails++; checks++;
                $display("FAIL: beat %0d got %016h want %016h", b, out_data, w);
            end
            if (out_last !== (b + 1 == 10 * GB)) begin
                fails++; checks++;
                $display("FAIL: last %b at beat %0d", out_last, b);
            end
            got_beats <= got_beats + 1;
        end
    end

    // One producer per port, sending group q = its q-th group with data {32'(g = q*PORTS + p), 32'(j)}.
    task automatic producer(input int p, input int ngroups);
        int q, j;
        begin
            q = 0;
            while (q < ngroups) begin
                for (j = 0; j < GB; j++) begin
                    @(negedge clk);
                    in_valid[p] = 1'b1;
                    in_data[p] = {32'(q * PORTS + p), 32'(j)};
                    @(posedge clk);
                    while (!in_ready[p]) @(posedge clk);
                end
                q++;
            end
            @(negedge clk); in_valid[p] = 1'b0;
        end
    endtask

    initial begin
        for (int p = 0; p < PORTS; p++) begin in_valid[p] = 1'b0; in_data[p] = '0; end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        got_beats = 0;
        checking = 1'b1;
        @(negedge clk); total_groups = 32'd10; start = 1'b1;
        @(negedge clk); start = 1'b0;

        // 10 groups split 4,3,3 across the three ports.
        fork
            producer(0, 4);
            producer(1, 3);
            producer(2, 3);
            begin
                repeat (200) @(posedge clk);
            end
        join_any
        // Wait for merge done.
        while (!done) @(posedge clk);
        @(negedge clk); checking = 1'b0;
        chk(got_beats == 10 * GB, $sformatf("got %0d beats", got_beats));
        chk(groups_done == 32'd10, $sformatf("groups %0d", groups_done));
        chk(beats_done == 32'(10 * GB), $sformatf("beats %0d", beats_done));

        if (fails == 0) $display(" PASS: weight_merge %0d checks", checks);
        else $display("FAIL: weight_merge %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
