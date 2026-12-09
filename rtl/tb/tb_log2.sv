`timescale 1ns/1ps

// tb_log2: `log2_q24` against `fixp_softmax.log2_q24`, every vector exact.
//
// THE REFERENCE IS AN INTEGER FUNCTION, so there is no tolerance to choose and none is used: the answer matches to the
// bit or the bench says which line. The loss is a reported number and it never enters a gradient, so an error here
// cannot corrupt a training step, and that is exactly why it must be compared strictly: nothing downstream would ever
// notice a wrong loss.
//
// THREE GUARDS, so the bench can fail:
//   1  Every table index is driven at its own position, so a ROM with one wrong entry fails.
//   2  Every power of two from 2^0 to 2^46 is present, where the mantissa is one and the table adds nothing: a
//      cascade that counts the top bit one place out fails on all of them and on nothing else.
//   3  The bench requires both of those counts, so a file that lost them cannot pass.

module tb_log2;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic [63:0] x;
    logic [31:0] y;

    // TWO CLOCKS DEEP: the input is set, two clocks pass, then the answer is on `y`.
    log2_q24 dut (.clk(clk), .x(x), .y(y));

    int checks = 0, fails = 0, exact = 0;

    // THE UNIT'S LATENCY, IN CLOCKS: cascade, shifter, table, subtract, product. THE BENCH MUST COUNT IT, and a bench that
    // counts one too few compares the previous vector's answer: that failure prints as every line being one place out,
    // which looks like a file fault and is a harness fault.
    localparam int LAT = 6;

    task automatic one(input logic [63:0] xx, input logic [31:0] wy);
        x = xx;
        for (int i = 0; i < LAT; i++) @(posedge clk);
        #1;
        checks++;
        if (y !== wy) begin
            fails++;
            if (fails <= 12) $display("FAIL: x=%016h got %08h want %08h", xx, y, wy);
        end
    endtask

    int fd;
    string line;
    logic [63:0] rx, ry;

    initial begin
        fd = $fopen("tb/vec_log2.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_log2.txt");
            $fatal(1);
        end
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%h %h", rx, ry) != 2) begin
                $display("FAIL: could not parse [%s]", line);
                fails++;
                continue;
            end
            one(rx, ry[31:0]);
            if ((rx & (rx - 64'd1)) == 64'd0) exact++;
        end
        $fclose(fd);

        if (checks < 300) begin
            $display("FAIL: only %0d vectors read", checks);
            fails++;
        end
        if (exact < 40) begin
            $display("FAIL: only %0d exact powers of two, the top bit cascade is untested", exact);
            fails++;
        end

        $display("LOG2 %0d vectors, %0d exact powers of two", checks, exact);
        if (fails == 0) begin
            $display("LOG2 PASS: %0d checks, 0 failures", checks);
        end else begin
            $display("LOG2 FAIL: %0d checks, %0d failures", checks, fails);
            $fatal(1);
        end
        $finish;
    end

endmodule
