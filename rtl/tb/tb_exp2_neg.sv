`timescale 1ns/1ps

// tb_exp2_neg: the softmax exponential against `fixp_softmax.exp_neg`, the function the training ladder ran.
//
// THE REFERENCE IS THE PYTHON FUNCTION, not a float approximation. `python/tests/test_fixp_softmax.py` already
// compares that function with `math.exp2` inside a stated tolerance, so this bench inherits that check and adds the
// only thing it cannot do: the fabric's own arithmetic, bit for bit, in Q30.
//
// THREE GUARDS, so the bench can fail:
//   1  The vectors cover every table entry at its own index, so a ROM with one wrong entry fails.
//   2  The vectors cover both ends and the middle of the interpolation weight, so a shift that rounds instead of
//      truncating fails. That difference is one unit on some weights and zero on others, which is why a few weights
//      are not enough.
//   3  The bench counts how many vectors sit at zero and at the full scale, and requires both, so the limit and the
//      shift by zero cannot be dead paths.

module tb_exp2_neg;

    logic [31:0] k;
    logic [30:0] e;

    exp2_neg dut (.k(k), .e(e));

    int checks = 0;
    int fails  = 0;
    int zeros  = 0;
    int full   = 0;

    task automatic one(input logic [31:0] kk, input logic [30:0] want);
        checks++;
        if (e !== want) begin
            fails++;
            if (fails <= 12) $display("FAIL: k=%08h got %08h want %08h", kk, e, want);
        end
    endtask

    int fd;
    logic [31:0] rk;
    logic [31:0] re;

    initial begin
        fd = $fopen("tb/vec_exp2.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_exp2.txt");
            $fatal(1);
        end
        // TWO COMMENT LINES, read as lines. `$fscanf` with `%h` stops on the slash.
        begin
            string line;
            if ($fgets(line, fd) == 0) begin $display("FAIL: empty vector file"); $fatal(1); end
            if ($fgets(line, fd) == 0) begin $display("FAIL: no vectors"); $fatal(1); end
        end
        while ($fscanf(fd, "%h %h", rk, re) == 2) begin
            k = rk;
            #1;
            one(rk, re[30:0]);
            if (re == 32'd0) zeros++;
            if (re[30:0] == 31'd1073741824) full++;
        end
        $fclose(fd);

        if (checks < 500) begin
            $display("FAIL: only %0d vectors read", checks);
            fails++;
        end
        if (zeros < 4) begin
            $display("FAIL: only %0d vectors fall under the limit, the zero path is not exercised", zeros);
            fails++;
        end
        if (full < 1) begin
            $display("FAIL: no vector sits at the full scale");
            fails++;
        end

        $display("EXP2 %0d vectors, %0d at zero, %0d at full scale", checks, zeros, full);
        if (fails == 0) begin
            $display("EXP2 PASS: %0d checks, 0 failures", checks);
        end else begin
            $display("EXP2 FAIL: %0d checks, %0d failures", checks, fails);
            $fatal(1);
        end
        $finish;
    end

endmodule
