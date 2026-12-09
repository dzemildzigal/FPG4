`timescale 1ns/1ps

// tb_div_seq: the divider against Python's own integer division, quotient AND remainder.
//
// THE REFERENCE IS `num // den` and `num % den` on the same integers, which is exactly what
// `fixp_softmax.softmax_ce_int` computes as `(e * ONE) // s`. Nothing here needs an error bound: a division either
// matches to the bit or it does not.
//
// THE STEP COUNT IS CHECKED AS WELL AS THE ANSWER. Four steps and five steps both look right when the counter is
// compared one place out, and the result is a quotient missing its low bit, which is still close enough to look
// plausible in an accuracy number. The bench requires `done` exactly N clocks after `start` and no earlier.

module tb_div_seq;

    localparam int N = 64;
    localparam int M = 34;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic          start = 1'b0;
    logic [N-1:0]  num;
    logic [M-1:0]  den;
    logic [N-1:0]  q;
    logic [M-1:0]  rem;
    logic          busy, done;

    div_seq #(.N(N), .M(M)) dut (
        .clk(clk), .start(start), .num(num), .den(den), .q(q), .rem(rem), .busy(busy), .done(done));

    int checks = 0, fails = 0, zeros = 0, exact = 0, full = 0;

    task automatic one(input logic [63:0] n64, input logic [63:0] d64,
                       input logic [63:0] q64, input logic [63:0] r64);
        int t;
        num = n64[N-1:0];
        den = d64[M-1:0];
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        t = 0;
        while ((done !== 1'b1) && (t < N + 10)) begin
            @(negedge clk);
            t++;
        end
        checks += 3;
        if (done !== 1'b1) begin
            fails++;
            $display("FAIL: num=%016h den=%09h never finished", n64, d64);
        end
        // EXACTLY N CLOCKS. Off by one in either direction is a lost or doubled quotient bit.
        if (t != N) begin
            fails++;
            if (fails <= 12) $display("FAIL: num=%016h took %0d clocks, want %0d", n64, t, N);
        end
        if (({3'b0, q} !== q64) || ({30'd0, rem} !== r64)) begin
            fails++;
            if (fails <= 12) $display("FAIL: num=%016h den=%09h got q=%016h r=%09h want q=%016h r=%09h",
                                      n64, d64, {3'b0, q}, {30'd0, rem}, q64, r64);
        end
    endtask

    int    fd;
    string line;
    // SIXTY FOUR BITS AT THE PARSE, SIXTY ONE AT THE DUT. `$fscanf("%h")` into a 61 bit destination dropped the top
    // bit of the dividend and then every field after it read one place out, so the bench reported a correct quotient
    // as a failure and a wrong one as the expectation. Parse wide, then slice.
    logic [63:0] nn, wq;
    logic [63:0] dd, wr;

    initial begin
        fd = $fopen("tb/vec_div.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_div.txt");
            $fatal(1);
        end
        begin
            string line;
            if ($fgets(line, fd) == 0) begin $display("FAIL: empty"); $fatal(1); end
            if ($fgets(line, fd) == 0) begin $display("FAIL: empty"); $fatal(1); end
        end
        // ONE LINE AT A TIME. A whitespace scan reads across a line boundary without telling anybody, so a field
        // that fails to parse takes the next line's value and the whole file runs one place out.
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%h %h %h %h", nn, dd, wq, wr) != 4) begin
                $display("FAIL: could not parse [%s]", line);
                fails++;
                continue;
            end
            one(nn, dd, wq, wr);
            if (wq == 64'd0) zeros++;
            if (wr == 64'd0) exact++;
            if (wq == 64'(1 << 30)) full++;
        end
        $fclose(fd);

        if (checks < 300) begin
            $display("FAIL: only %0d checks", checks);
            fails++;
        end
        if (zeros < 3 || exact < 3 || full < 1) begin
            $display("FAIL: coverage guards did not hold: %0d zero quotients, %0d exact, %0d full scale",
                     zeros, exact, full);
            fails++;
        end

        $display("DIV %0d vectors, %0d zero quotients, %0d exact, %0d at the full scale", checks / 3, zeros, exact, full);
        if (fails == 0) begin
            $display("DIV PASS: %0d checks, 0 failures", checks);
        end else begin
            $display("DIV FAIL: %0d checks, %0d failures", checks, fails);
            $fatal(1);
        end
        $finish;
    end

endmodule
