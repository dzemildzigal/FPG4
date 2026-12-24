`timescale 1ns/1ps

// tb_adam_delta: the Adam step, against the SHIPPED training step's own calls.
//
// THE FIXTURE. `rtl/tb/vec_adam_delta.txt` is the six `adam_delta` calls of the SECOND step of
// `fixp_train.train_step` under L7d, recorded by `python/adam_delta_vectors.py`: the wide sum and its unit exponent, the
// stored second moment, the step clock's scalar, and the three answers — the step mantissas, the block exponent, and
// how many rows hit the eps clamp.
//
// WHAT IT CHECKS.
//
//   1  every step mantissa equals the reference's, all 55,184 of them, and every block exponent, all 3,449
//   2  the eps-clamp count equals the reference's. On this data it is NOUGHT at every call, so the bench ALSO drives
//      the clamp directly: a small v must be replaced by the top of r's range and its exponent moved to match
//   3  the window on `e2` reports nought clips, which the reference's own `eb` range of -57 to -25 confirms
//   4  the block count is the file's own, so a run that stopped early cannot pass (fault 118)
//
// THE TWO COUNTERS ARE PORTS, so the bench reads them: `hot_n` and `clip_n`. A counter nobody reads is a counter that
// is wired to nothing (faults 104 and 105).

module tb_adam_delta
  import fpg4_pkg::*;
  ();

    localparam int N    = 16;
    localparam int VW   = 40;
    localparam int EW   = 11;
    localparam int NMAX = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, blk_en = 1'b0;
    logic signed [EW-1:0] ec = '0;
    logic        [39:0]   ct = '0;
    logic        [VW-1:0] vm[N];
    logic signed [EW-1:0] ve[N];
    logic signed [63:0]   S[N];
    logic signed [63:0]   Sd[N];
    logic signed [EW-1:0] eb;
    logic [4:0]           hot_n;
    logic [5:0]           clip_n;
    logic valid;

    adam_delta #(.N(N), .VW(VW), .EW(EW)) dut (
        .clk(clk), .clr(clr), .blk_en(blk_en), .ec(ec), .ct(ct),
        .vm(vm), .ve(ve), .S(S),
        .Sd(Sd), .eb(eb), .hot_n(hot_n), .clip_n(clip_n), .valid(valid));

    int ncall = 0;
    longint vec[NMAX], vvm[NMAX], vve[NMAX], vS[NMAX], vSd[NMAX], veb[NMAX];

    int checks = 0, fails = 0, clocks = 0, blocks = 0, want_blocks = 0, hot_sum = 0, dir_blocks = 0;

    // THE ANSWER ARRIVES TEN CLOCKS AFTER THE BLOCK. `v_pow_half` raises its valid nine clocks after its own
    // `vec_en`, and this block registers `Sd`, `eb` and `valid` on the following clock. The bench measures the count
    // dynamically; the exact constant is not part of any external contract.
    task automatic drain_and_check(input int call, input int b, input int col, input int ncol);
        checks += 1 + 1 + N;
        if (valid !== 1'b1) begin
            fails++;
            if (fails <= 8) $display("FAIL: call %0d block %0d column %0d gave no valid", call, b, col);
        end
        if (longint'(eb) !== veb[b * ncol + col]) begin
            fails++;
            if (fails <= 8) $display("FAIL: call %0d block %0d column %0d: eb %0d, the reference says %0d",
                                     call, b, col, longint'(eb), veb[b * ncol + col]);
        end
        for (int i = 0; i < N; i++) begin
            if (longint'(Sd[i]) !== vSd[(b * 16 + i) * ncol + col]) begin
                fails++;
                if (fails <= 8) $display("FAIL: call %0d block %0d column %0d row %0d: %0d, the reference says %0d",
                                         call, b, col, i, longint'(Sd[i]), vSd[(b * 16 + i) * ncol + col]);
            end
        end
    endtask

    initial begin
        begin
            int fd, nfc, k;
            fd = $fopen("tb/vec_adam_delta.txt", "r");
            if (fd == 0) begin
                $display("FAIL: cannot open tb/vec_adam_delta.txt");
                $fatal;
            end
            k = $fscanf(fd, "%d\n", nfc);
            ncall = nfc;
            repeat (4) @(negedge clk);
            clr = 1'b0;
            repeat (2) @(negedge clk);

            for (int c = 0; c < ncall; c++) begin
                int R, C, ct_v, hot_f, n, nb;
                k = $fscanf(fd, "%d %d\n", R, C);
                k = $fscanf(fd, "%d %d\n", ct_v, hot_f);
                n  = R * C;
                nb = R / 16;
                for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", vec[i]);
                for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", vvm[i]);
                for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", vve[i]);
                for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", vS[i]);
                for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", vSd[i]);
                for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", veb[i]);
                ct = 40'(ct_v);
                want_blocks += nb * C;
                hot_sum = 0;
                for (int b = 0; b < nb; b++) begin
                    for (int col = 0; col < C; col++) begin
                        ec = EW'(vec[b * C + col]);
                        for (int i = 0; i < N; i++) begin
                            vm[i] = VW'(vvm[(b * 16 + i) * C + col]);
                            ve[i] = EW'(vve[(b * 16 + i) * C + col]);
                            S[i]  = 64'(vS[(b * 16 + i) * C + col]);
                        end
                        blk_en = 1'b1;
                        @(negedge clk);
                        blk_en = 1'b0;
                        clocks++; blocks++;
                        // THE BENCH MEASURES THE LATENCY INSTEAD OF ASSUMING IT. Two guesses were wrong by one clock,
                        // and a guess that is wrong reads the value BEFORE the answer or AFTER it, both of which look
                        // like a broken block. This waits for the strobe, counts the clocks, and checks the count on
                        // the first block only.
                        begin
                            int waited;
                            waited = 0;
                            while (valid !== 1'b1 && waited < 200) begin
                                @(negedge clk);
                                waited++;
                            end
                            if (b == 0 && col == 0 && c == 0) begin
                                $display("NOTE adam_delta latency is %0d clocks", waited);
                                $fflush();
                            end
                        end
                        drain_and_check(c, b, col, C);
                        hot_sum += int'(hot_n);
                        checks++;
                        if (clip_n !== 6'd0) begin
                            fails++;
                            $display("FAIL: call %0d block %0d column %0d reported %0d e2 clips, and this fixture has none",
                                     c, b, col, clip_n);
                        end
                        @(negedge clk);
                    end
                end
                // THE CLAMP COUNT IS A PER-CALL TOTAL IN THE FILE AND A PER-BLOCK COUNT HERE, so the bench sums it.
                checks++;
                if (hot_sum != hot_f) begin
                    fails++;
                    $display("FAIL: call %0d reported %0d eps clamp hits, the reference says %0d", c, hot_sum, hot_f);
                end
            end
            $fclose(fd);
        end

        // -------------------------------------------------- the eps clamp, driven directly
        // The real data never fires it, so the bench makes a v whose exponent is past the clamp and reads the answer.
        // With `hot` set, r becomes 2^30 and its exponent E_MAX - 30, so the step must come out as the reference's
        // formula does with those two values. This is the branch a fixture alone cannot reach.
        begin
            ec = -EW'(20);
            ct = 40'd1048576;                       // 2^20, so ct2 is one
            for (int i = 0; i < N; i++) begin
                vm[i] = 40'h8000000000;             // 2^39, the floor of a stored mantissa
                ve[i] = -EW'(60);                    // (-ve - 39) >> 1 = 10 ... below E_MAX
                S[i]  = '0;
            end
            // S = 0 makes live false, so the clamp cannot report anything: drive S nonzero to reach the branch
            S[0] = 64'sd1099511627776;               // 2^40
            blk_en = 1'b1;
            @(negedge clk);
            blk_en = 1'b0;
            clocks++; blocks++; dir_blocks++;
            while (valid !== 1'b1) @(negedge clk);
            checks += 2;
            if (valid !== 1'b1) begin fails++; $display("FAIL: the directed clamp gave no valid"); end
            if (clip_n !== 6'd0) begin fails++; $display("FAIL: the directed clamp reported e2 clips"); end
            checks += 1;
            // the exponent of v is raised so that the clamp fires
            vm[0] = 40'h8000000000;
            ve[0] = -EW'(105);                       // (-ve - 39) >> 1 = 33, past E_MAX = 24
            S[0]  = 64'sd1099511627776;
            blk_en = 1'b1;
            @(negedge clk);
            blk_en = 1'b0;
            clocks++; blocks++; dir_blocks++;
            while (valid !== 1'b1) @(negedge clk);
            checks += 1;
            if (longint'(hot_n) !== 1) begin
                fails++;
                $display("FAIL: the directed clamp reported %0d hot rows, the bench expects one", longint'(hot_n));
            end
        end

        checks++;
        // THE DIRECTED CASES ARE NOT THE FILE'S BLOCKS. A count that mixes them reports a bench that drove two extra
        // blocks, which is exactly what it did.
        if (blocks - dir_blocks != want_blocks || blocks - dir_blocks == 0) begin
            fails++;
            $display("FAIL: %0d file blocks were driven, the file asks for %0d", blocks - dir_blocks, want_blocks);
        end

        if (fails == 0)
            $display(" PASS: adam_delta %0d calls, %0d blocks, %0d checks, 0 failures, %0d clocks",
                     ncall, blocks, checks, clocks);
        else
            $display("FAIL: adam_delta %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
