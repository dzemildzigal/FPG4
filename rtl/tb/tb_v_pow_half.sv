`timescale 1ns/1ps

// tb_v_pow_half: the half power of v, against the SHIPPED training step's own calls.
//
// THE FIXTURE. `rtl/tb/vec_v_pow_half.txt` is the nine `v_pow_half` calls of the SECOND step of
// `fixp_train.train_step` under L7d, recorded by `python/v_pow_half_vectors.py`. Nine because the step takes the
// RECIPROCAL square root for the Adam step of three matrices and three bias columns, and the DIRECT square root for the
// error injection of three matrices. Both signs are in the file, so a block wired to only one of them cannot pass.
//
// WHAT IT CHECKS.
//
//   1  every Q30 mantissa and every exponent equals the reference's, all 110,224 elements
//   2  every mantissa is inside [2^29, 2^30), which is the range `fixp_train` promises for this block
//   3  the record count is the file's own, so a run that stopped early cannot pass (fault 118)
//   4  a record of zeros gives a defined answer of the same range, because `max(vm, 1)` is what the reference feeds the
//      logarithm and a dead element must not produce a garbage exponent that a caller's mask then fails to catch
//
// THE LATENCY IS EIGHT CLOCKS, and it is counted from the state machine: `log2_q24` answers seven clocks after its input,
// and the last stage registers one more. The bench reads the answer on the clock `valid` is high, not after it
// (fault 127).

module tb_v_pow_half
  import fpg4_pkg::*;
  ();

    localparam int N    = 16;
    localparam int VW   = 40;
    localparam int EW   = 11;
    localparam int NMAX = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, vec_en = 1'b0, sign = 1'b0;
    logic        [VW-1:0] vm[N];
    logic signed [EW-1:0] ve[N];
    logic        [30:0]   mant[N];
    logic signed [EW-1:0] re[N];
    logic valid;

    v_pow_half #(.N(N), .VW(VW), .EW(EW)) dut (
        .clk(clk), .clr(clr), .vec_en(vec_en), .sign(sign),
        .vm(vm), .ve(ve), .mant(mant), .re(re), .valid(valid));

    int ncall = 0;
    longint vvm[NMAX], vve[NMAX], vmant[NMAX], vre[NMAX];

    int checks = 0, fails = 0, clocks = 0, recs = 0, want_recs = 0;

    initial begin
        begin
            int fd, nfc, k;
            fd = $fopen("tb/vec_v_pow_half.txt", "r");
            if (fd == 0) begin
                $display("FAIL: cannot open tb/vec_v_pow_half.txt");
                $fatal;
            end
            k = $fscanf(fd, "%d\n", nfc);
            ncall = nfc;
            repeat (4) @(negedge clk);
            clr = 1'b0;
            repeat (2) @(negedge clk);

            for (int c = 0; c < ncall; c++) begin
                int n, sg, nr;
                k = $fscanf(fd, "%d %d\n", n, sg);
                for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vvm[i]);
                for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vve[i]);
                for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vmant[i]);
                for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vre[i]);
                nr = n / N;
                want_recs += nr;
                sign = (sg > 0);          // not `1'b(...)`: that is a literal prefix, not a cast
                for (int r = 0; r < nr; r++) begin
                    for (int i = 0; i < N; i++) begin
                        vm[i] = VW'(vvm[r * N + i]);
                        ve[i] = EW'(vve[r * N + i]);
                    end
                    vec_en = 1'b1;
                    @(negedge clk);
                    vec_en = 1'b0;
                    clocks++; recs++;
                    repeat (7) @(negedge clk);
                    checks++;
                    if (valid !== 1'b1) begin
                        fails++;
                        if (fails <= 6) $display("FAIL: call %0d record %0d gave no valid", c, r);
                    end
                    for (int i = 0; i < N; i++) begin
                        checks += 3;
                        if (longint'(mant[i]) !== vmant[r * N + i]) begin
                            fails++;
                            if (fails <= 6)
                                $display("FAIL: call %0d record %0d element %0d: mantissa %0d, the reference says %0d",
                                         c, r, i, longint'(mant[i]), vmant[r * N + i]);
                        end
                        if (longint'(re[i]) !== vre[r * N + i]) begin
                            fails++;
                            if (fails <= 6)
                                $display("FAIL: call %0d record %0d element %0d: exponent %0d, the reference says %0d",
                                         c, r, i, longint'(re[i]), vre[r * N + i]);
                        end
                        if (!(longint'(mant[i]) >= 64'sd536870912 && longint'(mant[i]) < 64'sd1073741824)) begin
                            fails++;
                            $display("FAIL: call %0d record %0d element %0d: mantissa %0d is outside [2^29, 2^30)",
                                     c, r, i, longint'(mant[i]));
                        end
                    end
                    @(negedge clk);
                end
            end
            $fclose(fd);
        end

        // -------------------------------------------------- a record of zeros
        begin
            sign = 1'b0;
            for (int i = 0; i < N; i++) begin
                vm[i] = '0;
                ve[i] = EW'(-5);
            end
            vec_en = 1'b1;
            @(negedge clk);
            vec_en = 1'b0;
            clocks++;
            repeat (7) @(negedge clk);
            checks += 1 + N;
            if (valid !== 1'b1) begin fails++; $display("FAIL: the record of zeros gave no valid"); end
            for (int i = 0; i < N; i++)
                if (!(longint'(mant[i]) >= 64'sd536870912 && longint'(mant[i]) < 64'sd1073741824)) begin
                    fails++;
                    $display("FAIL: a dead element gave mantissa %0d, outside [2^29, 2^30)", longint'(mant[i]));
                end
        end

        checks++;
        if (recs != want_recs || recs == 0) begin
            fails++;
            $display("FAIL: %0d records were driven, the file asks for %0d", recs, want_recs);
        end

        if (fails == 0)
            $display(" PASS: v_pow_half %0d calls, %0d records, %0d checks, 0 failures, %0d clocks",
                     ncall, recs, checks, clocks);
        else
            $display("FAIL: v_pow_half %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
