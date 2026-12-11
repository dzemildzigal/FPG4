`timescale 1ns/1ps

// tb_v_ema: the second moment, against the SHIPPED training step's own calls.
//
// THE FIXTURE. `rtl/tb/vec_v_ema.txt` is the six `v_ema` calls of the SECOND step of `fixp_train.train_step` under L7d,
// recorded by `python/v_ema_vectors.py`: the stored mantissa and exponent entering, the gradient and its point's
// exponent, and the mantissa and exponent that come out.
//
// THE BENCH DRIVES RECORDS OF SIXTEEN. The block is PER ELEMENT, so how the elements are grouped into records carries no
// meaning: this bench walks the call's elements sixteen at a time in flattened order. That is worth saying because the
// first moment's bench walks blocks of sixteen rows of one column instead, and the difference is the point of the block.
//
// THE THREE CHECKS.
//
//   1  every output mantissa and every output exponent equals the reference's, all 110,368 of them
//   2  the number of records is the number the file implies, so a run that stopped early cannot pass (fault 118)
//   3  a directed record of zeros gives zeros, which is the branch where the wide sum's unit exponent is nought and the
//      normaliser must not divide by the bit length of nought

module tb_v_ema
  import fpg4_pkg::*;
  ();

    localparam int N    = 16;
    localparam int VW   = 40;
    localparam int GW   = 48;
    localparam int EW   = 11;
    localparam int NMAX = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, vec_en = 1'b0;
    logic signed [EW-1:0] g_exp = '0;
    logic        [VW-1:0] vm[N];       // unsigned: the top bit is always set in a stored second moment
    logic signed [EW-1:0] ve[N];
    logic signed [GW-1:0] g[N];
    logic        [VW-1:0] vm_out[N];
    logic signed [EW-1:0] ve_out[N];
    logic valid;

    v_ema #(.N(N), .VW(VW), .GW(GW), .EW(EW)) dut (
        .clk(clk), .clr(clr), .vec_en(vec_en),
        .g_exp(g_exp), .vm(vm), .ve(ve), .g(g),
        .vm_out(vm_out), .ve_out(ve_out), .valid(valid));

    int ncall = 0;
    longint vve[NMAX], vvm[NMAX], vg[NMAX], vvmo[NMAX], vveo[NMAX];

    function automatic void load_call(input int fd, output int R, output int C, output int eg);
        int k;
        k = $fscanf(fd, "%d %d %d\n", R, C, eg);
        // HEX, because `%d` in a Verilog `$fscanf` reads thirty two bits and these mantissas reach 2^40.
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vve[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vvm[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vg[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vvmo[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vveo[i]);
    endfunction

    int checks = 0, fails = 0, clocks = 0, recs = 0, want_recs = 0;

    initial begin
        begin
            int fd, nfc, k;
            fd = $fopen("tb/vec_v_ema.txt", "r");
            if (fd == 0) begin
                $display("FAIL: cannot open tb/vec_v_ema.txt");
                $fatal;
            end
            k = $fscanf(fd, "%d\n", nfc);
            ncall = nfc;
            repeat (4) @(negedge clk);
            clr = 1'b0;
            repeat (2) @(negedge clk);

            for (int c = 0; c < ncall; c++) begin
                int R, C, eg, n, nr;
                load_call(fd, R, C, eg);
                n  = R * C;
                nr = n / N;
                want_recs += nr;
                g_exp = EW'(eg);
                for (int r = 0; r < nr; r++) begin
                    for (int i = 0; i < N; i++) begin
                        vm[i] = VW'(vvm[r * N + i]);
                        ve[i] = EW'(vve[r * N + i]);
                        g[i]  = GW'(vg[r * N + i]);
                    end
                    vec_en = 1'b1;
                    @(negedge clk);
                    vec_en = 1'b0;
                    clocks++; recs++;
                    // ONE CLOCK LATER THE ANSWER IS VALID, AND ONLY FOR ONE CLOCK. `valid` is a pulse, so a bench that
                    // waits two clocks reads the clock AFTER the answer and sees nought.
                    @(negedge clk);
                    checks++;
                    if (valid !== 1'b1) begin
                        fails++;
                        $display("FAIL: call %0d record %0d gave no valid", c, r);
                    end
                    for (int i = 0; i < N; i++) begin
                        checks += 2;
                        if (longint'(vm_out[i]) !== vvmo[r * N + i]) begin
                            fails++;
                            if (fails <= 10)
                                $display("FAIL: call %0d record %0d element %0d: mantissa %0d, the reference says %0d",
                                         c, r, i, longint'(vm_out[i]), vvmo[r * N + i]);
                        end
                        if (longint'(ve_out[i]) !== vveo[r * N + i]) begin
                            fails++;
                            if (fails <= 10)
                                $display("FAIL: call %0d record %0d element %0d: exponent %0d, the reference says %0d",
                                         c, r, i, longint'(ve_out[i]), vveo[r * N + i]);
                        end
                    end
                    @(negedge clk);
                end
            end
            $fclose(fd);
        end

        // -------------------------------------------------- a record of zeros
        begin
            g_exp = -EW'(9);
            for (int i = 0; i < N; i++) begin
                vm[i] = '0;
                ve[i] = EW'(-30);
                g[i]  = '0;
            end
            vec_en = 1'b1;
            @(negedge clk);
            vec_en = 1'b0;
            clocks++;
            @(negedge clk);
            checks += 1 + 2 * N;
            if (valid !== 1'b1) begin fails++; $display("FAIL: the record of zeros gave no valid"); end
            for (int i = 0; i < N; i++) begin
                if (longint'(vm_out[i]) !== 0) begin
                    fails++;
                    $display("FAIL: a zero gave mantissa %0d at element %0d", longint'(vm_out[i]), i);
                end
                if (longint'(ve_out[i]) !== 0) begin
                    fails++;
                    $display("FAIL: a zero gave exponent %0d at element %0d", longint'(ve_out[i]), i);
                end
            end
        end

        checks++;
        if (recs != want_recs || recs == 0) begin
            fails++;
            $display("FAIL: %0d records were driven, the file asks for %0d", recs, want_recs);
        end

        if (fails == 0)
            $display(" PASS: v_ema %0d calls, %0d records, %0d checks, 0 failures, %0d clocks",
                     ncall, recs, checks, clocks);
        else
            $display("FAIL: v_ema %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
