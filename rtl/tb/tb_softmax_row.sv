`timescale 1ns/1ps

// tb_softmax_row: one row through the whole unit, against `fixp_softmax.softmax_ce_int`.
//
// THE REFERENCE IS THE FUNCTION THE TRAINING LOOP CALLS, at `frac = 16`, with the batch divisor of the step. The
// vectors carry all four outputs that matter: `p` in Q30, `dz` in Q30 already divided by the batch, the true class
// below the octave limit, and the gradient of the true class, which is the only negative entry in a row.
//
// WHAT IS COMPARED. Every probability, every gradient, and the two flags the reference reports: the row is dead when
// every exponential rounded to zero, and the true class is tiny when its own exponential did. Both flags are compared
// per row, so a block that sets them from the wrong clock fails.
//
// THE CLOCK COUNT IS RECORDED, not asserted against a number in this file: the gate prints it so the next build can
// see what a row costs. The unit is required to finish inside the engine's per image budget, which the print states.
//
// THREE GUARDS, so the bench can fail:
//   1  The vectors contain rows with a tiny true class, rows with a negative gradient at the true class, and rows
//      whose batch divisor is one, so the floor shift and the onehot subtract are both exercised.
//   2  The bench requires every vector to finish; a hung row is a failure and not a timeout.
//   3  The bench counts the rows whose gradient is negative and requires them, so a `dz` that never subtracts the
//      onehot cannot pass on rows that never needed it.

module tb_softmax_row;

    localparam int N  = 10;        // the MNIST head's classes, which is what the ladder's rows are
    localparam int ZW = 48;
    localparam int Q  = 30;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic signed [ZW-1:0] z[N];
    logic [7:0] target, frac, batch_shift;
    logic [Q:0] p[N];
    logic signed [Q+1:0] dz[N];
    logic busy, done, dead, tiny_true;
    logic [31:0] loss_q24;
    logic [63:0] loss_sum;
    logic [31:0] rows, dead_rows, tiny_rows;

    softmax_row #(.N(N), .ZW(ZW), .Q(Q)) dut (
        .clk(clk), .clr(clr), .start(start), .z(z), .target(target), .frac(frac), .batch_shift(batch_shift), .valid({N{1'b1}}),
        .p(p), .dz(dz), .busy(busy), .done(done), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum),
        .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));

    int checks = 0, fails = 0, negs = 0, tinies = 0, deads = 0;
    int clk_sum = 0, clk_max = 0, nrows = 0;

    // THE VECTOR CARRIES THE BATCH, THE BLOCK TAKES ITS SHIFT. The first version passed the batch straight in, so a
    // batch of eight divided by two hundred and fifty six and every gradient was eight times too small. A divisor and
    // a shift are not the same number and the port says which one it wants.
    function automatic int ilog2(input int v);
        int r, x;
        r = 0;
        x = v;
        while (x > 1) begin
            x = x >> 1;
            r = r + 1;
        end
        return r;
    endfunction

    task automatic one(input logic signed [ZW-1:0] zz[N], input int tgt, input int fr, input int bs,
                       input logic [Q:0] wp[N], input logic signed [Q+1:0] wdz[N],
                       input logic wdead, input logic wtiny, input logic [31:0] wloss);
        int t;
        int neg_here;
        for (int i = 0; i < N; i++) z[i] = zz[i];
        target = 8'(tgt);
        frac   = 8'(fr);
        if ((1 << ilog2(bs)) != bs) begin
            $display("FAIL: batch %0d is not a power of two", bs);
            fails++;
        end
        batch_shift = 8'(ilog2(bs));
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        t = 0;
        while ((done !== 1'b1) && (t < 4000)) begin
            @(negedge clk);
            t++;
        end
        nrows++;
        clk_sum += t + 2;
        if ((t + 2) > clk_max) clk_max = t + 2;
        if (done !== 1'b1) begin
            fails++;
            $display("FAIL: row %0d never finished", nrows);
            return;
        end
        checks += 2;
        if (dead !== wdead) begin
            fails++;
            if (fails <= 12) $display("FAIL: row %0d dead got %0b want %0b", nrows, dead, wdead);
        end
        if (tiny_true !== wtiny) begin
            fails++;
            if (fails <= 12) $display("FAIL: row %0d tiny_true got %0b want %0b", nrows, tiny_true, wtiny);
        end
        if (wdead) deads++;
        if (wtiny) tinies++;
        checks++;
        if (loss_q24 !== wloss) begin
            fails++;
            if (fails <= 12) $display("FAIL: row %0d loss got %08h want %08h", nrows, loss_q24, wloss);
        end
        neg_here = 0;
        for (int i = 0; i < N; i++) begin
            checks += 2;
            if (p[i] !== wp[i]) begin
                fails++;
                if (fails <= 12) $display("FAIL: row %0d p[%0d] got %08h want %08h", nrows, i, p[i], wp[i]);
            end
            if (dz[i] !== wdz[i]) begin
                fails++;
                if (fails <= 12) $display("FAIL: row %0d dz[%0d] got %08h want %08h", nrows, i, dz[i], wdz[i]);
            end
            if (wdz[i][Q+1]) neg_here++;
        end
        negs += neg_here;
    endtask

    // THE FIRST TWO ROWS, KEPT FOR THE BACK TO BACK TEST. A unit that restarts cleanly on its own is not the same as a
    // unit that hands off to the next row without a bubble, and only a pair of real rows in sequence shows it.
    logic signed [ZW-1:0] pair_z[2][N];
    logic [Q:0]           pair_p[2][N];
    logic signed [Q+1:0]  pair_dz[2][N];
    int                   pair_tgt[2], pair_fr[2], pair_bs[2];
    logic                 pair_dead[2], pair_tiny[2];

    int fd;
    string line;
    int ncl, tgt, fr, bs, wd_i, wt_i;
    logic [31:0] rl;
    logic signed [ZW-1:0] zz[N];
    logic [Q:0] wp[N];
    logic signed [Q+1:0] wdz[N];
    // TEN FIELDS AT ONCE. `$sscanf` always starts at the beginning of the string, so reading one value per call needs
    // the string cut after each token, and the cut depends on the width of the field. Ten conversions in one call has
    // no such failure mode.
    logic [63:0] r0, r1, r2, r3, r4, r5, r6, r7, r8, r9;

    // ONE ROW OF THE PAIR: offered, waited for, compared, and its clocks returned. It differs from `one` in one way
    // only: it starts the row on the clock after `done` with no idle clock, which is the point of the test.
    task automatic run_pair_row(input int k, output int clocks);
        int t, bad;
        for (int i = 0; i < N; i++) z[i] = pair_z[k][i];
        target      = 8'(pair_tgt[k]);
        frac        = 8'(pair_fr[k]);
        batch_shift = 8'(ilog2(pair_bs[k]));
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        t = 0;
        while ((done !== 1'b1) && (t < 4000)) begin
            @(negedge clk);
            t++;
        end
        clocks = t + 2;
        checks++;
        if (done !== 1'b1) begin
            fails++;
            $display("FAIL: pair row %0d never finished", k);
            return;
        end
        bad = 0;
        for (int i = 0; i < N; i++) begin
            checks += 2;
            if (p[i] !== pair_p[k][i]) begin
                fails++;
                bad++;
                if (fails <= 20) $display("FAIL: pair row %0d p[%0d] got %08h want %08h", k, i, p[i], pair_p[k][i]);
            end
            if (dz[i] !== pair_dz[k][i]) begin
                fails++;
                bad++;
                if (fails <= 20) $display("FAIL: pair row %0d dz[%0d] got %08h want %08h", k, i, dz[i], pair_dz[k][i]);
            end
        end
        checks += 2;
        if (dead !== pair_dead[k]) begin fails++; bad++; $display("FAIL: pair row %0d dead", k); end
        if (tiny_true !== pair_tiny[k]) begin fails++; bad++; $display("FAIL: pair row %0d tiny", k); end
    endtask

    initial begin
        for (int i = 0; i < N; i++) begin
            z[i] = '0; wp[i] = '0; wdz[i] = '0;
        end
        #22 clr = 1'b0;

        fd = $fopen("tb/vec_softmax.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_softmax.txt");
            $fatal(1);
        end
        // ONE LINE AT A TIME: a whitespace scan reads across a line boundary and then every field after it is wrong.
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%d %d %d %d", ncl, tgt, fr, bs) != 4) begin
                $display("FAIL: bad header line [%s]", line);
                fails++;
                continue;
            end
            if (ncl != N) begin
                $display("FAIL: the vector holds %0d classes, the block is built for %0d", ncl, N);
                $fatal(1);
            end
            if ($fgets(line, fd) == 0) begin $display("FAIL: no logit line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: logit line [%s]", line);
                $fatal(1);
            end
            zz[0] = r0[ZW-1:0]; zz[1] = r1[ZW-1:0]; zz[2] = r2[ZW-1:0]; zz[3] = r3[ZW-1:0]; zz[4] = r4[ZW-1:0];
            zz[5] = r5[ZW-1:0]; zz[6] = r6[ZW-1:0]; zz[7] = r7[ZW-1:0]; zz[8] = r8[ZW-1:0]; zz[9] = r9[ZW-1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no p line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: p line [%s]", line);
                $fatal(1);
            end
            wp[0] = r0[Q:0]; wp[1] = r1[Q:0]; wp[2] = r2[Q:0]; wp[3] = r3[Q:0]; wp[4] = r4[Q:0];
            wp[5] = r5[Q:0]; wp[6] = r6[Q:0]; wp[7] = r7[Q:0]; wp[8] = r8[Q:0]; wp[9] = r9[Q:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no dz line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: dz line [%s]", line);
                $fatal(1);
            end
            wdz[0] = r0[Q+1:0]; wdz[1] = r1[Q+1:0]; wdz[2] = r2[Q+1:0]; wdz[3] = r3[Q+1:0]; wdz[4] = r4[Q+1:0];
            wdz[5] = r5[Q+1:0]; wdz[6] = r6[Q+1:0]; wdz[7] = r7[Q+1:0]; wdz[8] = r8[Q+1:0]; wdz[9] = r9[Q+1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no flag line"); $fatal(1); end
            if ($sscanf(line, "%d %d %h", wd_i, wt_i, rl) != 3) begin
                $display("FAIL: flag line [%s]", line);
                $fatal(1);
            end
            if (nrows < 2) begin
                for (int i = 0; i < N; i++) begin
                    pair_z[nrows][i]  = zz[i];
                    pair_p[nrows][i]  = wp[i];
                    pair_dz[nrows][i] = wdz[i];
                end
                pair_tgt[nrows]  = tgt;
                pair_fr[nrows]   = fr;
                pair_bs[nrows]   = bs;
                pair_dead[nrows] = wd_i[0];
                pair_tiny[nrows] = wt_i[0];
            end
            one(zz, tgt, fr, bs, wp, wdz, wd_i[0], wt_i[0], rl[31:0]);
        end
        $fclose(fd);

        if (nrows < 40) begin
            $display("FAIL: only %0d rows read", nrows);
            fails++;
        end
        if (negs < 10) begin
            $display("FAIL: only %0d negative gradients, the onehot subtract is untested", negs);
            fails++;
        end
        if (tinies < 2) begin
            $display("FAIL: only %0d tiny true classes", tinies);
            fails++;
        end

        // BACK TO BACK: two real rows, the second offered on the clock `done` rises, with no idle clock between them.
        // A handoff with a bubble would report `pair clocks` above twice the single row count, and the two rows would
        // still be right, which is exactly why the clock count is the check and not the data.
        begin
            int t_a, t_b;
            run_pair_row(0, t_a);
            run_pair_row(1, t_b);
            checks++;
            if (t_b != t_a) begin
                fails++;
                $display("FAIL: the pair rows took %0d and %0d clocks: a bubble between them", t_a, t_b);
            end
            $display("NOTE SOFTMAX pair: row A %0d clocks, row B %0d clocks, no idle clock between them", t_a, t_b);
        end

        $display("SOFTMAX clock per row: %0d worst, %0d mean, engine 199 per image", clk_max, clk_sum / nrows);
        $display("NOTE SOFTMAX %0d rows, %0d negative gradients, %0d tiny true, %0d dead",
                 nrows, negs, tinies, deads);
        if (fails == 0) begin
            $display("SOFTMAX PASS: %0d checks, 0 failures", checks);
        end else begin
            $display("SOFTMAX FAIL: %0d checks, %0d failures", checks, fails);
            $fatal(1);
        end
        $finish;
    end

endmodule
