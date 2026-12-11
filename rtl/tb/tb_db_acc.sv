`timescale 1ns/1ps

// tb_db_acc: the bias gradient, all three layers, against `fixp_train`'s own column sums.
//
// THE FIXTURE IS THE REFERENCE'S, NOT A RE-DERIVATION. `rtl/tb/vec_db.txt` comes from one seeded run of
// `fixp_train.backward_fp4` through the wrapper in `python/db_vectors.py`: for every layer the `dz` that entered the
// column sum, the sum the reference made, and the SHIFT `fit_bits` had to apply to make it fit. The bench checks the
// shift is nought, because a shifted sum is a rounded sum and the fabric's exact sum would then differ from the
// reference while looking perfectly healthy.
//
// THE FOUR CHECKS PER LAYER.
//
//   1  the shift the reference took for `db` and for `dz` is nought, so the exact sum IS the reference's answer
//   2  every one of the sixteen sums equals the reference's, over the layer's own class count, and the columns past it
//      are still nought
//   3  the record count is the number of images, so a run that never started cannot pass (fault 118)
//   4  nothing saturated: the clamp cannot fire on this model, and the bench says so rather than assuming it
//
// AND ONE DIRECTED CASE FOR THE CLAMP. The real data never saturates, so checks two to four would pass with the clamp
// wired to anything. The directed case pushes the sum past both bounds and reads the clamped value, the flag and the
// counter, in both directions (faults 104 and 105).

module tb_db_acc
  import fpg4_pkg::*;
  ();

    localparam int N = 16;
    localparam int W = 40;
    localparam int NMAX = 64;
    localparam int NGMAX = 128;
    localparam int NLAY = 3;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0, add_en = 1'b0;
    logic signed [W-1:0] add_vec[N];
    logic signed [W-1:0] sum[N];
    logic [31:0] records, sat;

    db_acc #(.N(N), .W(W)) dut (
        .clk(clk), .clr(clr), .start(start),
        .add_en(add_en), .add_vec(add_vec),
        .sum(sum), .records(records), .sat(sat));

    int nlay = 0;
    int lnc[NLAY], lnimg[NLAY], lpdz[NLAY], lpdb[NLAY], lsd[NLAY], lsz[NLAY];
    longint ldb[NLAY][NMAX];
    longint ldz[NLAY][NGMAX][NMAX];

    function automatic void load();
        int fd, k, nfc;
        fd = $fopen("tb/vec_db.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_db.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nfc);
        if (nfc != NLAY) begin
            $display("FAIL: the file has %0d layers, this bench expects %0d", nfc, NLAY);
            $fatal;
        end
        nlay = nfc;
        for (int l = 0; l < nlay; l++) begin
            k = $fscanf(fd, "%d %d %d %d %d %d\n", lnc[l], lnimg[l], lpdz[l], lpdb[l], lsd[l], lsz[l]);
            if (lnc[l] > NMAX || lnimg[l] > NGMAX) begin
                $display("FAIL: layer %0d is bigger than the bench: %0d classes, %0d images", l, lnc[l], lnimg[l]);
                $fatal;
            end
            for (int j = 0; j < lnc[l]; j++) k = $fscanf(fd, "%d", ldb[l][j]);
            for (int r = 0; r < lnimg[l]; r++)
                for (int j = 0; j < lnc[l]; j++) k = $fscanf(fd, "%d", ldz[l][r][j]);
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0;

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int l = 0; l < nlay; l++) begin
            int nz;
            // CHECK 1: the reference took no shift, so its answer is the exact sum
            checks += 2;
            if (lsd[l] != 0) begin
                fails++;
                $display("FAIL: layer %0d: the reference shifted db by %0d, so its answer is a ROUNDED sum and the exact sum is not the reference", l, lsd[l]);
            end
            if (lsz[l] != 0) begin
                fails++;
                $display("FAIL: layer %0d: the reference shifted dz by %0d", l, lsz[l]);
            end

            // the run
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            for (int r = 0; r < lnimg[l]; r++) begin
                add_en = 1'b1;
                for (int j = 0; j < N; j++)
                    add_vec[j] = (j < lnc[l]) ? W'(ldz[l][r][j]) : '0;
                @(negedge clk);
                clocks++;
            end
            add_en = 1'b0;
            @(negedge clk);

            // CHECK 2: every sum, and the columns past the layer's class count
            for (int j = 0; j < N; j++) begin
                checks++;
                if (j < lnc[l]) begin
                    if (longint'(sum[j]) != ldb[l][j]) begin
                        fails++;
                        $display("FAIL: layer %0d class %0d is %0d, the reference says %0d", l, j, longint'(sum[j]), ldb[l][j]);
                    end
                end else if (longint'(sum[j]) != 0) begin
                    fails++;
                    $display("FAIL: layer %0d class %0d is %0d and nothing was added there", l, j, longint'(sum[j]));
                end
            end
            // CHECK 3 and 4
            checks++;
            if (records != 32'(lnimg[l])) begin
                fails++;
                $display("FAIL: layer %0d added %0d records, the bench asked for %0d", l, records, lnimg[l]);
            end
            checks++;
            if (sat != 32'd0) begin
                fails++;
                $display("FAIL: layer %0d saturated %0d times, and this model never does", l, sat);
            end
        end

        // -------------------------------------------------- the directed clamp, in both directions
        begin
            logic signed [W-1:0] maxv, minv;
            maxv = 40'sh7FFFFFFFFF;          // 2^39 - 1, the top of the container
            minv = 40'sh8000000000;          // -2^39, the bottom
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            // one maximum is inside the container
            add_en = 1'b1;
            for (int j = 0; j < N; j++) add_vec[j] = maxv;
            @(negedge clk);
            checks += N;
            for (int j = 0; j < N; j++)
                if (longint'(sum[j]) != longint'(maxv)) begin
                    fails++;
                    $display("FAIL: directed: one maximum in is %0d, the bench says %0d", longint'(sum[j]), longint'(maxv));
                end
            checks++;
            if (sat != 32'd0) begin fails++; $display("FAIL: directed: one maximum in saturated"); end
            // a second maximum must clamp and count sixteen times
            for (int j = 0; j < N; j++) add_vec[j] = maxv;
            @(negedge clk);
            checks += N + 1;
            for (int j = 0; j < N; j++)
                if (longint'(sum[j]) != longint'(maxv)) begin
                    fails++;
                    $display("FAIL: directed: the sum did not clamp at the top, it is %0d", longint'(sum[j]));
                end
            if (sat != 32'(N)) begin
                fails++;
                $display("FAIL: directed: %0d saturations after a clamped add, the bench expects %0d", sat, N);
            end
            // and the bottom, twice
            for (int j = 0; j < N; j++) add_vec[j] = minv;
            @(negedge clk);
            for (int j = 0; j < N; j++) add_vec[j] = minv;
            @(negedge clk);
            checks += N + 1;
            for (int j = 0; j < N; j++)
                if (longint'(sum[j]) != longint'(minv)) begin
                    fails++;
                    $display("FAIL: directed: the sum did not clamp at the bottom, it is %0d", longint'(sum[j]));
                end
            // TWO CLAMPING ADDS OUT OF FOUR, NOT THREE. The first bottom add lands on `max + min`, which is minus one
            // and therefore INSIDE the container, so it does not clamp. The bench's first expectation counted it, and
            // the block was right: the arithmetic is written out here so the next reader does not repeat the mistake.
            if (sat != 32'(2 * N)) begin
                fails++;
                $display("FAIL: directed: %0d saturations, the bench expects %0d (one top clamp and one bottom clamp, sixteen each)",
                         sat, 2 * N);
            end
            add_en = 1'b0;
            @(negedge clk);
            // the records counter must have seen the directed adds too
            checks++;
            if (records != 32'(4)) begin
                fails++;
                $display("FAIL: directed: %0d records counted, the bench added four", records);
            end
        end

        if (fails == 0)
            $display(" PASS: db_acc %0d layers, %0d checks, 0 failures, %0d records added in %0d clocks, clamp driven both ways",
                     nlay, checks, clocks, 384);
        else
            $display("FAIL: db_acc %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
