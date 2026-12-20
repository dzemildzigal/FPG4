`timescale 1ns/1ps

// tb_softmax_tap: the last layer's stream, in Python's own numbers, out as Python's own probabilities.
//
// THE JOIN IS THE POINT OF THIS BENCH. The tap sits between two blocks that are each gated on their own:
// `softmax_row` is gated against `fixp_softmax.softmax_ce_int`, and the read out is gated against the board. What
// neither bench can see is the boundary between them, and a contract between two modules needs a bench AT THE JOIN,
// AT THE CONSUMER'S SIZE. So the vectors are the ten 48-bit sums `model3_board.reference` returns for a real MNIST
// test image, the shift is the one `export_store.py` publishes, and the expected `p`, `dz`, `loss`, `dead` and
// `tiny_true` are what `softmax_ce_int` produces from `shift_rn(sum, shift)`.
//
// FOUR THINGS ARE CHECKED, and each one can fail on its own:
//   1  the order. Values arrive four per beat, so class `i` is in lane `i mod 4` of beat `i / 4`. A block that
//      numbers the row by beat instead of by lane passes an all-equal row and fails here.
//   2  the shift, at three different amounts: the published one, a right shift that rounds a half away from zero,
//      and a shift of nought that must reproduce the sum unchanged.
//   3  the spare lanes of the last beat are ignored. The bench feeds values that are larger than every real logit
//      into lanes two and three of the last beat, so a block that writes them into the row changes classes eight
//      and nine and fails.
//   4  the row unit is actually started, and its answers are the ones the vectors expect.
//
// THE CLOCK COUNT IS PRINTED AND NOT ASSERTED. The tap has to hide behind two hundred clocks of engine time per
// image; the print states what it costs so a later build can compare.

module tb_softmax_tap;

    localparam int N     = 10;
    localparam int LANES = 4;
    localparam int ZW    = 48;
    localparam int Q     = 30;
    localparam int MAXR  = 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic signed [7:0] shift;
    logic [7:0] frac, target, batch_shift;
    logic v_valid = 1'b0;
    logic signed [ZW-1:0] v_data[LANES];
    logic signed [ZW-1:0] z[N];
    logic [31:0] saturations;
    logic row_start, busy, done, dead, tiny_true;
    logic [Q:0] p[N];
    logic signed [Q+1:0] dz[N];
    logic [31:0] loss_q24;
    logic [63:0] loss_sum;
    logic [31:0] rows, dead_rows, tiny_rows;

    softmax_tap #(.N(N), .LANES(LANES), .ZW(ZW), .Q(Q)) dut (
        .clk(clk), .clr(clr), .start(start), .shift(shift), .frac(frac), .target(target),
        .batch_shift(batch_shift), .valid({N{1'b1}}), .v_valid(v_valid), .v_data(v_data),
        .z(z), .saturations(saturations), .row_start(row_start),
        .p(p), .dz(dz), .busy(busy), .done(done), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum),
        .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));

    longint raw[MAXR][N];
    longint zq[MAXR][N];
    longint wp[MAXR][N];
    longint wdz[MAXR][N];
    int     wshift[MAXR], wfrac[MAXR], wbs[MAXR], wtgt[MAXR];
    int     wdead[MAXR], wtiny[MAXR];
    longint wloss[MAXR];
    int     nvec = 0;

    reg [8*256-1:0] line;
    int checks = 0, fails = 0, clk_sum = 0, clk_max = 0;

    function automatic void load_vectors();
        int fd, k;
        int t;
        fd = $fopen("tb/softmax_tap_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open softmax_tap_vectors.txt");
            fails++;
            nvec = 0;
            return;
        end
        // THE FIRST LINE IS A COMMENT AND IS SKIPPED WITH `$fgets` INTO A STRING, not into an int: a failed
        // `$fgets` leaves the file at the start and the count is then read from the "#" of the comment, which is
        // how this bench first reported "no vectors were loaded" while the file was there and correct.
        k = $fgets(line, fd);
        k = $fscanf(fd, "%d\n", nvec);
        if (nvec > MAXR) begin
            $display("FAIL: %0d vectors but the bench holds %0d", nvec, MAXR);
            fails++;
            nvec = MAXR;
        end
        for (int i = 0; i < nvec; i++) begin
            k = $fscanf(fd, "%d %d %d %d\n", wshift[i], wfrac[i], wbs[i], wtgt[i]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", raw[i][j]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", zq[i][j]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", wp[i][j]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", wdz[i][j]);
            k = $fscanf(fd, "%d %d %d\n", wdead[i], wtiny[i], t);
            wloss[i] = t;
        end
        $fclose(fd);
    endfunction

    task automatic one(input int i);
        int t;
        int beat;
        logic [ZW-1:0] junk;
        junk = {1'b0, {(ZW-1){1'b1}}};        // larger than any real logit, so a stray lane changes the row
        shift = 8'(wshift[i]);
        frac  = 8'(wfrac[i]);
        target = 8'(wtgt[i]);
        batch_shift = 8'(wbs[i]);
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        beat = 0;
        while (beat * LANES < N) begin
            for (int l = 0; l < LANES; l++) begin
                if (beat * LANES + l < N) v_data[l] = ZW'(raw[i][beat * LANES + l]);
                else                      v_data[l] = signed'(junk);
            end
            v_valid = 1'b1;
            @(negedge clk);
            v_valid = 1'b0;
            @(negedge clk);
            beat++;
        end
        t = 0;
        while ((done !== 1'b1) && (t < 4000)) begin
            @(negedge clk);
            t++;
        end
        clk_sum += t + 4;
        if ((t + 4) > clk_max) clk_max = t + 4;
        if (done !== 1'b1) begin
            fails++;
            $display("FAIL: vector %0d never finished", i);
            return;
        end
        for (int j = 0; j < N; j++) begin
            checks += 3;
            if (z[j] !== ZW'(zq[i][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: vector %0d z[%0d] got %0d want %0d", i, j, z[j], zq[i][j]);
            end
            // A CAST IS A WIDTH, NOT A RANGE. `p` is `[Q:0]`, so it is Q+1 bits wide; a cast to Q bits
            // truncated 2^30 to nought and the bench printed two equal numbers in its own failure message.
            if (p[j] !== (Q+1)'(wp[i][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: vector %0d p[%0d] got %08h want %08h", i, j, p[j], wp[i][j]);
            end
            if (dz[j] !== (Q+2)'(wdz[i][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: vector %0d dz[%0d] got %08h want %08h", i, j, dz[j], wdz[i][j]);
            end
        end
        checks += 3;
        if (loss_q24 !== wloss[i]) begin
            fails++;
            if (fails <= 12) $display("FAIL: vector %0d loss got %08h want %08h", i, loss_q24, wloss[i]);
        end
        if (dead !== 1'(wdead[i])) begin
            fails++;
            if (fails <= 12) $display("FAIL: vector %0d dead got %0b want %0b", i, dead, wdead[i]);
        end
        if (tiny_true !== 1'(wtiny[i])) begin
            fails++;
            if (fails <= 12) $display("FAIL: vector %0d tiny got %0b want %0b", i, tiny_true, wtiny[i]);
        end
    endtask

    initial begin
        load_vectors();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);
        if (nvec == 0) begin
            $display("FAIL: no vectors were loaded");
            $finish;
        end
        for (int i = 0; i < nvec; i++) one(i);
        // the spare lanes and the three shifts are the reason the vectors are not all the same shape
        if (saturations != 32'd0) begin
            $display("FAIL: %0d shifts saturated, no vector should", saturations);
            fails++;
        end
        checks++;
        if (fails == 0)
            $display(" PASS: softmax_tap %0d vectors, %0d checks, %0d clocks per row on average, %0d worst",
                     nvec, checks, clk_sum / nvec, clk_max);
        else
            $display("FAIL: softmax_tap %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
