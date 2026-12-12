`timescale 1ns/1ps

// tb_dgemm: the backward pass sequencer, at the join, on the reference's own arrays.
//
// WHAT THE BENCH IS. It plays the part of the three stores: it puts the next block of each operand on the ports when
// `feed` says so, addressed by the sequencer's own `o_m` and `o_n0` and by its own count of how many blocks it has
// given, and it compares the accumulator on `take`. The arrays and the expected accumulators come from one run of
// `fixp_train.backward_fp4` through the recording wrapper in `python/dgemm_vectors.py`, so nothing here re-derives a
// number the RTL could share a mistake with.
//
// THE TWO CASES ARE ONE OF EACH FAMILY.
//
//   case 0  `dW` of the last layer:   M 64 features, K 128 batch, N 16 classes, eight blocks of sixteen
//   case 1  `dA` of a hidden layer:   M 128 images, K 64 classes, N 64 features, four blocks of sixteen
//
// So the reduction lengths differ, the output shapes differ, and the same sequencer must be right in both.
//
// THE FIVE CHECKS.
//
//   1  every accumulator equals Python's, all M * N of them, at full 48 bit width
//   2  the number of element sets is M * N / LANES, so no set is fed twice and none is skipped
//   3  `take` rises exactly once per set and carries the coordinates of that set
//   4  four lanes hold four DIFFERENT output columns, which a broadcast mistake cannot fake because N is a multiple
//      of four and every column carries a different expected value
//   5  `done` is reached, and the run does not overrun into another element set

module tb_dgemm
  import fpg4_pkg::*;
  ();

    localparam int LANES = 4;
    localparam int NCASE = 2;
    localparam int MMAX = 128, KMAX = 128, NMAX = 64, NBMAX = 8;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic [15:0] n_m = '0, n_n = '0;
    logic [7:0]  n_b = '0;
    logic signed [8:0] p_exp = '0;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t   sc_a[LANES], sc_w[LANES];
    logic [15:0] o_m, o_n0, r_m, r_n0;
    logic [7:0]  o_b;
    logic feed, take, busy, done;
    logic [15:0] a_m, a_n0;
    logic [7:0]  a_b;
    logic ahead;
    logic signed [ACC_W-1:0] acc[LANES];

    dgemm #(.LANES(LANES)) dut (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(p_exp),
        .busy(busy), .done(done),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    // ------------------------------------------------------------------ the vectors
    int ncase = 0;
    int cm[NCASE], ck[NCASE], cn[NCASE], cnb[NCASE], cpe[NCASE];
    int va[NCASE][MMAX][KMAX];
    int vsa[NCASE][MMAX][NBMAX];
    int vw[NCASE][KMAX][NMAX];
    int vsw[NCASE][NBMAX][NMAX];
    longint vacc[NCASE][MMAX][NMAX];

    function automatic void load();
        int fd, k;
        fd = $fopen("tb/vec_dgemm.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_dgemm.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", ncase);
        if (ncase != NCASE) begin
            $display("FAIL: the file has %0d cases, this bench expects %0d", ncase, NCASE);
            $fatal;
        end
        for (int c = 0; c < ncase; c++) begin
            k = $fscanf(fd, "%d %d %d %d %d\n", cm[c], ck[c], cn[c], cnb[c], cpe[c]);
            if (cm[c] > MMAX || ck[c] > KMAX || cn[c] > NMAX || cnb[c] > NBMAX) begin
                $display("FAIL: case %0d is bigger than the bench: M %0d K %0d N %0d blocks %0d", c, cm[c], ck[c], cn[c], cnb[c]);
                $fatal;
            end
            for (int m = 0; m < cm[c]; m++) for (int i = 0; i < ck[c]; i++) k = $fscanf(fd, "%d", va[c][m][i]);
            for (int m = 0; m < cm[c]; m++) for (int b = 0; b < cnb[c]; b++) k = $fscanf(fd, "%d", vsa[c][m][b]);
            for (int i = 0; i < ck[c]; i++) for (int n = 0; n < cn[c]; n++) k = $fscanf(fd, "%d", vw[c][i][n]);
            for (int b = 0; b < cnb[c]; b++) for (int n = 0; n < cn[c]; n++) k = $fscanf(fd, "%d", vsw[c][b][n]);
            for (int m = 0; m < cm[c]; m++) for (int n = 0; n < cn[c]; n++) k = $fscanf(fd, "%d", vacc[c][m][n]);
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0;

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int c = 0; c < ncase; c++) begin
            int cur_b, sets, waited, nadv, nfeed, last_ahead_ok;
            n_m = 16'(cm[c]);
            n_n = 16'(cn[c]);
            n_b = 8'(cnb[c]);
            p_exp = 9'(cpe[c]);
            cur_b = 0;
            sets  = 0;
            waited = 0;
            nadv  = 0;
            nfeed = 0;
            last_ahead_ok = 0;
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            while (done !== 1'b1 && waited < 200000) begin
                // THE ADDRESS PHASE. `ahead` must carry the coordinates of the NEXT feed, one clock before it, and
                // the last block of an element must send no address at all because there is nothing after it.
                if (ahead === 1'b1) begin
                    nadv++;
                    checks++;
                    if (int'(a_m) != int'(o_m) || int'(a_n0) != int'(o_n0)) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: case %0d address (%0d,%0d,%0d) does not belong to the feed (%0d,%0d)",
                                                  c, int'(a_m), int'(a_n0), int'(a_b), int'(o_m), int'(o_n0));
                    end
                    // TWO KINDS OF ADDRESS. During a feed it is the NEXT block. In the address state before the first
                    // feed of an element it is block nought, because there is no feed to ride on.
                    checks++;
                    if (int'(a_b) != ((feed === 1'b1) ? (int'(o_b) + 1) : 0)) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: case %0d address block %0d against feed block %0d (feed %b)",
                                                  c, int'(a_b), int'(o_b), feed);
                    end
                    last_ahead_ok++;
                end
                if (feed === 1'b1) begin
                    nfeed++;
                    cur_b = int'(o_b);
                    checks++;
                    if (cur_b < 0 || cur_b >= cnb[c]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: case %0d feed asked for block %0d of %0d", c, cur_b, cnb[c]);
                    end
                    // play the stores: the block `o_b` of row `o_m` of the first operand, of column `o_n0 + lane` of
                    // the second
                    for (int l = 0; l < LANES; l++) begin
                        for (int i = 0; i < BLOCK; i++) begin
                            ia[l][i] = payload_t'(va[c][int'(o_m)][cur_b*BLOCK + i]);
                            iw[l][i] = payload_t'(vw[c][cur_b*BLOCK + i][int'(o_n0) + l]);
                        end
                        sc_a[l] = scale_t'(vsa[c][int'(o_m)][cur_b]);
                        sc_w[l] = scale_t'(vsw[c][cur_b][int'(o_n0) + l]);
                    end
                end
                if (take === 1'b1) begin
                    sets++;
                    for (int l = 0; l < LANES; l++) begin
                        checks++;
                        if (longint'(acc[l]) !== vacc[c][int'(r_m)][int'(r_n0) + l]) begin
                            fails++;
                            if (fails <= 12)
                                $display("FAIL: case %0d [%0d][%0d] lane %0d got %0d want %0d",
                                         c, int'(r_m), int'(r_n0) + l, l, longint'(acc[l]),
                                         vacc[c][int'(r_m)][int'(r_n0) + l]);
                        end
                    end
                    checks++;
                    if (int'(r_m) >= cm[c]) begin fails++; $display("FAIL: case %0d take on row %0d", c, int'(r_m)); end
                end
                @(negedge clk);
                clocks++;
                waited++;
            end
            checks += 2;
            if (done !== 1'b1) begin fails++; $display("FAIL: case %0d never finished", c); end
            if (sets != (cm[c] * cn[c]) / LANES) begin
                fails++;
                $display("FAIL: case %0d took %0d element sets, want %0d", c, sets, (cm[c] * cn[c]) / LANES);
            end
            // every block of every element set sends one address, so the two counts agree exactly
            checks += 2;
            if (nfeed != sets * cnb[c]) begin
                fails++;
                $display("FAIL: case %0d fed %0d blocks, want %0d", c, nfeed, sets * cnb[c]);
            end
            if (nadv != nfeed) begin
                fails++;
                $display("FAIL: case %0d sent %0d addresses for %0d blocks", c, nadv, nfeed);
            end
            // the run is over; clear before the next case
            clr = 1'b1;
            @(negedge clk);
            clr = 1'b0;
            @(negedge clk);
        end

        if (fails == 0)
            $display(" PASS: dgemm %0d cases, %0d checks, 0 failures, %0d clocks, %0d and %0d blocks per element",
                     ncase, checks, clocks, cnb[0], cnb[1]);
        else
            $display("FAIL: dgemm %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
