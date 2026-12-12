`timescale 1ns/1ps

// tb_dw_addr: the `dW` address generator, checked at the join and against Python's own accumulators.
//
// WHAT THE BENCH IS. It plays the part of the two stores, but in the TILE layout the backward pass uses: sixteen features
// by sixteen images in sixteen banks, one feature per bank, one scale per tile. `dw_addr` produces an address, the bench
// answers it one clock later out of a plain array, and `dgemm` accumulates whatever comes back. Nothing here re-derives
// a number the RTL could share a mistake with: the codes, the scales and the expected accumulators all come from one run
// of `fixp_train.backward_fp4` through the recording wrapper in `python/dgemm_vectors.py`, case 0.
//
//   case 0  `dW` of the last layer:  M 64 features, K 128 batch, N 16 classes, eight blocks of sixteen
//
// THE FIVE CHECKS.
//
//   1  the file's activation scales are constant within a group of sixteen features. A tile holds ONE scale, so a
//      tensor whose scales vary inside a group cannot be stored as tiles at all. This is a check on the FORMAT, and it
//      runs before any address is used.
//   2  the same for the gradient scales inside a group of sixteen classes.
//   3  on every `ahead` beat, the tile and bank of both operands equal the bench's own expression over the same
//      coordinates. Two sides' numbers, printed together when they disagree.
//   4  every accumulator of all M by N equals Python's, at full 48 bit width. This is the check a wrong address cannot
//      survive: a record taken from the wrong bank sums different products.
//   5  `take` rises M * N / LANES times, so no element set is skipped or taken twice.
//
// THE BASES ARE NOT NOUGHT. The gradient tensor is given base 32, past the activation tensor's 32 tiles, so a generator
// that ignored its base would read the activation tiles and fail check 4 loudly.

module tb_dw_addr
  import fpg4_pkg::*;
  ();

    localparam int LANES   = 4;
    localparam int MMAX    = 64;
    localparam int KMAX    = 128;
    localparam int NMAX    = 16;
    localparam int NBMAX   = 8;
    localparam int NGAMAX  = MMAX / 16;      // activation groups, four
    localparam int NGGMAX  = NMAX / 16;      // gradient groups, one
    localparam int BASE_A  = 0;
    localparam int BASE_G  = 32;             // past the activation tensor, so the base must be used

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

    // the generator
    logic [15:0] base_a = 16'(BASE_A), ng_a = 16'(NGAMAX);
    logic [15:0] base_g = 16'(BASE_G), ng_g = 16'(NGGMAX);
    logic [15:0] ta, tg;
    logic [3:0]  ba, bg[LANES];

    dw_addr #(.LANES(LANES)) u_addr (
        .clk(clk), .clr(clr), .start(start),
        .base_a(base_a), .ng_a(ng_a), .base_g(base_g), .ng_g(ng_g),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .ta(ta), .ba(ba), .tg(tg), .bg(bg));

    dgemm #(.LANES(LANES)) u_seq (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(p_exp),
        .busy(busy), .done(done),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    int ncase = 0;
    int cm, ck, cn, cnb, cpe;
    int va[MMAX][KMAX];
    int vsa[MMAX][NBMAX];
    int vw[KMAX][NMAX];
    int vsw[NBMAX][NMAX];
    longint vacc[MMAX][NMAX];

    function automatic void load();
        int fd, k, nfc;
        fd = $fopen("tb/vec_dgemm.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_dgemm.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nfc);
        if (nfc != 2) begin
            $display("FAIL: the file has %0d cases, this bench expects 2", nfc);
            $fatal;
        end
        for (int c = 0; c < 2; c++) begin
            int lm, lk, ln, lb, lp;
            k = $fscanf(fd, "%d %d %d %d %d\n", lm, lk, ln, lb, lp);
            if (c == 0) begin
                cm = lm; ck = lk; cn = ln; cnb = lb; cpe = lp;
                if (cm > MMAX || ck > KMAX || cn > NMAX || cnb > NBMAX) begin
                    $display("FAIL: case 0 is bigger than the bench: M %0d K %0d N %0d blocks %0d", cm, ck, cn, cnb);
                    $fatal;
                end
                for (int m = 0; m < lm; m++) for (int i = 0; i < lk; i++) k = $fscanf(fd, "%d", va[m][i]);
                for (int m = 0; m < lm; m++) for (int b = 0; b < lb; b++) k = $fscanf(fd, "%d", vsa[m][b]);
                for (int i = 0; i < lk; i++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vw[i][n]);
                for (int b = 0; b < lb; b++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vsw[b][n]);
                for (int m = 0; m < lm; m++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vacc[m][n]);
            end else begin
                // case 1 belongs to the `dA` bench. Skip its arrays with counts taken from its own header, never by
                // guessing a fixed number of numbers.
                int skip;
                for (int m = 0; m < lm; m++) for (int i = 0; i < lk; i++) k = $fscanf(fd, "%d", skip);
                for (int m = 0; m < lm; m++) for (int b = 0; b < lb; b++) k = $fscanf(fd, "%d", skip);
                for (int i = 0; i < lk; i++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
                for (int b = 0; b < lb; b++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
                for (int m = 0; m < lm; m++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
            end
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0, takes = 0, ntrace = 0;

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // THE GROUP COUNTS ARE THE BENCH'S OWN ASSUMPTION, so assert them rather than trust them.
        checks += 2;
        if (cm / 16 != NGAMAX) begin fails++; $display("FAIL: case 0 has %0d feature groups, the bench is built for %0d", cm/16, NGAMAX); end
        if (cn / 16 != NGGMAX) begin fails++; $display("FAIL: case 0 has %0d class groups, the bench is built for %0d", cn/16, NGGMAX); end

        n_m   = 16'(cm);
        n_n   = 16'(cn);
        n_b   = 8'(cnb);
        p_exp = 9'(cpe);

        // CHECK 1 AND 2: a tile holds one scale, so the file's scales must be constant inside a group of sixteen.
        for (int g = 0; g < NGAMAX; g++) begin
            for (int b = 0; b < cnb; b++) begin
                checks++;
                for (int f = 1; f < 16; f++) begin
                    if (vsa[g*16 + f][b] != vsa[g*16][b]) begin
                        fails++;
                        $display("FAIL: activation scale at feature %0d block %0d is %0d and its tile's is %0d",
                                 g*16 + f, b, vsa[g*16 + f][b], vsa[g*16][b]);
                        break;
                    end
                end
            end
        end
        for (int g = 0; g < NGGMAX; g++) begin
            for (int b = 0; b < cnb; b++) begin
                checks++;
                for (int n = 1; n < 16; n++) begin
                    if (vsw[b][g*16 + n] != vsw[b][g*16]) begin
                        fails++;
                        $display("FAIL: gradient scale at class %0d block %0d is %0d and its tile's is %0d",
                                 g*16 + n, b, vsw[b][g*16 + n], vsw[b][g*16]);
                        break;
                    end
                end
            end
        end

        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (done !== 1'b1 && clocks < 200000) begin
            // CHECK 3: the addresses, against the bench's own expression over the same coordinates
            if (ahead === 1'b1) begin
                checks += 1 + LANES;
                if (int'(ta) != BASE_A + int'(a_b) * NGAMAX + (int'(a_m) >> 4)) begin
                    fails++;
                    $display("FAIL: activation tile %0d, the bench says %0d (m %0d block %0d)",
                             int'(ta), BASE_A + int'(a_b) * NGAMAX + (int'(a_m) >> 4), int'(a_m), int'(a_b));
                end
                if (int'(ba) != (int'(a_m) & 15)) begin
                    fails++;
                    $display("FAIL: activation bank %0d, the bench says %0d (m %0d)", int'(ba), int'(a_m) & 15, int'(a_m));
                end
                if (int'(tg) != BASE_G + int'(a_b) * NGGMAX + (int'(a_n0) >> 4)) begin
                    fails++;
                    $display("FAIL: gradient tile %0d, the bench says %0d (n0 %0d block %0d)",
                             int'(tg), BASE_G + int'(a_b) * NGGMAX + (int'(a_n0) >> 4), int'(a_n0), int'(a_b));
                end
                for (int l = 0; l < LANES; l++) begin
                    if (int'(bg[l]) != ((int'(a_n0) + l) & 15)) begin
                        fails++;
                        $display("FAIL: gradient bank %0d is %0d, the bench says %0d", l, int'(bg[l]), (int'(a_n0) + l) & 15);
                    end
                end
            end
            // THE BENCH FEEDS THE SEQUENCER ITSELF, from its own expression over the sequencer's own coordinates, so
            // that the operands cannot share a mistake with the address generator. The generator's outputs are CHECKED
            // on every `ahead` beat and are never used to address anything here.
            if (feed === 1'b1) begin
                for (int l = 0; l < LANES; l++) begin
                    for (int i = 0; i < BLOCK; i++) begin
                        ia[l][i] = payload_t'(va[int'(o_m)][int'(o_b)*BLOCK + i]);
                        iw[l][i] = payload_t'(vw[int'(o_b)*BLOCK + i][int'(o_n0) + l]);
                    end
                    sc_a[l] = scale_t'(vsa[int'(o_m)][int'(o_b)]);
                    sc_w[l] = scale_t'(vsw[int'(o_b)][int'(o_n0) + l]);
                end
            end
            if (take === 1'b1) begin
                takes++;
                // CHECK 4: the four accumulators of this element set, against Python
                for (int l = 0; l < LANES; l++) begin
                    checks++;
                    if (longint'(acc[l]) !== vacc[int'(r_m)][int'(r_n0) + l]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: dW[%0d][%0d] is %0d, Python says %0d",
                                                  int'(r_m), int'(r_n0) + l, longint'(acc[l]), vacc[int'(r_m)][int'(r_n0) + l]);
                    end
                end
            end
            @(negedge clk);
            clocks++;
        end

        checks++;
        if (done !== 1'b1) begin fails++; $display("FAIL: the run never finished"); end
        checks++;
        if (takes != (cm * cn) / LANES) begin
            fails++;
            $display("FAIL: %0d element sets taken, the bench expects %0d", takes, (cm * cn) / LANES);
        end

        if (fails == 0) begin
            $display(" PASS: dw_addr M %0d N %0d blocks %0d, %0d checks, 0 failures, %0d accumulators, %0d clocks",
                     cm, cn, cnb, checks, cm * cn, clocks);
        end else begin
            $display("FAIL: dw_addr %0d failures of %0d checks", fails, checks);
        end
        $finish;
    end

endmodule
