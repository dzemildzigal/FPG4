`timescale 1ns/1ps

// tb_da_addr: the `dA` address generator, checked at the join and against Python's own accumulators.
//
// WHAT THE BENCH IS. Case 1 of `rtl/tb/vec_dgemm.txt` is `dA` of a hidden layer: M 128 images, K 64 classes, N 64
// features, four blocks of sixteen, at point 48. The codes, the scales and the 8,192 expected accumulators come from one
// run of `fixp_train.backward_fp4` through the recording wrapper in `python/dgemm_vectors.py`.
//
// THE BENCH FEEDS THE SEQUENCER ITSELF, from its own expression over the sequencer's own coordinates, and it CHECKS the
// generator's outputs on every `ahead` beat against a second, independent expression. A bench that feeds through its own
// device under test cannot see a wrong address.
//
// THE FOUR CHECKS AT THE JOIN.
//
//   1  every accumulator of all M by N equals Python's, at full 48 bit width. A record taken from the wrong bank or the
//      wrong position sums different products, so this is the check an addressing mistake cannot survive.
//   2  the generator's four addresses equal the bench's own expression, on every address beat.
//   3  `take` rises M * N / LANES times.
//   4  the file's scales are constant where the tile layout requires it: the gradient's scales inside a block of
//      sixteen IMAGES, and the weight's inside a group of sixteen FEATURES. One scale per tile, so a tensor whose
//      scales vary inside a tile cannot be stored as tiles at all.
//
// THE SECOND INSTANCE IS THE ONE THAT SEPARATES THE TWO GROUP COUNTS. In case 1 the two counts are both four, because
// the classes and the features are both sixty four, so a generator that used the wrong one would pass every check above.
// `u_unit` therefore drives the same block from bench-owned coordinates with `groups_z` three and `groups_w` five, and
// checks the formula directly. A DUT's output is never driven by the bench (that is a fault with its own name).

module tb_da_addr
  import fpg4_pkg::*;
  ();

    localparam int LANES  = 4;
    localparam int MMAX   = 128;
    localparam int KMAX   = 64;
    localparam int NMAX   = 64;
    localparam int NBMAX  = 4;
    localparam int BASE_Z = 0;
    localparam int BASE_W = 32;             // past the gradient tensor's 32 tiles, so the base must be used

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

    // the generator under test, on the sequencer's own coordinates
    logic [15:0] base_z = 16'(BASE_Z), ng_z = 16'd4;
    logic [15:0] base_w = 16'(BASE_W), ng_w = 16'd4;
    logic [15:0] z_tile, w_tile;
    logic [3:0]  z_pos, w_bank[LANES];

    da_addr #(.LANES(LANES)) u_addr (
        .clk(clk), .clr(clr), .start(start),
        .base_z(base_z), .ng_z(ng_z), .base_w(base_w), .ng_w(ng_w),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .z_tile(z_tile), .z_pos(z_pos), .w_tile(w_tile), .w_bank(w_bank));

    dgemm #(.LANES(LANES)) u_seq (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(p_exp),
        .busy(busy), .done(done),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    // the second instance, driven by the bench, with the two group counts deliberately different
    logic        u_clr = 1'b1, u_start = 1'b0, u_ahead = 1'b0;
    logic [15:0] u_a_m = '0, u_a_n0 = '0;
    logic [7:0]  u_a_b = '0;
    logic [15:0] u_base_z = 16'd7, u_ng_z = 16'd3, u_base_w = 16'd40, u_ng_w = 16'd5;
    logic [15:0] u_z_tile, u_w_tile;
    logic [3:0]  u_z_pos, u_w_bank[LANES];

    da_addr #(.LANES(LANES)) u_unit (
        .clk(clk), .clr(u_clr), .start(u_start),
        .base_z(u_base_z), .ng_z(u_ng_z), .base_w(u_base_w), .ng_w(u_ng_w),
        .ahead(u_ahead), .a_m(u_a_m), .a_n0(u_a_n0), .a_b(u_a_b),
        .z_tile(u_z_tile), .z_pos(u_z_pos), .w_tile(u_w_tile), .w_bank(u_w_bank));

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
            int lm, lk, ln, lb, lp, skip;
            k = $fscanf(fd, "%d %d %d %d %d\n", lm, lk, ln, lb, lp);
            if (c == 1) begin
                cm = lm; ck = lk; cn = ln; cnb = lb; cpe = lp;
                if (cm > MMAX || ck > KMAX || cn > NMAX || cnb > NBMAX) begin
                    $display("FAIL: case 1 is bigger than the bench: M %0d K %0d N %0d blocks %0d", cm, ck, cn, cnb);
                    $fatal;
                end
                for (int m = 0; m < lm; m++) for (int i = 0; i < lk; i++) k = $fscanf(fd, "%d", va[m][i]);
                for (int m = 0; m < lm; m++) for (int b = 0; b < lb; b++) k = $fscanf(fd, "%d", vsa[m][b]);
                for (int i = 0; i < lk; i++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vw[i][n]);
                for (int b = 0; b < lb; b++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vsw[b][n]);
                for (int m = 0; m < lm; m++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", vacc[m][n]);
            end else begin
                // case 0 belongs to the `dW` bench. Skip its arrays with counts from its own header.
                for (int m = 0; m < lm; m++) for (int i = 0; i < lk; i++) k = $fscanf(fd, "%d", skip);
                for (int m = 0; m < lm; m++) for (int b = 0; b < lb; b++) k = $fscanf(fd, "%d", skip);
                for (int i = 0; i < lk; i++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
                for (int b = 0; b < lb; b++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
                for (int m = 0; m < lm; m++) for (int n = 0; n < ln; n++) k = $fscanf(fd, "%d", skip);
            end
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0, takes = 0;

    initial begin
        load();
        // RELEASE THE CLEAR. It comes up high, and a bench that never releases it starts a sequencer that is held in
        // reset: nought element sets taken, and every address check passes because the sequencer never leaves its first
        // state.
        repeat (4) @(negedge clk);
        clr = 1'b0;
        checks += 2;
        if (cm / 16 * (ck / 16) != 32) begin
            fails++; $display("FAIL: the gradient tensor is %0d tiles, the bench expects 32", cm/16 * (ck/16));
        end
        if ((ck / 16) * (cn / 16) != 16) begin
            fails++; $display("FAIL: the weight copy is %0d tiles, the bench expects 16", (ck/16) * (cn/16));
        end

        // CHECK 4: a tile holds one scale. The gradient's scales must be constant inside a block of sixteen IMAGES,
        // and the weight's inside a group of sixteen FEATURES.
        for (int b = 0; b < cnb; b++) begin
            for (int g = 0; g < cm / 16; g++) begin
                checks++;
                for (int m = 1; m < 16; m++) begin
                    if (vsa[g*16 + m][b] != vsa[g*16][b]) begin
                        fails++;
                        $display("FAIL: gradient scale at image %0d block %0d is %0d and its tile's is %0d",
                                 g*16 + m, b, vsa[g*16 + m][b], vsa[g*16][b]);
                        break;
                    end
                end
            end
            for (int g = 0; g < cn / 16; g++) begin
                checks++;
                for (int n = 1; n < 16; n++) begin
                    if (vsw[b][g*16 + n] != vsw[b][g*16]) begin
                        fails++;
                        $display("FAIL: weight scale at feature %0d block %0d is %0d and its tile's is %0d",
                                 g*16 + n, b, vsw[b][g*16 + n], vsw[b][g*16]);
                        break;
                    end
                end
            end
        end

        // the second instance: three triples that separate the two group counts
        u_clr = 1'b0;
        @(negedge clk);
        u_start = 1'b1;
        @(negedge clk);
        u_start = 1'b0;
        for (int t = 0; t < 6; t++) begin
            int tm, tn, tb;
            tm  = (t * 37) % 128;
            tn  = ((t * 12) % 64) & ~3;
            tb  = t % 4;
            u_ahead = 1'b1;
            u_a_m   = 16'(tm);
            u_a_n0  = 16'(tn);
            u_a_b   = 8'(tb);
            #1;                                   // let the combinational outputs settle before they are read
            checks += 2 + LANES;
            if (int'(u_z_tile) != 7 + (tm >> 4) * 3 + tb) begin
                fails++;
                $display("FAIL: unit gradient tile %0d, the bench says %0d (image %0d block %0d)",
                         int'(u_z_tile), 7 + (tm >> 4) * 3 + tb, tm, tb);
            end
            if (int'(u_z_pos) != (tm & 15)) begin
                fails++;
                $display("FAIL: unit gradient position %0d, the bench says %0d", int'(u_z_pos), tm & 15);
            end
            if (int'(u_w_tile) != 40 + tb * 5 + (tn >> 4)) begin
                fails++;
                $display("FAIL: unit weight tile %0d, the bench says %0d (feature %0d block %0d)",
                         int'(u_w_tile), 40 + tb * 5 + (tn >> 4), tn, tb);
            end
            for (int l = 0; l < LANES; l++) begin
                if (int'(u_w_bank[l]) != ((tn + l) & 15)) begin
                    fails++;
                    $display("FAIL: unit weight bank %0d is %0d, the bench says %0d", l, int'(u_w_bank[l]), (tn + l) & 15);
                end
            end
            u_ahead = 1'b0;
            @(negedge clk);
        end

        repeat (2) @(negedge clk);

        n_m   = 16'(cm);
        n_n   = 16'(cn);
        n_b   = 8'(cnb);
        p_exp = 9'(cpe);

        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (done !== 1'b1 && clocks < 400000) begin
            // CHECK 2: the addresses, against the bench's own expression over the same coordinates
            if (ahead === 1'b1) begin
                checks += 2 + LANES;
                if (int'(z_tile) != BASE_Z + (int'(a_m) >> 4) * (ck / 16) + int'(a_b)) begin
                    fails++;
                    $display("FAIL: gradient tile %0d, the bench says %0d (image %0d block %0d)",
                             int'(z_tile), BASE_Z + (int'(a_m) >> 4) * (ck / 16) + int'(a_b), int'(a_m), int'(a_b));
                end
                if (int'(z_pos) != (int'(a_m) & 15)) begin
                    fails++;
                    $display("FAIL: gradient position %0d, the bench says %0d (image %0d)",
                             int'(z_pos), int'(a_m) & 15, int'(a_m));
                end
                if (int'(w_tile) != BASE_W + int'(a_b) * (cn / 16) + (int'(a_n0) >> 4)) begin
                    fails++;
                    $display("FAIL: weight tile %0d, the bench says %0d (feature %0d block %0d)",
                             int'(w_tile), BASE_W + int'(a_b) * (cn / 16) + (int'(a_n0) >> 4), int'(a_n0), int'(a_b));
                end
                for (int l = 0; l < LANES; l++) begin
                    if (int'(w_bank[l]) != ((int'(a_n0) + l) & 15)) begin
                        fails++;
                        $display("FAIL: weight bank %0d is %0d, the bench says %0d", l, int'(w_bank[l]), (int'(a_n0) + l) & 15);
                    end
                end
            end
            // THE BENCH FEEDS THE SEQUENCER ITSELF: dZ of image `o_m` over sixteen classes, and W over the same classes
            // for the four features `o_n0 + lane`.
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
                // CHECK 1: the four accumulators of this element set, against Python
                for (int l = 0; l < LANES; l++) begin
                    checks++;
                    if (longint'(acc[l]) !== vacc[int'(r_m)][int'(r_n0) + l]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: dA[%0d][%0d] is %0d, Python says %0d",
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
            $display(" PASS: da_addr M %0d K %0d N %0d blocks %0d, %0d checks, 0 failures, %0d accumulators, %0d clocks",
                     cm, ck, cn, cnb, checks, cm * cn, clocks);
        end else begin
            $display("FAIL: da_addr %0d failures of %0d checks", fails, checks);
        end
        $finish;
    end

endmodule
