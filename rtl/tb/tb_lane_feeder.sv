`timescale 1ns/1ps

// tb_lane_feeder: THE REAL STORE, THE REAL ADDRESS MACHINE, THE REAL SEQUENCER, ONE ENTIRE dW TENSOR.
//
// `tb_grad_walk` fed `dgemm` from arrays. This bench feeds it from a `tile_bank16` through `lane_feeder`: the records are
// written into the store at the addresses `dw_addr` computes, the sequencer asks for blocks, and the answers must be
// Python's gradient tensor. The only thing left played is that the store is written by the bench instead of by an
// encoder, and `tb_tile_encode` proves the encoder writes records of exactly this shape.
//
// THE ONE CLOCK OF `ahead`. The store registers its outputs, so the address issued on the `ahead` clock is answered on
// the `feed` clock. This bench checks that the data really is there on the feed clock: if the feeder were one clock late
// every answer would be off by a block and the very first element would fail.
//
// THE ADDRESSES. `dw_addr` computes the activation tile as `base_a + a_b*ng_a + (a_m >> 4)` and the gradient tile as
// `base_g + a_b*ng_g + (a_n0 >> 4)`, with the feature and class as the bank. The bench writes the records at exactly
// those addresses, so an answer that matches Python is also a proof that the map is the one the store was filled by.

module tb_lane_feeder
  import fpg4_pkg::*;
  ();

    localparam int LANES = 4;
    localparam int BLOCK = 16;
    localparam int MMAX  = 64;
    localparam int KMAX  = 128;
    localparam int NMAX  = 64;
    localparam int NBMAX = 8;
    localparam int NWR   = 256;
    localparam int GW    = 48;
    localparam int NWW   = 32;
    localparam int WOFFG = 20;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    int cM, cK, cN, cNB, cP;
    int va[MMAX][KMAX], vsa[MMAX][NBMAX];
    int vw[KMAX][NMAX], vsw[NBMAX][NMAX];
    int vacc[MMAX][NMAX];
    int vrec[NWR][BLOCK];

    // ---- the reduction
    logic start = 1'b0, busy, done, feed, ahead, take;
    logic [15:0] n_m = '0, n_n = '0, o_m, o_n0, a_m, a_n0, r_m, r_n0;
    logic [7:0]  n_b = '0, o_b, a_b;
    logic signed [8:0] p_exp = '0;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t   sc_a[LANES], sc_w[LANES];
    logic signed [47:0] acc[LANES];

    // ---- the store
    localparam int NT = 1024, TAW = 10;
    logic        wr_en = 1'b0, sc_en = 1'b0;
    logic [TAW-1:0] wr_tile = '0, sc_tile = '0;
    logic [3:0]  wr_bank = '0;
    payload_t    wr_block[BLOCK];
    scale_t      sc_code = '0;
    logic        row_en, quad_en;
    logic [15:0] row_tile, quad_tile;
    logic [3:0]  row_bank, quad_bank[LANES];
    payload_t    row_block[BLOCK], quad_vec[LANES][BLOCK];
    scale_t      row_scale, quad_scale;
    logic        row_valid, quad_valid;
    logic [15:0] dbg_ta, dbg_tg;
    logic [3:0]  dbg_ba, dbg_bg0;
    logic        dbg_issued;

    // THE STORE'S PARAMETERS ARE ITS DEPTH AND ITS ADDRESS WIDTH. A block is a fixed sixteen in the package; a
    // bench that passes a BLOCK parameter to a module that has none does not elaborate.
    tile_bank16 #(.NT(NT), .TAW(TAW)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_tile(wr_tile), .wr_bank(wr_bank), .wr_block(wr_block), .wr_msk(16'hffff),
        .sc_en(sc_en), .sc_tile(sc_tile), .sc_bank(wr_bank), .sc_code(sc_code),
        .row_en(row_en), .row_tile(TAW'(row_tile)), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(), .row_valid(row_valid),
        .col_en(1'b0), .col_tile('0), .col_nib('0), .col_block(), .col_scale(), .col_valid(),
        .quad_en(quad_en), .quad_tile(TAW'(quad_tile)), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .fl_en(1'b0), .fl_addr_a('0), .fl_addr_w('{default:'0}), .fl_blk_a(), .fl_sc_a(), .fl_blk_w(), .fl_sc_w());

    lane_feeder #(.BLOCK(BLOCK), .LANES(LANES)) u_feed (
        .clk(clk), .clr(clr), .start(start),
        .base_a(16'd0), .ng_a(16'(MMAX/16)), .base_g(16'd512), .ng_g(16'(NMAX/16)),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .row_en(row_en), .row_tile(row_tile), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_valid(row_valid),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .dbg_ta(dbg_ta), .dbg_ba(dbg_ba), .dbg_tg(dbg_tg), .dbg_bg0(dbg_bg0), .dbg_issued(dbg_issued));

    dgemm #(.LANES(LANES)) u_dg (
        .clk(clk), .clr(clr), .start(start), .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(p_exp), .hold(1'b0),
        .busy(busy), .done(done), .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    logic [GW-1:0] got[NWR][BLOCK];
    int checks = 0, fails = 0;

    initial begin
        int fd, k;

        fd = $fopen("tb/vec_grad_walk.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_grad_walk.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d\n", cM, cK, cN, cNB, cP);
        for (int m = 0; m < cM; m++) for (int j = 0; j < cK; j++) k = $fscanf(fd, "%d", va[m][j]);
        for (int m = 0; m < cM; m++) for (int b = 0; b < cNB; b++) k = $fscanf(fd, "%d", vsa[m][b]);
        for (int j = 0; j < cK; j++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vw[j][n]);
        for (int b = 0; b < cNB; b++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vsw[b][n]);
        for (int m = 0; m < cM; m++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vacc[m][n]);
        for (int r = 0; r < NWR; r++) for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vrec[r][i]);
        $fclose(fd);
        $display("NOTE lane_feeder case: M %0d K %0d N %0d blocks %0d point %0d", cM, cK, cN, cNB, cP);

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- fill the store at the addresses `dw_addr` computes
        for (int m = 0; m < cM; m++) begin
            for (int b = 0; b < cNB; b++) begin
                @(negedge clk);
                wr_en   = 1'b1;
                wr_tile = TAW'(16'(0) + 32'(b) * 32'(MMAX/16) + 32'(m >> 4));
                wr_bank = 4'(m);
                for (int i = 0; i < BLOCK; i++) wr_block[i] = payload_t'(va[m][b*BLOCK + i]);
                sc_en   = 1'b1;
                sc_tile = wr_tile;
                sc_code = scale_t'(vsa[m][b]);
            end
        end
        for (int n = 0; n < cN; n++) begin
            for (int b = 0; b < cNB; b++) begin
                @(negedge clk);
                wr_en   = 1'b1;
                wr_tile = TAW'(16'(512) + 32'(b) * 32'(NMAX/16) + 32'(n >> 4));
                wr_bank = 4'(n);
                for (int i = 0; i < BLOCK; i++) wr_block[i] = payload_t'(vw[b*BLOCK + i][n]);
                sc_en   = 1'b1;
                sc_tile = wr_tile;
                sc_code = scale_t'(vsw[b][n]);
            end
        end
        @(negedge clk);
        wr_en = 1'b0;
        sc_en = 1'b0;
        $display("NOTE lane_feeder store: %0d activation records and %0d gradient records written",
                 cM*cNB, cN*cNB);

        // ---- the reduction, reading every operand out of the store
        n_m = 16'(cM); n_n = 16'(cN); n_b = 8'(cNB); p_exp = 9'(cP);
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        while (busy !== 1'b1) @(negedge clk);
        begin
            int c;
            c = 0;
            while (done !== 1'b1 && c < 400000) begin
                if (take === 1'b1)
                    for (int l = 0; l < LANES; l++)
                        got[(int'(r_m)/BLOCK)*cN + int'(r_n0) + l][int'(r_m)%BLOCK] = GW'(acc[l]);
                c++;
                @(negedge clk);
            end
            $display("NOTE lane_feeder: the reduction took %0d clocks", c);
        end
        checks += 2;
        if (done !== 1'b1) begin fails++; $display("FAIL: the reduction never finished"); end

        // ---- every answer against the reference
        for (int m = 0; m < cM; m++) begin
            for (int n = 0; n < cN; n++) begin
                checks++;
                if (longint'($signed(got[(m/BLOCK)*cN + n][m % BLOCK])) !== longint'(vacc[m][n])) begin
                    fails++;
                    if (fails <= 10)
                        $display("FAIL: gradient [%0d][%0d] is %0d, python %0d", m, n,
                                 longint'($signed(got[(m/BLOCK)*cN + n][m % BLOCK])), vacc[m][n]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: lane_feeder %0d by %0d gradient from the store, %0d checks, 0 failures", cM, cN, checks);
        else
            $display("FAIL: lane_feeder %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
