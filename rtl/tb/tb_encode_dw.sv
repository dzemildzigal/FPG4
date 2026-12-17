`timescale 1ns/1ps

// tb_encode_dw: ONE LAYER'S WHOLE WEIGHT STAGE, the way `backward_fp4` runs it, with the store's write side driven by the
// real encoder.
//
// `tb_lane_feeder` proved the store's READ side and the lanes; it wrote the records by hand. This bench writes them the
// only way the machine will: `tile_encode` takes the sixteen integers of a tile, chooses the scale code, rounds the
// payloads, and pushes sixteen records plus one scale through its own write port into `tile_bank16`. Then the same
// `lane_feeder` and `dgemm` produce the gradient.
//
// THE OPERAND SOURCE. `tile_encode` reads its window from a memory port (`win_en`, `win_blk`, `win_pos`, `win_vec`,
// `win_valid`). In the machine that memory is the forward pass's tile store; here the bench answers the port
// combinationally from the fixture's integers, which stands exactly where a proven block stands and plays nothing.
//
// THE TWO OPERANDS AND THEIR POINTS (fixture header, from `python/encode_dw_vectors.py`):
//
//   A   128 images by 64 features at point 42   -> 8 blocks by 4 groups = 32 tiles at base 0
//   dZ  128 images by 16 classes at point 38    -> 8 blocks by 1 group  =  8 tiles at base 512
//   dW  64 features by 12 classes at point 58   -> 4 blocks by 12 classes = 48 records
//
// A DRAW IS OFF ON BOTH SIDES. The reference encodes with `rng = None`, the nearest payload; `tile_encode` runs
// `STOCH = 0`, the nearest payload. With a draw on the two cannot be bit-identical by construction (ADR-035).
//
// THE READBACK SHARES THE ROW PORT. The bench reads every tile back to check what the encoder stored, and `lane_feeder`
// owns the same port during the reduction. Both never want it at once: the readback happens before the reduction starts,
// so a mux on the two requests is enough, and it is written out here so nobody has to guess.

module tb_encode_dw
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16;
    localparam int LANES = 4;
    localparam int DW = 40, AW = 6, BAW = 3, GAW = 2;
    localparam int GW = 48;                     // the reduction's answer width
    localparam int TAW = 10;
    localparam int NT  = 1024;
    localparam int MMAX = 64, KMAX = 128, CMAX = 16;
    localparam int GA = 4;                      // A's groups along the features
    localparam int GZ = 1;                      // dZ's groups along the classes
    localparam int GBS = 512;                   // the gradient tensor's base tile

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the fixture
    int cR, cC, cP_A, cnbA, cngA, cZr, cZc, cP_Z, cnbZ, cnOut;
    int cP_G, cM, cNOut, cNgA, cNgW;
    // A FIXTURE IS AS LARGE AS ITS CONTAINER (docs/rtl-plan.md, faults 106, 172, 182). A's integers reach 2^37, which
    // an `int` truncates to a value no block ever saw; the codes are four bits and the answer needs nineteen.
    longint vA[KMAX][MMAX], vAc[KMAX][MMAX];
    longint vZA[KMAX][CMAX], vZAc[KMAX][CMAX];
    int     vASc[64], vZSc[64];
    longint vDW[MMAX][CMAX];
    int vNRec;

    // ---- the encoder
    logic start = 1'b0, busy, done;
    logic signed [8:0] p_exp = '0;
    logic [GAW:0] n_groups = '0;
    logic [BAW:0] n_blocks = '0;
    logic [TAW-1:0] base = '0;
    logic win_en;
    logic [BAW-1:0] win_blk;
    logic [AW-1:0] win_pos;
    logic signed [DW-1:0] win_vec_q[BLOCK];
    logic                 win_valid_q = 1'b0;
    logic tw_en, tw_sc_en;
    logic [15:0] tw_msk;    // the rectifier's mask travels with the record (5.131)
    logic        tw_msk_en;
    logic [TAW-1:0] tw_tile;
    logic [3:0] tw_bank;
    payload_t tw_block[BLOCK];
    scale_t tw_sc_code;
    logic [31:0] tiles, clips;

    logic         win_sel = 1'b0;               // 0 answers from A, 1 from dZ

    // THE WINDOW IS A REGISTERED MEMORY PORT, and a bench that answers it combinationally is one clock early. The
    // encoder is proven against `tile_mem_bank5`, whose `col_en` is answered on the NEXT clock with `col_valid` high
    // (docs/rtl-plan.md, fault 181). This mirrors that exactly: request in, data and valid one clock later.
    always_ff @(posedge clk) begin
        for (int i = 0; i < BLOCK; i++) begin
            if (win_sel == 1'b0) win_vec_q[i] <= DW'(vA[int'(win_blk) * BLOCK + i][int'(win_pos)]);
            else                 win_vec_q[i] <= DW'(vZA[int'(win_blk) * BLOCK + i][int'(win_pos)]);
        end
        win_valid_q <= win_en;
    end

    // ---- THE ENCODER AND THE MAXIMUM UNIT, WHICH LIVE IN `enc_share` IN THE CHIP. The bench attaches one of each
    // the way the top does: the encoder reads the tile encoder's ports and answers them; the maximum unit does the same.
    logic signed [ACC_W-1:0]  enc_v[BLOCK];
    logic                     enc_vs[BLOCK];
    logic signed [ACC_W-1:0]  enc_amax, amax_mag;
    logic                     enc_start, enc_up, enc_amax_ok, enc_clip, enc_done;
    logic signed [8:0]        enc_p_exp;
    payload_t                 enc_p[BLOCK];
    scale_t                   enc_scale;
    logic                     amax_start, amax_valid, amax_last, amax_done;
    logic signed [ACC_W-1:0]  amax_v[4];


    enc_block #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .STOCH(1'b0)) u_eblock (
        .clk(clk), .clr(clr), .seed_bus(32'd0), .p_exp(enc_p_exp), .start(enc_start), .up(enc_up),
        .v(enc_v), .vs(enc_vs), .amax(enc_amax), .amax_ok(enc_amax_ok), .amax_take(),
        .p(enc_p), .scale(enc_scale), .clip(enc_clip), .nan(), .done(enc_done), .draw_dbg());

    logic signed [ACC_W-1:0] amax_mag_now[4];
    amax16p #(.UNITS(4)) u_amax (
        .clk(clk), .clr(clr), .start(amax_start), .in_valid(amax_valid), .in_last(amax_last),
        .v(amax_v), .mag_now_o(amax_mag_now), .mag(amax_mag), .done(amax_done));

    tile_encode #(.DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW)) u_enc (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(1'b1),
        .n_groups(n_groups), .n_blocks(n_blocks), .base(base),
        .busy(busy), .done(done),
        .win_en(win_en), .win_blk(win_blk), .win_pos(win_pos), .win_vec(win_vec_q), .win_row_vec(win_vec_q), .win_row_mode(1'b0), .win_valid(win_valid_q),
        .tw_en(tw_en), .tw_tile(tw_tile), .tw_bank(tw_bank), .tw_block(tw_block),
        .tw_msk_en(tw_msk_en), .tw_msk(tw_msk),
        .tw_sc_en(tw_sc_en), .tw_sc_code(tw_sc_code),
        .tiles(tiles), .clips(clips),
        .enc_start_o(enc_start), .enc_p_exp_o(enc_p_exp), .enc_up_o(enc_up),
        .enc_v_o(enc_v), .enc_vs_o(enc_vs), .enc_amax_o(enc_amax), .enc_amax_ok_o(enc_amax_ok),
        .enc_p_i(enc_p), .enc_scale_i(enc_scale), .enc_clip_i(enc_clip), .enc_done_i(enc_done),
        .amax_start_o(amax_start), .amax_valid_o(amax_valid), .amax_last_o(amax_last), .amax_v_o(amax_v),
        .amax_mag_i(amax_mag), .amax_done_i(amax_done), .amax_mag_now_i(amax_mag_now));

    // ---- the store: written by the encoder, read back by the bench, then read by the lanes
    logic [TAW-1:0] wr_tile, sc_tile;
    logic [3:0]  wr_bank;
    payload_t    wr_block[BLOCK];
    scale_t      sc_code;
    logic        row_en, quad_en;
    logic [15:0] row_tile, quad_tile;
    logic [3:0]  row_bank, quad_bank[LANES];
    payload_t    row_block[BLOCK], quad_vec[LANES][BLOCK];
    scale_t      row_scale, quad_scale;
    logic        row_valid, quad_valid;
    logic [15:0] row_msk_x;
  // the mask the store answers with the record

    // the bench's readback request, live only before the reduction
    logic        rb_en = 1'b0;
    logic [TAW-1:0] rb_tile = '0;
    logic [3:0]  rb_bank = '0;
    // the feeder's request
    logic        fd_row_en;
    logic [15:0] fd_row_tile;
    logic [3:0]  fd_row_bank;

    assign row_en   = rb_en | fd_row_en;
    assign row_tile = rb_en ? 16'(rb_tile) : fd_row_tile;
    assign row_bank = rb_en ? rb_bank : fd_row_bank;

    tile_bank16 #(.NT(NT), .TAW(TAW)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(tw_en), .wr_tile(tw_tile), .wr_bank(tw_bank), .wr_block(tw_block), .wr_msk(tw_msk),
        .wr_scale(tw_sc_code),
        .row_en(row_en), .row_tile(TAW'(row_tile)), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk_x), .row_valid(row_valid),
        .col_en(1'b0), .col_tile('0), .col_nib('0), .col_block(), .col_scale(), .col_valid(),
        .quad_en(quad_en), .quad_tile(TAW'(quad_tile)), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid));

    // ---- the lanes and the reduction
    logic dg_start = 1'b0, dg_busy, dg_done, feed, ahead, take;
    logic [15:0] n_m = '0, n_n = '0, o_m, o_n0, a_m, a_n0, r_m, r_n0;
    logic [7:0]  n_b = '0, o_b, a_b;
    logic signed [8:0] dg_p = '0;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t   sc_a[LANES], sc_w[LANES];
    logic signed [47:0] acc[LANES];

    lane_feeder #(.BLOCK(BLOCK), .LANES(LANES)) u_feed (
        .clk(clk), .clr(clr), .start(dg_start),
        .base_a(16'd0), .ng_a(16'(GA)), .base_g(16'(GBS)), .ng_g(16'(GZ)),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .row_en(fd_row_en), .row_tile(fd_row_tile), .row_bank(fd_row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_valid(row_valid),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .dbg_ta(), .dbg_ba(), .dbg_tg(), .dbg_bg0(), .dbg_issued());

    dgemm #(.LANES(LANES)) u_dg (
        .clk(clk), .clr(clr), .start(dg_start), .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(dg_p), .hold(1'b0),
        .busy(dg_busy), .done(dg_done), .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    int checks = 0, fails = 0;

    // THE TRANSPORT, PRINTED AS IT HAPPENS (docs/rtl-plan.md, fault 159: a bench for a transport prints the transport).
    // Six writes and six scales are enough to see whether the encoder names the tile the bench reads back.
    int wr_seen = 0, sc_seen = 0;
    always @(posedge clk) begin
        if (tw_en === 1'b1 && wr_seen < 6) begin
            wr_seen <= wr_seen + 1;
            $display("NOTE write %0d: tile %0d bank %0d codes %0d %0d %0d %0d",
                     wr_seen, int'(tw_tile), int'(tw_bank),
                     int'(tw_block[0]), int'(tw_block[1]), int'(tw_block[2]), int'(tw_block[3]));
        end
        if (tw_sc_en === 1'b1 && sc_seen < 6) begin
            sc_seen <= sc_seen + 1;
            $display("NOTE scale %0d: tile %0d code %0d", sc_seen, int'(tw_tile), int'(tw_sc_code));
        end
    end
    logic [47:0] got[MMAX][CMAX];

    task automatic run_encode(input int p, input int ng, input int nb, input int bs, input logic sel);
        int waited;
        begin
            win_sel  = sel;
            p_exp    = 9'(p);
            n_groups = (GAW+1)'(ng);
            n_blocks = (BAW+1)'(nb);
            base     = TAW'(bs);
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            while (busy !== 1'b1) @(negedge clk);
            waited = 0;
            while (done !== 1'b1 && waited < 300000) begin
                @(negedge clk);
                waited++;
            end
            checks++;
            if (done !== 1'b1) begin fails++; $display("FAIL: the encoder for selector %0d never finished", sel); end
            $display("NOTE encoder: selector %0d point %0d, %0d groups by %0d blocks, base %0d, %0d clocks, %0d clips",
                     sel, p, ng, nb, bs, waited, clips);
        end
    endtask

    // read one tile back: sixteen banks of sixteen payloads and the tile's scale code
    task automatic readback(input int t, input int nb_c, input int groups, input logic is_a, input int tn);
        int base_t;
        longint want;
        logic [15:0] mwant;
        begin
            base_t = is_a ? 0 : GBS;
            for (int b = 0; b < BLOCK; b++) begin
                @(negedge clk);
                rb_en   = 1'b1;
                rb_tile = TAW'(base_t + t);
                rb_bank = 4'(b);
                @(negedge clk);
                for (int i = 0; i < BLOCK; i++) begin
                    checks++;
                    // A STORE'S BANK IS THE TENSOR'S COLUMN AND ITS PAYLOAD IS THE ROW (docs/rtl-plan.md, fault
                    // 180). The encoder takes a tile's sixteen positions as sixteen banks and holds sixteen images in
                    // each record, which is the same choice the lanes need: bank = feature or class, payload = image.
                    want = is_a ? vAc[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b]
                                : vZAc[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b];
                    if (longint'(row_block[i]) !== want) begin
                        fails++;
                        if (fails <= 12)
                            $display("FAIL: %s tile %0d bank %0d element %0d is %0d, the reference encoded %0d",
                                     is_a ? "A" : "dZ", t, b, i, longint'(row_block[i]), want);
                    end
                end
                if (t == 0 && nb_c == groups) begin
                    $display("NOTE readback tile 0 bank %0d: scale %0d codes %0d %0d %0d %0d",
                             b, int'(row_scale), int'(row_block[0]), int'(row_block[1]),
                             int'(row_block[2]), int'(row_block[3]));
                end
                checks++;
                if (int'(row_scale) !== (is_a ? vASc[t] : vZSc[t])) begin
                    fails++;
                    if (fails <= 12)
                        $display("FAIL: %s tile %0d scale is %0d, the reference chose %0d",
                                 is_a ? "A" : "dZ", t, int'(row_scale), is_a ? vASc[t] : vZSc[t]);
                end
            end
            rb_en = 1'b0;
        end
    endtask

    initial begin
        int fd, k, nA_tiles, nZ_tiles;
        int waited;

        fd = $fopen("tb/vec_encode_dw.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_encode_dw.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d\n",
                    cR, cC, cP_A, cnbA, cngA, cZr, cZc, cP_Z, cnbZ, cnOut);
        k = $fscanf(fd, "%d %d %d %d %d\n", cP_G, cM, cNOut, cNgA, cNgW);

        nA_tiles = cnbA * cngA;
        nZ_tiles = cnbZ;
        for (int rg = 0; rg < cnbA; rg++) begin
            for (int cg = 0; cg < cngA; cg++) begin
                int t;
                t = rg * cngA + cg;
                k = $fscanf(fd, "%d\n", vASc[t]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vA[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vAc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        end
        for (int rg = 0; rg < cnbZ; rg++) begin
            k = $fscanf(fd, "%d\n", vZSc[rg]);
            for (int r = 0; r < BLOCK; r++)
                for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZA[rg*BLOCK + r][c]);
            for (int r = 0; r < BLOCK; r++)
                for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZAc[rg*BLOCK + r][c]);
        end
        k = $fscanf(fd, "%d\n", vNRec);
        for (int r = 0; r < vNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vDW[(r / cNOut) * BLOCK + i][r % cNOut]);
        $fclose(fd);
        $display("NOTE fixture: A %0dx%0d point %0d, dZ %0dx%0d point %0d, dW %0dx%0d point %0d, %0d records",
                 cR, cC, cP_A, cZr, cZc, cP_Z, cM, cNOut, cP_G, vNRec);
        checks++;
        if (vNRec !== (cM / BLOCK) * cNOut) begin
            fails++;
            $display("FAIL: the file says %0d records and its own shape needs %0d", vNRec, (cM / BLOCK) * cNOut);
        end

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- 1. THE WRITE SIDE: the encoder fills the store
        run_encode(cP_A, cngA, cnbA, 0, 1'b0);
        run_encode(cP_Z, 1, cnbZ, GBS, 1'b1);

        // ---- 2. WHAT IT STORED, read back tile by tile
        for (int t = 0; t < nA_tiles; t++) readback(t, cngA, cngA, 1'b1, t);
        for (int t = 0; t < nZ_tiles; t++) readback(t, 1, 1, 1'b0, t);
        $display("NOTE readback: %0d activation tiles and %0d gradient tiles checked", nA_tiles, nZ_tiles);

        // ---- 3. THE REDUCTION, reading both operands out of what the encoder wrote
        n_m = 16'(cM); n_n = 16'(cZc); n_b = 8'(cnbA); dg_p = 9'(cP_G);
        @(negedge clk);
        dg_start = 1'b1;
        @(negedge clk);
        dg_start = 1'b0;
        while (dg_busy !== 1'b1) @(negedge clk);
        waited = 0;
        while (dg_done !== 1'b1 && waited < 400000) begin
            if (take === 1'b1)
                for (int l = 0; l < LANES; l++)
                    got[(int'(r_m)/BLOCK)*cNOut + int'(r_n0) + l][int'(r_m)%BLOCK] = GW'(acc[l]);
            waited++;
            @(negedge clk);
        end
        checks += 2;
        if (dg_done !== 1'b1) begin fails++; $display("FAIL: the reduction never finished"); end
        $display("NOTE reduction: M %0d N %0d K %0d blocks, %0d clocks", cM, cZc, cnbA, waited);

        // ---- 4. THE ANSWER
        for (int m = 0; m < cM; m++) begin
            for (int n = 0; n < cNOut; n++) begin
                checks++;
                if (longint'($signed(got[(m/BLOCK)*cNOut + n][m % BLOCK])) !== longint'(vDW[m][n])) begin
                    fails++;
                    if (fails <= 20)
                        $display("FAIL: gradient [%0d][%0d] is %0d, python %0d", m, n,
                                 longint'($signed(got[(m/BLOCK)*cNOut + n][m % BLOCK])), vDW[m][n]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: encode_dw encoded %0d stores into %0d tiles and reduced %0dx%0d, %0d checks, 0 failures",
                     cR, nA_tiles + nZ_tiles, cM, cNOut, checks);
        else
            $display("FAIL: encode_dw %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
