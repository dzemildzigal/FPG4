`timescale 1ns/1ps

// tb_encode_da: ONE LAYER'S WHOLE ACTIVATION-GRADIENT STAGE, `dA = dZ W^T`, from the store.
//
// The twin of `tb_encode_dw`, and the one genuinely different joint: this gradient reduces along the CLASSES, so the
// activation operand is sixteen classes of ONE IMAGE, which the store answers on its COLUMN read (ADR-024: the transpose
// is a position, not an operation), and the weight operand is sixteen classes of one FEATURE, four features at a time, on
// the QUAD read. `da_addr` produces both addresses, and one clock still serves the pair because the column port and the
// quad port are independent.
//
// THE OPERANDS AND THEIR POINTS, from `python/encode_da_vectors.py`:
//
//   dZ  128 images by 16 classes at point 38    -> 8 blocks by 1 group  =  8 tiles at base 512
//   W    16 classes by 64 features at point 32  -> 1 block  by 4 groups =  4 tiles at base 0, TRANSPOSED
//   dA  128 images by 64 features at point 49   -> 8 blocks by 64 features = 512 records
//
// THE WEIGHT COPY IS TRANSPOSED AND THAT IS NOT A BENCH TRICK. `backward_fp4` hands the GEMM `wt_codes.T`, and a tile
// holds its BANK on the tensor's second axis and its PAYLOAD on the first. For the B operand the second axis is the
// OUTPUT feature and the first is the CLASS it reduces, so the encoder must see `W.T`: rows are classes, columns are
// features. `da_addr`'s port names say the same thing, `w_bank` being four features.
//
// THE READBACK USES THE ROW PORT and the feeder owns the column and quad ports, so the two never want the same port.

module tb_encode_da
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16;
    localparam int LANES = 4;
    localparam int DW = 40, AW = 6, BAW = 3, GAW = 2;
    localparam int GW = 48;
    localparam int TAW = 10;
    localparam int NT  = 1024;
    localparam int IMAX = 128, CMAX = 16, FMAX = 64;
    localparam int GWG = 4;                     // W's groups along the features
    localparam int GZ  = 1;                      // dZ's groups along the classes
    localparam int GBS = 512;                    // the gradient tensor's base tile

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the fixture
    int cZr, cZc, cP_Z, cnbZ, cngZ, cWr, cWc, cP_W, cnbW, cngW, cPA2;
    int cRows, cCols, cOne, cNRec;
    longint vZ[IMAX][CMAX], vZc[IMAX][CMAX];
    longint vW[CMAX][FMAX], vWc[CMAX][FMAX];
    int     vZSc[64], vWSc[64];
    longint vDA[IMAX][FMAX];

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

    logic win_sel = 1'b0;                       // 0 answers from W, 1 from dZ

    // THE WINDOW IS A REGISTERED MEMORY PORT (fault 181): request in, data and valid one clock later.
    always_ff @(posedge clk) begin
        for (int i = 0; i < BLOCK; i++) begin
            if (win_sel === 1'b1) win_vec_q[i] <= DW'(vZ[int'(win_blk) * BLOCK + i][int'(win_pos)]);
            else                  win_vec_q[i] <= DW'(vW[int'(win_blk) * BLOCK + i][int'(win_pos)]);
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

    // ---- the store
    logic        row_en, col_en, quad_en;
    logic [15:0] row_tile, col_tile, quad_tile;
    logic [3:0]  row_bank, col_nib, quad_bank[LANES];
    payload_t    row_block[BLOCK], col_block[BLOCK], quad_vec[LANES][BLOCK];
    scale_t      row_scale, col_scale, quad_scale;
    logic        row_valid, col_valid, quad_valid;
    logic [15:0] row_msk_x;   // the mask the store answers with the record (5.131)

    // the bench's readback, live only before the reduction
    logic [TAW-1:0] rb_tile = '0;
    logic [3:0]  rb_bank = '0;
    logic        rb_on = 1'b0;

    assign row_en   = rb_on;
    assign row_tile = rb_tile;
    assign row_bank = rb_bank;

    tile_bank16 #(.NT(NT), .TAW(TAW)) u_store (
        .clk(clk), .clr(clr),
        .wr_en(tw_en), .wr_tile(tw_tile), .wr_bank(tw_bank), .wr_block(tw_block), .wr_msk(tw_msk),
        .wr_scale(tw_sc_code),
        .row_en(row_en), .row_tile(TAW'(row_tile)), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk_x), .row_valid(row_valid),
        .col_en(col_en), .col_tile(TAW'(col_tile)), .col_nib(col_nib),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(quad_en), .quad_tile(TAW'(quad_tile)), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid));

    // ---- the lanes, fed by the dA family's feeder
    logic dg_start = 1'b0, dg_busy, dg_done, feed, ahead, take;
    logic [15:0] n_m = '0, n_n = '0, o_m, o_n0, a_m, a_n0, r_m, r_n0;
    logic [7:0]  n_b = '0, o_b, a_b;
    logic signed [8:0] dg_p = '0;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t   sc_a[LANES], sc_w[LANES];
    logic signed [47:0] acc[LANES];
    logic        dbg_iss;
    logic [15:0] dbg_zt, dbg_wt;
    logic [3:0]  dbg_zp, dbg_wbank;

    da_feeder #(.BLOCK(BLOCK), .LANES(LANES)) u_feed (
        .clk(clk), .clr(clr), .start(dg_start),
        .base_z(16'(GBS)), .ng_z(16'(GZ)), .base_w(16'd0), .ng_w(16'(GWG)),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .col_en(col_en), .col_tile(col_tile), .col_nib(col_nib),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .dbg_zt(dbg_zt), .dbg_zp(dbg_zp), .dbg_wt(dbg_wt), .dbg_wbank(dbg_wbank), .dbg_issued(dbg_iss));

    dgemm #(.LANES(LANES)) u_dg (
        .clk(clk), .clr(clr), .start(dg_start), .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(dg_p), .hold(1'b0),
        .busy(dg_busy), .done(dg_done), .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    // THE ANSWER ARRAY IS AS LARGE AS THE ANSWER, AND THE ANSWER IS (ROWS/16) BY COLUMNS, NOT ROWS BY COLUMNS. A record
    // holds sixteen images of one column, so 128 images and 64 features are 512 records of sixteen, not 128 rows.
    // Declaring it 128 by 64 dropped every write past index 127, which is why images 32 onward compared against slots
    // that were never written and read zero while Python said -3600 (docs/rtl-plan.md, fault 186).
    localparam int NREC = (IMAX / BLOCK) * FMAX;
    int checks = 0, fails = 0, ntake = 0;
    logic [47:0] got[NREC][BLOCK];

    // THE TRANSPORT, PRINTED (fault 159): the first four records the encoder wrote and the four scales that came with
    // them. A bench that prints only the verdict costs a run per hypothesis; this pair ended the hunt for fault 186.
    int wr_seen = 0, sc_seen = 0;
    always @(posedge clk) begin
        if (tw_en === 1'b1 && wr_seen < 4) begin
            wr_seen <= wr_seen + 1;
            $display("NOTE write %0d: tile %0d bank %0d codes %0d %0d %0d %0d msk_en %b msk %b",
                     wr_seen, int'(tw_tile), int'(tw_bank),
                     int'(tw_block[0]), int'(tw_block[1]), int'(tw_block[2]), int'(tw_block[3]),
                     tw_msk_en, tw_msk);
        end
        if (tw_sc_en === 1'b1 && sc_seen < 4) begin
            sc_seen <= sc_seen + 1;
            $display("NOTE scale %0d: tile %0d code %0d", sc_seen, int'(tw_tile), int'(tw_sc_code));
        end
    end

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

    // read one tile back: bank = the tensor's column, payload = its row (fault 180)
    task automatic readback(input int t, input int groups, input logic is_w, input int base_t);
        longint want;
        logic [15:0] mwant;
        begin
            rb_on = 1'b1;
            for (int b = 0; b < BLOCK; b++) begin
                mwant = '0;
                @(negedge clk);
                rb_tile = TAW'(base_t + t);
                rb_bank = 4'(b);
                @(negedge clk);
                for (int i = 0; i < BLOCK; i++) begin
                    if (is_w) want = vWc[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b];
                    else      want = vZc[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b];
                    // THE MASK IS THE SIGN OF THE INTEGER, NOT OF THE CODE. A code of nought comes from a positive
                    // integer whenever the value rounds away (602 values a batch, docs/rtl-plan.md 5.130), and a code
                    // with its sign bit set stands for a value that may be positive. So the check reads the fixture's
                    // integers, exactly as the encoder does.
                    if (is_w) begin
                        if (vW[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b] > 0) mwant[i] = 1'b1;
                    end else begin
                        if (vZ[(t / groups) * BLOCK + i][(t % groups) * BLOCK + b] > 0) mwant[i] = 1'b1;
                    end
                    checks++;
                    if (longint'(row_block[i]) !== want) begin
                        fails++;
                        if (fails <= 12)
                            $display("FAIL: %s tile %0d bank %0d element %0d is %0d, the reference encoded %0d",
                                     is_w ? "W" : "dZ", t, b, i, longint'(row_block[i]), want);
                    end
                end
                checks++;
                if (row_msk_x !== mwant) begin
                    fails++;
                    if (fails <= 12)
                        $display("FAIL: %s tile %0d bank %0d mask is %b, the integers give %b",
                                 is_w ? "W" : "dZ", t, b, row_msk_x, mwant);
                end
                checks++;
                if (int'(row_scale) !== (is_w ? vWSc[t] : vZSc[t])) begin
                    fails++;
                    if (fails <= 12)
                        $display("FAIL: %s tile %0d scale is %0d, the reference chose %0d",
                                 is_w ? "W" : "dZ", t, int'(row_scale), is_w ? vWSc[t] : vZSc[t]);
                end
            end
            rb_on = 1'b0;
        end
    endtask

    initial begin
        int fd, k, nZ_tiles, nW_tiles, waited;
        string nm;

        fd = $fopen("tb/vec_encode_da.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_encode_da.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d\n",
                    cZr, cZc, cP_Z, cnbZ, cngZ, cWr, cWc, cP_W, cnbW, cngW, cPA2);
        k = $fscanf(fd, "%d %d %d\n", cRows, cCols, cOne);

        nZ_tiles = cnbZ * cngZ;
        nW_tiles = cnbW * cngW;

        // the dZ section
        k = $fscanf(fd, "%s\n", nm);
        for (int rg = 0; rg < cnbZ; rg++) begin
            for (int cg = 0; cg < cngZ; cg++) begin
                k = $fscanf(fd, "%d\n", vZSc[rg * cngZ + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZ[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        end
        // the W section
        k = $fscanf(fd, "%s\n", nm);
        for (int rg = 0; rg < cnbW; rg++) begin
            for (int cg = 0; cg < cngW; cg++) begin
                k = $fscanf(fd, "%d\n", vWSc[rg * cngW + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vW[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vWc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        end
        // the answer
        k = $fscanf(fd, "%d\n", cNRec);
        for (int r = 0; r < cNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vDA[(r / cCols) * BLOCK + i][r % cCols]);
        $fclose(fd);
        $display("NOTE fixture: dZ %0dx%0d at %0d, W %0dx%0d at %0d, dA %0dx%0d at %0d, %0d records",
                 cZr, cZc, cP_Z, cWr, cWc, cP_W, cRows, cCols, cPA2, cNRec);
        checks++;
        if (cNRec !== (cRows / BLOCK) * cCols) begin
            fails++;
            $display("FAIL: the file says %0d records and its own shape needs %0d", cNRec, (cRows / BLOCK) * cCols);
        end

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- 1. the encoder fills the store: the weight copy first, then the gradient
        run_encode(cP_W, cngW, cnbW, 0, 1'b0);
        run_encode(cP_Z, cngZ, cnbZ, GBS, 1'b1);

        // ---- 2. what it stored
        for (int t = 0; t < nZ_tiles; t++) readback(t, cngZ, 1'b0, GBS);
        for (int t = 0; t < nW_tiles; t++) readback(t, cngW, 1'b1, 0);
        rb_tile = '0;
        rb_bank = '0;
        $display("NOTE readback: %0d gradient tiles and %0d weight tiles checked", nZ_tiles, nW_tiles);

        // ---- 3. the reduction, one block of sixteen classes
        n_m = 16'(cRows); n_n = 16'(cCols); n_b = 8'd1; dg_p = 9'(cPA2);
        @(negedge clk);
        dg_start = 1'b1;
        @(negedge clk);
        dg_start = 1'b0;
        while (dg_busy !== 1'b1) @(negedge clk);
        waited = 0;
        while (dg_done !== 1'b1 && waited < 600000) begin
            if (take === 1'b1) begin
                // THE TRANSPORT (fault 159): which record, which column, what the lanes said, and the addresses the
                // feeder issued for it. Without this a short run and a wrong address look the same.
                if (ntake < 4 || ntake == 127 || ntake == 128 || ntake == 511)
                    $display("NOTE take %0d: r_m %0d r_n0 %0d acc0 %0d issued %b zt %0d zp %0d wt %0d wb0 %0d",
                             ntake, int'(r_m), int'(r_n0), longint'($signed(acc[0])),
                             dbg_iss, int'(dbg_zt), int'(dbg_zp), int'(dbg_wt), int'(dbg_wbank));
                ntake++;
            end
            if (take === 1'b1)
                for (int l = 0; l < LANES; l++)
                    got[(int'(r_m)/BLOCK)*cCols + int'(r_n0) + l][int'(r_m)%BLOCK] = GW'(acc[l]);
            waited++;
            @(negedge clk);
        end
        checks += 2;
        if (dg_done !== 1'b1) begin fails++; $display("FAIL: the reduction never finished"); end
        $display("NOTE reduction: %0d images by %0d features, one block, %0d clocks, %0d takes, expected %0d",
                 cRows, cCols, waited, ntake, cRows * (cCols / LANES));
        if (ntake !== cRows * (cCols / LANES)) begin
            fails++;
            $display("FAIL: the reduction took %0d element sets and its own shape needs %0d",
                     ntake, cRows * (cCols / LANES));
        end

        // ---- 4. the answer
        for (int i = 0; i < cRows; i++) begin
            for (int f = 0; f < cCols; f++) begin
                checks++;
                if (longint'($signed(got[(i/BLOCK)*cCols + f][i % BLOCK])) !== longint'(vDA[i][f])) begin
                    fails++;
                    if (fails <= 20)
                        $display("FAIL: dA [%0d][%0d] is %0d, python %0d", i, f,
                                 longint'($signed(got[(i/BLOCK)*cCols + f][i % BLOCK])), vDA[i][f]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: encode_da encoded %0d stores into %0d tiles and reduced %0dx%0d, %0d checks, 0 failures",
                     cZr + cWr, nZ_tiles + nW_tiles, cRows, cCols, checks);
        else
            $display("FAIL: encode_da %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
