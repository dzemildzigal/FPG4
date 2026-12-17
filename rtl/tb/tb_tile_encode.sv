`timescale 1ns/1ps

// tb_tile_encode: the backward pass's encoder, end to end, at the sizes the last layer uses.
//
// THE WHOLE PATH IS IN THIS BENCH. A window of integers, `tile_encode` reading it, and a tile store receiving the
// records. Nothing is stubbed, so a wrong address, a wrong bank, a wrong scale or a wrong code all land somewhere and
// the comparison says which.
//
// WHAT THE VECTORS ARE. One batch of 128 real MNIST images through `fixp_train`, both operands of the last layer's
// weight gradient coded with the NEAREST payload (`rng=None`, so the file reproduces to the byte):
//
//   A   the layer's input, 128 by 64 at point 42, 32 tiles of 16 by 16, seven distinct tile scales
//   dZ  the loss gradient, 128 by 16 at point 38, 8 tiles, ONE distinct tile scale
//
// Each tile arrives with the sixteen integers of each of its sixteen rows and the sixteen payload codes of each row, so
// every one of the 10,240 codes and all 40 scale codes are checked against Python's own `encode_tiles`.
//
// THE THREE CHECKS.
//
//   1  every record read back from the tile store holds Python's sixteen codes for that bank, at full width
//   2  every tile's scale equals Python's, read once with the first record
//   3  the tile count is the number of tiles in the file, so no tile is skipped and none is written twice
//
// A NOTE ON THE BANK. Bank = feature within the tile, nibble position = image within the block, so the record for bank b
// holds the sixteen images of feature b. The vector stores codes as [row][column] with the row being the image, so the
// bench compares `row[i]` of the record against `codes[i][b]`. That transposition is the point of the whole block, and
// writing it the other way round here would pass a transposed design.

module tb_tile_encode
  import fpg4_pkg::*;
  ();

    localparam int DW = 40, AW = 6, BAW = 3, GAW = 2, TAW = 8;
    localparam int NIMG = 16, NPOS_MAX = 64, NTILE_MAX = 32, NOP = 2;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;

    // ---- the window
    logic                     win_wr_en = 1'b0;
    logic [BAW-1:0]           win_wr_blk = '0;
    logic [3:0]               win_wr_img = '0;
    logic [AW-1:0]            win_wr_pos = '0;
    logic signed [DW-1:0]     win_wr_val = '0;
    logic                     win_en, win_valid;
    logic [BAW-1:0]           win_blk;
    logic [AW-1:0]            win_pos;
    logic signed [DW-1:0]     win_vec[NIMG];
    logic signed [DW-1:0]     win_row_vec[NIMG];
    logic                     win_row_valid;

    grad_window #(.N(NPOS_MAX), .DW(DW), .AW(AW), .NB(8), .BAW(BAW)) u_win (
        .clk(clk), .clr(clr),
        .wr_en(win_wr_en), .wr_blk(win_wr_blk), .wr_img(win_wr_img), .wr_pos(win_wr_pos), .wr_val(win_wr_val),
        .col_en(win_en), .col_blk(win_blk), .col_pos(win_pos), .col_vec(win_vec), .col_valid(win_valid),
        .tr_en(1'b0), .row_vec(win_row_vec), .row_valid(win_row_valid));

    // ---- the tile store
    logic                     tw_en, tw_sc_en, tw_msk_en;
    logic [BLOCK-1:0]         tw_msk;
    logic [TAW-1:0]           tw_tile;
    logic [3:0]               tw_bank;
    payload_t                 tw_block[BLOCK];
    scale_t                   tw_sc_code;
    logic                     rd_en = 1'b0;
    logic [TAW-1:0]           rd_tile = '0;
    logic [3:0]               rd_bank = '0;
    payload_t                 rd_block[BLOCK];
    scale_t                   rd_scale;
    logic                     rd_valid;

    logic [3:0] tie_bank[4] = '{default: '0};   // declarations precede use

    tile_bank16 #(.NT(256), .TAW(TAW)) u_tiles (
        .clk(clk), .clr(clr),
        .wr_en(tw_en), .wr_tile(tw_tile), .wr_bank(tw_bank), .wr_block(tw_block), .wr_msk(tw_msk),
        .wr_scale(tw_sc_code),
        .row_en(rd_en), .row_tile(rd_tile), .row_bank(rd_bank),
        .row_block(rd_block), .row_scale(rd_scale), .row_msk(), .row_valid(rd_valid),
        .col_en(1'b0), .col_tile('0), .col_nib('0),
        .col_block(), .col_scale(), .col_valid(),
        // THE UNUSED READ PORTS ARE TIED OFF, not left open. A floating input reaches the design as X, and an X on a
        // strobe is a read that fires when nothing asked for it.
        .quad_en(1'b0), .quad_tile('0), .quad_bank(tie_bank),
        .quad_vec(), .quad_scale(), .quad_valid());


    // ---- the block under test
    logic        start = 1'b0, busy, done;
    logic signed [8:0] p_exp = '0;
    logic        up = 1'b1;
    // THE BENCH'S OWN COUNTS NEED THE COUNT WIDTH TOO. At the index width, `3'(4)` is nought, and the trace printed
    // `ng=0 nb=0` while the block ran to its wait limit.
    logic [GAW:0] n_groups = '0;
    logic [BAW:0] n_blocks = '0;
    logic [TAW-1:0] base = '0;
    logic [31:0] tiles, clips;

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

    tile_encode #(.DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW)) dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up),
        .n_groups(n_groups), .n_blocks(n_blocks), .base(base),
        .busy(busy), .done(done),
        .win_en(win_en), .win_blk(win_blk), .win_pos(win_pos), .win_vec(win_vec),
        .win_row_vec(win_row_vec), .win_row_mode(1'b0), .win_valid(win_valid),
        .tw_en(tw_en), .tw_tile(tw_tile), .tw_bank(tw_bank), .tw_block(tw_block),
        .tw_msk_en(tw_msk_en), .tw_msk(tw_msk),
        .tw_sc_en(tw_sc_en), .tw_sc_code(tw_sc_code),
        .tiles(tiles), .clips(clips),
        .enc_start_o(enc_start), .enc_p_exp_o(enc_p_exp), .enc_up_o(enc_up),
        .enc_v_o(enc_v), .enc_vs_o(enc_vs), .enc_amax_o(enc_amax), .enc_amax_ok_o(enc_amax_ok),
        .enc_p_i(enc_p), .enc_scale_i(enc_scale), .enc_clip_i(enc_clip), .enc_done_i(enc_done),
        .amax_start_o(amax_start), .amax_valid_o(amax_valid), .amax_last_o(amax_last), .amax_v_o(amax_v),
        .amax_mag_i(amax_mag), .amax_done_i(amax_done), .amax_mag_now_i(amax_mag_now));

    // ------------------------------------------------------------------ the vectors
    int nop = 0, nfile = 0;
    int vrows[NOP], vcols[NOP], vpt[NOP], vnt[NOP];
    int vbase[NOP];
    // A FIXTURE MUST BE AT LEAST AS WIDE AS THE QUANTITY. These integers reach 6.4e10, which needs 36 bits, and an
    // `int` held 2^31 of it. The symptom was a tile scale five octaves below the reference, which sent three gate runs
    // after a module that was right all along.
    longint vint[NOP][NTILE_MAX][16][16];
    int vcode[NOP][NTILE_MAX][16][16];
    int vsc[NOP][NTILE_MAX];

    function automatic void load();
        int fd, k;
        string nm;
        fd = $fopen("tb/vec_tile_encode.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_tile_encode.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nfile);          // the total tile count, a cross check
        nop = 2;
        for (int o = 0; o < NOP; o++) begin
            k = $fscanf(fd, "%s %d %d %d %d\n", nm, vrows[o], vcols[o], vpt[o], vnt[o]);
            for (int t = 0; t < vnt[o]; t++) begin
                k = $fscanf(fd, "%d\n", vsc[o][t]);
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++) k = $fscanf(fd, "%d", vint[o][t][r][c]);
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++) k = $fscanf(fd, "%d", vcode[o][t][r][c]);
            end
            vbase[o] = (o == 0) ? 0 : vbase[o-1] + vnt[o-1];
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0;
    logic [31:0] tiles_prev;
    // THE TRACE THAT FOUND THE FAULTS, OFF BY DEFAULT. Two operands of sixty lines floods a gate log that holds
    // forty seven other benches; set it to one when a tile fails and it prints the machine state by state.
    localparam bit TRACE = 1'b0;
    logic amax_done_probe, enc_done_probe;
    assign amax_done_probe = amax_done;
    assign enc_done_probe  = enc_done;

    initial begin
        load();
        if (vnt[0] == 0) begin
            $display("FAIL: no tiles were loaded");
            $finish;
        end
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int o = 0; o < nop; o++) begin
            int nb, ng;
            nb = vrows[o] / 16;                  // groups of sixteen images
            ng = vcols[o] / 16;                  // tiles along the positions
            // fill the window: the file's rows are the images, its columns the positions
            for (int t = 0; t < vnt[o]; t++) begin
                int blk, fg;
                blk = t / ng;                    // the file is block major, the same order the block uses
                fg  = t % ng;
                for (int r = 0; r < 16; r++) begin
                    for (int c = 0; c < 16; c++) begin
                        win_wr_en  = 1'b1;
                        win_wr_blk = BAW'(blk);
                        win_wr_img = 4'(r);
                        win_wr_pos = AW'(fg * 16 + c);
                        win_wr_val = DW'(vint[o][t][r][c]);
                        @(negedge clk);
                        clocks++;
                    end
                end
            end
            win_wr_en = 1'b0;

            p_exp    = 9'(vpt[o]);
            n_groups = (GAW+1)'(ng);
            n_blocks = (BAW+1)'(nb);
            base     = TAW'(vbase[o]);
            tiles_prev = tiles;          // the counter is cumulative across runs, so each run is a delta
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            // TRACE THE FIRST TILE, STATE BY STATE. Guessing which state stalls costs a gate run each time and this
            // prints the whole machine in seventy lines.
            if (TRACE) begin
                longint want_amax;
                want_amax = 0;
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++)
                        if (longint'(vint[o][0][r][c]) < 0) begin
                            if (-longint'(vint[o][0][r][c]) > want_amax) want_amax = -longint'(vint[o][0][r][c]);
                        end else if (longint'(vint[o][0][r][c]) > want_amax) want_amax = longint'(vint[o][0][r][c]);
                $display("NOTE tile 0: the reference maximum is %0d, its scale code is %0d at point %0d",
                         want_amax, vsc[o][0], vpt[o]);
                for (int k = 0; k < 60; k++) begin
                    $display("NOTE trace clk=%0d st=%0d k=%0d fg=%0d blk=%0d phi=%b amax_done=%b enc_done=%b amax=%0d sc=%0d tiles=%0d",
                             k, int'(dut.st), int'(dut.k_q), int'(dut.fg_q), int'(dut.blk_q),
                             dut.phi, amax_done_probe, enc_done_probe, longint'(amax_mag),
                             int'(dut.sc_q), tiles);
                    @(negedge clk);
                end
                $fflush();
            end
            begin
                int waited;
                waited = 0;
                while (done !== 1'b1 && waited < 200000) begin
                    @(negedge clk);
                    clocks++;
                    waited++;
                    // A HEARTBEAT, because a silent run tells you nothing about where it stopped. Windows block-buffers
                    // a redirected stdout, so `$fflush` is what makes the last line reach the log at all.
                    if (waited % 25000 == 0) begin
                        $display("NOTE heartbeat operand %0d waited %0d st=%0d k=%0d fg=%0d blk=%0d tiles=%0d",
                                 o, waited, int'(dut.st), int'(dut.k_q), int'(dut.fg_q), int'(dut.blk_q),
                                 int'(dut.tiles));
                        $fflush();
                    end
                end
                checks++;
                if (done !== 1'b1) begin fails++; $display("FAIL: operand %0d never finished", o); end
                checks++;
                if (nfile != vnt[0] + vnt[1]) begin
                    fails++;
                    $display("FAIL: the file says %0d tiles and its own parts add to %0d", nfile, vnt[0] + vnt[1]);
                end
                checks++;
                if (clips != 32'd0) begin
                    fails++;
                    $display("FAIL: operand %0d clipped %0d records, a tile with the up rule cannot clip", o, clips);
                end
                checks++;
                if ((tiles - tiles_prev) != 32'(vnt[o])) begin
                    fails++;
                    $display("FAIL: operand %0d wrote %0d tiles, the file has %0d", o, tiles - tiles_prev, vnt[o]);
                end
            end

            // read every record back and compare, cell by cell
            for (int t = 0; t < vnt[o]; t++) begin
                int tix;
                tix = vbase[o] + t;              // the file's order is block major, which is the block's index
                for (int b = 0; b < 16; b++) begin
                    rd_en   = 1'b1;
                    rd_tile = TAW'(tix);
                    rd_bank = 4'(b);
                    @(negedge clk);
                    rd_en = 1'b0;
                    clocks++;
                    checks++;
                    if (rd_valid !== 1'b1) begin fails++; $display("FAIL: operand %0d tile %0d bank %0d gave no valid", o, t, b); end
                    checks++;
                    if (int'(rd_scale) != vsc[o][t]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: operand %0d tile %0d scale got %0d want %0d", o, t, int'(rd_scale), vsc[o][t]);
                    end
                    for (int img = 0; img < 16; img++) begin
                        checks++;
                        if (int'(rd_block[img]) != vcode[o][t][img][b]) begin
                            fails++;
                            if (fails <= 12)
                                $display("FAIL: operand %0d tile %0d bank %0d image %0d got %0d want %0d",
                                         o, t, b, img, int'(rd_block[img]), vcode[o][t][img][b]);
                        end
                    end
                end
            end
        end

        if (fails == 0)
            $display(" PASS: tile_encode %0d operands, %0d tiles, %0d checks, 0 failures, %0d clocks",
                     nop, vnt[0] + vnt[1], checks, clocks);
        else
            $display("FAIL: tile_encode %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
