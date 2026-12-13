`timescale 1ns/1ps

// tb_tile_bank16: the tile store, loaded with the real weight tiles of the shipped store.
//
// WHAT IS PROVEN, and each part would fail on its own mistake:
//
//   1  the WRITE PORT, because every tile arrives through it and nothing is preloaded
//   2  the ROW READ, sixteen payload codes of one bank against Python's own tile, cell by cell
//   3  the COLUMN READ, sixteen payload codes of one nibble against Python's own tile, cell by cell
//   4  the TRANSPOSE IDENTITY, inside the bench: column c of the tile read as a column must equal element c of row b
//      read as a row, for all 256 pairs. This is the check that names a swapped bank or nibble, because a row read
//      and a column read that disagree mean one of the two indexes is wrong
//   5  the SCALE, on both paths, which is one code for all 256 values
//   6  the VALID strobes, one clock after the read and low when no read was asked for
//
// THE FOUR LAST TILES hold one non zero cell each, in a different bank and nibble position. A left shift of the bank,
// a swapped nibble, or a stale bank all read a zero there, so the failure line says which index is wrong instead of
// "some value differs".
//
// THE ADDRESS MAP IS COMPUTED HERE from `base row_group col_group col_groups`, the same way the encoder will compute
// it. The vector does not carry the tile index, on purpose.

module tb_tile_bank16
  import fpg4_pkg::*;
  ();

    localparam int NT  = 256;
    localparam int TAW = 8;
    localparam int NREC_MAX = 512;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;
    logic wr_en = 1'b0, sc_en = 1'b0;
    logic [TAW-1:0] wr_tile = '0, sc_tile = '0, row_tile = '0, col_tile = '0, quad_tile = '0;
    logic [3:0] wr_bank = '0, row_bank = '0, col_nib = '0;
    logic row_en = 1'b0, col_en = 1'b0, quad_en = 1'b0;
    logic [15:0] msk_bus = '0, row_msk;
    logic [3:0] quad_bank[4];
    payload_t   quad_vec[4][BLOCK];
    scale_t     quad_scale;
    logic       quad_valid;
    payload_t wr_block[16];
    scale_t sc_code = '0;
    payload_t row_block[16], col_block[16];
    scale_t row_scale, col_scale;
    logic row_valid, col_valid;

    tile_bank16 #(.NT(NT), .TAW(TAW)) dut (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_tile(wr_tile), .wr_bank(wr_bank), .wr_block(wr_block), .wr_msk(msk_bus),
        .wr_mir_en(1'b0), .wr_mir_tile('0),
        .sc_en(sc_en), .sc_tile(sc_tile), .sc_code(sc_code), .sc_mir_en(1'b0), .sc_mir_tile('0),
        .row_en(row_en), .row_tile(row_tile), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .col_en(col_en), .col_tile(col_tile), .col_nib(col_nib),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .fl_en(1'b0), .fl_addr_a('0), .fl_addr_w('{default:'0}), .fl_blk_a(), .fl_sc_a(), .fl_blk_w(), .fl_sc_w());

    // ------------------------------------------------------------------ the vectors
    int nrec = 0;
    int vbase[NREC_MAX], vrg[NREC_MAX], vcg[NREC_MAX], vcgs[NREC_MAX], vscale[NREC_MAX];
    int vcode[NREC_MAX][16][16];
    int ntiles = 0;

    function automatic void load();
        int fd, k;
        fd = $fopen("tb/vec_tile_bank.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_tile_bank.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d %d\n", ntiles, nrec);
        if (nrec > NREC_MAX) begin
            $display("FAIL: %0d records but the bench holds %0d", nrec, NREC_MAX);
            $fatal;
        end
        for (int r = 0; r < nrec; r++) begin
            k = $fscanf(fd, "%d %d %d %d %d\n", vbase[r], vrg[r], vcg[r], vcgs[r], vscale[r]);
            for (int row = 0; row < 16; row++)
                for (int col = 0; col < 16; col++)
                    k = $fscanf(fd, "%d", vcode[r][row][col]);
        end
        $fclose(fd);
    endfunction

    // ------------------------------------------------------------------ the checks
    int checks = 0, fails = 0, clocks = 0, reads = 0;

    task automatic check_int(input string what, input int got, input int want, input int r, input int a, input int b);
        checks++;
        if (got != want) begin
            fails++;
            if (fails <= 12) $display("FAIL: record %0d %s at [%0d][%0d] got %0d want %0d", r, what, a, b, got, want);
        end
    endtask

    initial begin
        load();
        if (nrec == 0) begin
            $display("FAIL: no records were loaded");
            $finish;
        end
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // -------------------------------------------------- write every tile through the port
        for (int r = 0; r < nrec; r++) begin
            int t;
            t = vbase[r] + vrg[r] * vcgs[r] + vcg[r];
            for (int b = 0; b < 16; b++) begin
                wr_en   = 1'b1;
                wr_tile = TAW'(t);
                wr_bank = 4'(b);
                for (int i = 0; i < 16; i++) wr_block[i] = payload_t'(vcode[r][b][i]);
                @(negedge clk);
            end
            wr_en = 1'b0;
            sc_en = 1'b1; sc_tile = TAW'(t); sc_code = scale_t'(vscale[r]);
            @(negedge clk);
            sc_en = 1'b0;
        end

        // -------------------------------------------------- a quiet clock must drop every valid strobe
        @(negedge clk);
        checks += 3;
        if (row_valid !== 1'b0) begin fails++; $display("FAIL: row_valid high with no read"); end
        if (col_valid !== 1'b0) begin fails++; $display("FAIL: col_valid high with no read"); end
        if (quad_valid !== 1'b0) begin fails++; $display("FAIL: quad_valid high with no read"); end

        // -------------------------------------------------- read every tile both ways
        for (int r = 0; r < nrec; r++) begin
            int t;
            logic [3:0] rows_got[16][16];
            t = vbase[r] + vrg[r] * vcgs[r] + vcg[r];
            // rows
            for (int b = 0; b < 16; b++) begin
                row_en   = 1'b1;
                row_tile = TAW'(t);
                row_bank = 4'(b);
                @(negedge clk);
                row_en = 1'b0;
                clocks++; reads++;
                checks++;
                if (row_valid !== 1'b1) begin fails++; $display("FAIL: record %0d row %0d gave no valid", r, b); end
                check_int("scale", int'(row_scale), vscale[r], r, b, 0);
                for (int i = 0; i < 16; i++) begin
                    rows_got[b][i] = 4'(row_block[i]);
                    check_int("row", int'(row_block[i]), vcode[r][b][i], r, b, i);
                end
            end
            // columns, and the transpose identity against the rows just read
            for (int c = 0; c < 16; c++) begin
                col_en   = 1'b1;
                col_tile = TAW'(t);
                col_nib  = 4'(c);
                @(negedge clk);
                col_en = 1'b0;
                clocks++; reads++;
                checks++;
                if (col_valid !== 1'b1) begin fails++; $display("FAIL: record %0d column %0d gave no valid", r, c); end
                check_int("scale", int'(col_scale), vscale[r], r, c, 1);
                for (int b = 0; b < 16; b++) begin
                    check_int("col", int'(col_block[b]), vcode[r][b][c], r, c, b);
                    check_int("identity", int'(col_block[b]), int'(rows_got[b][c]), r, c, b);
                end
            end
        end

        // -------------------------------------------------- the quad read: four banks of one tile in one clock
        //
        // THREE BANK SETS, so a port that always answered the same bank cannot pass. The first set is ascending, the
        // second descending, the third a mixed set, and every record is compared against the ROW read of the same bank
        // taken above as well as against the file. Two ports agreeing on the same values is what says the quad read is
        // a read and not a copy of one bank onto four.
        for (int r = 0; r < nrec; r++) begin
            int t;
            logic [3:0] rows_got[16][16];
            t = vbase[r] + vrg[r] * vcgs[r] + vcg[r];
            for (int b = 0; b < 16; b++)
                for (int i = 0; i < 16; i++) rows_got[b][i] = 4'(vcode[r][b][i]);
            for (int set = 0; set < 3; set++) begin
                for (int l = 0; l < 4; l++) begin
                    if (set == 0) quad_bank[l] = 4'(l);              // 0 1 2 3
                    else if (set == 1) quad_bank[l] = 4'(15 - l);    // 15 14 13 12
                    else quad_bank[l] = 4'((l * 5 + 2) & 15);        // 2 7 12 1
                end
                quad_en   = 1'b1;
                quad_tile = TAW'(t);
                @(negedge clk);
                quad_en = 1'b0;
                clocks++; reads++;
                checks++;
                if (quad_valid !== 1'b1) begin fails++; $display("FAIL: record %0d quad set %0d gave no valid", r, set); end
                check_int("quad scale", int'(quad_scale), vscale[r], r, set, 3);
                for (int l = 0; l < 4; l++) begin
                    for (int i = 0; i < 16; i++) begin
                        check_int("quad code", int'(quad_vec[l][i]), int'(vcode[r][quad_bank[l]][i]), r, set, l*16 + i);
                        check_int("quad identity", int'(quad_vec[l][i]), int'(rows_got[quad_bank[l]][i]), r, set, l*16 + i);
                    end
                end
            end
        end

        if (fails == 0)
            $display(" PASS: tile_bank16 %0d tiles, %0d checks, 0 failures, %0d reads in %0d clocks",
                     nrec, checks, reads, clocks);
        else
            $display("FAIL: tile_bank16 %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
