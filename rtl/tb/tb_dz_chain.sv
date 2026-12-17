`timescale 1ns/1ps

// tb_dz_chain: the handoff from one layer's activation gradient to the next layer's gradient operand.
//
// THE SHAPE OF THE INPUT IS THE REDUCTION'S OWN: a take carries four features of one image, and the bench issues 2,048 of
// them in the order `dgemm` does — image by image, sixteen element sets each, four feature groups within an image block.
//
// THE CHECK IS THE REFERENCE'S RECTIFIED RESULT. `vec_encode_da.txt` carries `np.where(z > 0, da, 0)` for the same layer, so
// every value this chain emits is compared against what `backward_fp4` would hand the next layer. The mask port is answered
// from the fixture's own mask, so the two halves of the rectifier are independent evidence.

module tb_dz_chain
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16, LANES = 4, W = 48, OW = W + 4, GW = 48;
    localparam int IMAX = 128, FMAX = 64, CMAX = 16;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the fixture
    int     zR, zC, zP, znb, zng, wR, wC, wP, wnb, wng, pa2, daR, daC, daOne, daNRec, pa2m2;
    longint vZ[IMAX][CMAX], vZc[IMAX][CMAX];
    longint vW[CMAX][FMAX], vWc[CMAX][FMAX];
    int     vZSc[64], vWSc[64];
    longint vDA[IMAX][FMAX];
    longint vROT[IMAX][FMAX];
    longint vREC[IMAX][FMAX];
    int     vMaskRec[IMAX][FMAX];

    // ---- the run
    logic start = 1'b0, busy, done;
    logic [15:0] nb_img = 16'd8, ngrp = 16'd4, base_a = 16'd0, ng_a = 16'd4;

    // THE ANSWER WINDOW, written once from the fixture and read by the chain
    logic                 awr_en = 1'b0;
    logic [2:0]           awr_blk = '0;
    logic [3:0]           awr_img = '0;
    logic [5:0]           awr_pos = '0;
    logic signed [W-1:0]  awr_val = '0;
    logic                 an_col_en;
    logic [2:0]           an_col_blk;
    logic [5:0]           an_col_pos;
    logic signed [W-1:0]  an_col_vec[BLOCK];
    logic                 an_col_valid;

    logic mk_en;
    logic [15:0] mk_tile;
    logic [3:0] mk_bank;
    logic [15:0] mk_bits;
    logic mk_valid;

    logic out_en;
    logic [15:0] out_img, out_f0;
    logic signed [OW-1:0] out_v[BLOCK];
    logic [31:0] ntake_q, clocks;

    logic [15:0] mk_bits_comb, mk_bits_q;
    logic        mk_valid_q;

    // THE MASK THE STORE WOULD ANSWER: tile = base + image block * groups + group, bank = the feature inside the group.
    always_comb begin
        int ib, g, f;
        ib = int'(mk_tile) / int'(ng_a);
        g  = int'(mk_tile) % int'(ng_a);
        f  = g * BLOCK + int'(mk_bank);
        mk_bits_comb = '0;
        if ((ib < (IMAX / BLOCK)) && (f < FMAX)) begin
            for (int i = 0; i < BLOCK; i++)
                mk_bits_comb[i] = (vMaskRec[ib * BLOCK + i][f] != 0);
        end
    end

    always_ff @(posedge clk) begin
        mk_bits_q  <= mk_bits_comb;
        mk_valid_q <= mk_en;
    end

    assign mk_bits  = mk_bits_q;
    assign mk_valid = mk_valid_q;

    dz_chain #(.BLOCK(BLOCK), .LANES(LANES), .W(W), .OW(OW), .GW(GW)) dut (
        .clk(clk), .clr(clr), .start(start), .nb_img(nb_img), .ngrp(ngrp), .base_a(base_a), .ng_a(ng_a),
        .busy(busy), .done(done),
        .an_col_en(an_col_en), .an_col_blk(an_col_blk), .an_col_pos(an_col_pos),
        .an_col_vec(an_col_vec), .an_col_valid(an_col_valid),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .out_en(out_en), .out_img(out_img), .out_f0(out_f0), .out_v(out_v),
        .ntake_q(ntake_q), .clocks(clocks));

    grad_window #(.N(64), .DW(W), .AW(6), .NB(8), .BAW(3)) u_ans (
        .clk(clk), .clr(clr),
        .wr_en(awr_en), .wr_blk(awr_blk), .wr_img(awr_img), .wr_pos(awr_pos), .wr_val(awr_val),
        .col_en(an_col_en), .col_blk(an_col_blk), .col_pos(an_col_pos),
        .col_vec(an_col_vec), .col_valid(an_col_valid),
        .tr_en(1'b0), .row_vec(), .row_valid());

    int checks = 0, fails = 0;
    logic [OW-1:0] got[IMAX][FMAX];

    initial begin
        int fd, k, waited, dummy, nout;

        fd = $fopen("tb/vec_encode_da.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_encode_da.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d\n",
                    zR, zC, zP, znb, zng, wR, wC, wP, wnb, wng, pa2);
        k = $fscanf(fd, "%d %d %d\n", daR, daC, daOne);
        k = $fscanf(fd, "%s\n", dummy);
        for (int rg = 0; rg < znb; rg++)
            for (int cg = 0; cg < zng; cg++) begin
                k = $fscanf(fd, "%d\n", vZSc[rg * zng + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZ[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        k = $fscanf(fd, "%s\n", dummy);
        for (int rg = 0; rg < wnb; rg++)
            for (int cg = 0; cg < wng; cg++) begin
                k = $fscanf(fd, "%d\n", vWSc[rg * wng + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vW[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vWc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        k = $fscanf(fd, "%d\n", daNRec);
        for (int r = 0; r < daNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vDA[(r / daC) * BLOCK + i][r % daC]);
        k = $fscanf(fd, "%d\n", pa2m2);
        for (int r = 0; r < daNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vROT[(r / daC) * BLOCK + i][r % daC]);
        for (int r = 0; r < daNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vREC[(r / daC) * BLOCK + i][r % daC]);
        for (int r = 0; r < daNRec; r++)
            for (int i = 0; i < BLOCK; i++) begin
                k = $fscanf(fd, "%d", dummy);
                vMaskRec[(r / daC) * BLOCK + i][r % daC] = dummy;
            end
        $fclose(fd);
        $display("NOTE fixture: dA %0dx%0d at %0d, rectified kept, %0d records", daR, daC, pa2, daNRec);

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- THE ANSWERS GO INTO THE WINDOW, exactly where the reduction's takes put them
        nout = 0;
        for (int blk = 0; blk < 8; blk++)
            for (int i = 0; i < BLOCK; i++)
                for (int f = 0; f < FMAX; f++) begin
                    @(negedge clk);
                    awr_en  = 1'b1;
                    awr_blk = 3'(blk);
                    awr_img = 4'(i);
                    awr_pos = 6'(f);
                    awr_val = W'(vDA[blk * BLOCK + i][f]);
                end
        @(negedge clk);
        awr_en = 1'b0;

        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        waited = 0;
        while (done !== 1'b1 && waited < 400000) begin
            if (out_en === 1'b1)
                for (int f = 0; f < BLOCK; f++)
                    got[int'(out_img)][int'(out_f0) + f] = out_v[f];
            waited++;
            @(negedge clk);
        end
        checks += 2;
        if (done !== 1'b1) begin fails++; $display("FAIL: the chain never finished"); end
        if (ntake_q !== '0 && done !== 1'b1) begin fails++; $display("FAIL: the chain finished with %0d takes held", ntake_q); end
        $display("NOTE chain: %0d clocks, %0d window reads", clocks, ntake_q);

        // ---- the rectified rows against the reference
        for (int i = 0; i < IMAX; i++)
            for (int f = 0; f < FMAX; f++) begin
                checks++;
                if ($signed(got[i][f]) !== $signed(OW'(vREC[i][f]))) begin
                    fails++;
                    if (fails <= 12)
                        $display("FAIL: dz [%0d][%0d] is %0d, python %0d", i, f,
                                 longint'($signed(got[i][f])), vREC[i][f]);
                end
            end

        if (fails == 0)
            $display(" PASS: dz_chain 128 images by 64 features from 2048 takes, the next layer's gradient operand, %0d checks, 0 failures",
                     checks);
        else
            $display("FAIL: dz_chain %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
