`timescale 1ns/1ps

// tb_rot_mask: the rotation and the rectifier, from the fixture that carries both.
//
// `vec_encode_da.txt` holds four things for the same layer: the gradient, its rotation at point `pa2 - 2`, the rectified
// result, and the mask itself. So this bench compares the fabric's rotation against `fixp_train.rot_bwd` and the fabric's
// rectifier against `np.where(z > 0, da, 0)`, and it feeds the mask through the port the store drives.
//
// THREE PASSES, because two of them prove things one cannot:
//   mode 1, every mask bit SET    the output IS the rotation            (hadamard16 and the sign pattern are right)
//   mode 2, the true mask          the output IS the rectified gradient  (the mask lands on the right value)
//   mode 0, every mask bit CLEAR   the output is nought                  (the rectifier cannot invent a value)
//
// THE MASK PORT IS REGISTERED, as the store's is: the request goes out, the bits and a valid come back one clock later.

module tb_rot_mask
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16, LANES = 4, W = 48, OW = W + 4, GW = 48;
    localparam int IMAX = 128, FMAX = 64, CMAX = 16;
    localparam int NGB = 4;                     // groups of sixteen features per image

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
    int     vMaskRec[IMAX][FMAX];               // 1 or 0, the reference's own mask

    // ---- the run
    logic start = 1'b0, busy, done;
    logic [15:0] f_base = 16'd0, base_a = 16'd0, ng_a = 16'd4, img_base = 16'd0;
    wire [15:0] img_off = 16'(img_base >> 4) * 16'(ng_a);

    logic aw_en = 1'b0;
    logic [3:0] aw_img = '0, aw_f0 = '0;
    logic signed [GW-1:0] aw_v[LANES];

    logic mk_en;
    logic [15:0] mk_tile;
    logic [3:0] mk_bank;
    logic [15:0] mk_bits;
    logic mk_valid;

    logic out_en;
    logic [15:0] out_img, out_f0;
    logic signed [OW-1:0] out_v[BLOCK];
    logic [31:0] groups, clocks;

    // THE BLOCK'S OWN HANDSHAKES, printed for the first events of a run. A zero can come from an empty answer block, a
    // butterfly that never fired, or a mask that never arrived, and this tells the three apart in one run.
    int hits = 0;
    always @(posedge clk) begin
        if (hits < 10) begin
            if (dut.ans_valid === 1'b1) begin
                hits <= hits + 1;
                $display("NOTE ans_valid: vec0 %0d", longint'($signed(dut.ans_vec[0])));
            end
            if (dut.had_valid === 1'b1) begin
                hits <= hits + 1;
                $display("NOTE had_valid: x0 %0d", longint'($signed(dut.had_x[0])));
            end
            if (dut.had_valid_o === 1'b1) begin
                hits <= hits + 1;
                $display("NOTE had_valid_o: y0 %0d", longint'($signed(dut.had_y[0])));
            end
            if (dut.mk_valid === 1'b1 && dut.st == 3'd3) begin
                hits <= hits + 1;
                $display("NOTE mk_valid: bank_q %0d bits %h", int'(dut.mk_bank_q), dut.mk_bits);
            end
            if (dut.out_en === 1'b1) begin
                hits <= hits + 1;
                $display("NOTE out_en: img %0d f0 %0d v0 %0d mk0 %b y0 %0d",
                         int'(dut.out_img), int'(dut.out_f0), longint'($signed(dut.out_v[0])),
                         dut.mk_q[0], longint'($signed(dut.y_q[0])));
            end
        end
    end

    int  mk_mode = 2;
    int  checks = 0, fails = 0;
    logic [OW-1:0] got[IMAX][FMAX];
    logic [15:0] mk_bits_comb, mk_bits_q;
    logic        mk_valid_q;

    // THE MASK LOOKUP IS THE STORE'S, inverted: tile = base + image block * groups + group, bank = feature inside the
    // group. The bench answers the same question the store answers, from the reference's mask.
    always_comb begin
        int t, ib, g, f;
        t  = int'(mk_tile);
        ib = t / int'(ng_a);
        g  = t % int'(ng_a);
        f  = g * BLOCK + int'(mk_bank);
        mk_bits_comb = '0;
        if ((ib < (IMAX / BLOCK)) && (f < FMAX)) begin
            for (int i = 0; i < BLOCK; i++) begin
                if (mk_mode == 0)      mk_bits_comb[i] = 1'b0;
                else if (mk_mode == 1) mk_bits_comb[i] = 1'b1;
                else                   mk_bits_comb[i] = (vMaskRec[ib * BLOCK + i][f] != 0);
            end
        end
    end

    always_ff @(posedge clk) begin
        mk_bits_q  <= mk_bits_comb;
        mk_valid_q <= mk_en;
    end

    assign mk_bits  = mk_bits_q;
    assign mk_valid = mk_valid_q;

    rot_mask #(.BLOCK(BLOCK), .LANES(LANES), .W(W), .OW(OW), .GW(GW)) dut (
        .clk(clk), .clr(clr), .start(start), .f_base(f_base), .base_a(base_a), .img_off(img_off), .img_base(img_base),
        .busy(busy), .done(done),
        .aw_en(aw_en), .aw_img(aw_img), .aw_f0(aw_f0), .aw_v(aw_v),
        .aw_row_en(1'b0), .aw_row_f(4'd0), .aw_row_v('{default: '0}),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .out_en(out_en), .out_img(out_img), .out_f0(out_f0), .out_v(out_v),
        .groups(groups), .clocks(clocks));

    initial begin
        int fd, k, waited, dummy;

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
        $display("NOTE fixture: dA %0dx%0d at %0d, rotated at %0d, %0d records", daR, daC, pa2, pa2m2, daNRec);
        checks++;
        if (pa2m2 != pa2 - 2) begin
            fails++;
            $display("FAIL: the rotated section declares point %0d and the gradient's is %0d", pa2m2, pa2);
        end

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int mode = 1; mode >= 0; mode--) begin
            mk_mode = (mode == 1) ? 1 : 2;          // the comparison below uses the same code
            // ---- EIGHT RUNS, one per block of sixteen images: fill that block's answers, run, and the block is done
            for (int blk = 0; blk < 8; blk++)
            for (int fg = 0; fg < NGB; fg++) begin
                for (int i = 0; i < BLOCK; i++)
                    for (int g = 0; g < (BLOCK / LANES); g++) begin
                        @(negedge clk);
                        aw_en  = 1'b1;
                        aw_img = 4'(i);
                        aw_f0  = 4'(g * LANES);
                        for (int l = 0; l < LANES; l++)
                            aw_v[l] = GW'(vDA[blk * BLOCK + i][fg * BLOCK + g * LANES + l]);
                    end
                @(negedge clk);
                aw_en = 1'b0;
                img_base = 16'(blk * BLOCK);
                f_base   = 16'(fg * BLOCK);
                @(negedge clk);
                start = 1'b1;
                @(negedge clk);
                start = 1'b0;
                while (busy !== 1'b1) @(negedge clk);
                waited = 0;
                while (done !== 1'b1 && waited < 400000) begin
                    if (out_en === 1'b1)
                        for (int f = 0; f < BLOCK; f++)
                            got[int'(out_img)][int'(out_f0) + f] = out_v[f];
                    waited++;
                    @(negedge clk);
                end
            end
            checks += 2;
            if (done !== 1'b1) begin fails++; $display("FAIL: mode %0d never finished", mk_mode); end
            if (groups !== 32'd16) begin
                fails++;
                $display("FAIL: mode %0d ran %0d blocks, one call is sixteen images", mk_mode, groups);
            end

            for (int i = 0; i < IMAX; i++)
                for (int f = 0; f < FMAX; f++) begin
                    logic [OW-1:0] want;
                    checks++;
                    if (mk_mode == 1)      want = OW'(vROT[i][f]);
                    else                   want = OW'(vREC[i][f]);
                    if ($signed(got[i][f]) !== $signed(want)) begin
                        fails++;
                        if (fails <= 12)
                            $display("FAIL: mode %0d image %0d feature %0d is %0d, expected %0d",
                                     mk_mode, i, f, longint'($signed(got[i][f])), longint'($signed(want)));
                    end
                end

            // ---- mode 0, every mask bit clear, once, at the end
            if (mode == 0) begin
                mk_mode = 0;
                for (int blk = 0; blk < 8; blk++)
                for (int fg = 0; fg < NGB; fg++) begin
                    for (int i = 0; i < BLOCK; i++)
                        for (int g = 0; g < (BLOCK / LANES); g++) begin
                            @(negedge clk);
                            aw_en  = 1'b1;
                            aw_img = 4'(i);
                            aw_f0  = 4'(g * LANES);
                            for (int l = 0; l < LANES; l++)
                                aw_v[l] = GW'(vDA[blk * BLOCK + i][fg * BLOCK + g * LANES + l]);
                        end
                    @(negedge clk);
                    aw_en = 1'b0;
                    img_base = 16'(blk * BLOCK);
                    f_base   = 16'(fg * BLOCK);
                    @(negedge clk);
                    start = 1'b1;
                    @(negedge clk);
                    start = 1'b0;
                    while (busy !== 1'b1) @(negedge clk);
                    waited = 0;
                    while (done !== 1'b1 && waited < 400000) begin
                        if (out_en === 1'b1)
                            for (int f = 0; f < BLOCK; f++)
                                got[int'(out_img)][int'(out_f0) + f] = out_v[f];
                        waited++;
                        @(negedge clk);
                    end
                end
                checks++;
                if (done !== 1'b1) begin fails++; $display("FAIL: the clear-mask run never finished"); end
                $display("NOTE mode 0: %0d clocks", clocks);
                for (int i = 0; i < IMAX; i++)
                    for (int f = 0; f < FMAX; f++) begin
                        checks++;
                        if ($signed(got[i][f]) !== '0) begin
                            fails++;
                            if (fails <= 12)
                                $display("FAIL: the clear mask left %0d at image %0d feature %0d",
                                         longint'($signed(got[i][f])), i, f);
                        end
                    end
            end
        end

        if (fails == 0)
            $display(" PASS: rot_mask 128 images by 64 features, rotation, true mask and clear mask, %0d checks, 0 failures",
                     checks);
        else
            $display("FAIL: rot_mask %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
