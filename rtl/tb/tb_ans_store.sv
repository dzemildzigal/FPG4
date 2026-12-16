`timescale 1ns/1ps

// tb_ans_store: the two shapes, and the transpose that is not an operation.
//
// THE WRITE IS THE REDUCTION'S: four features of one image per clock. THE READ IS THE BUTTERFLY'S: sixteen images of one
// feature. The bench writes a value that names itself, `1000*img + feature`, so a read that returns the wrong image or the
// wrong feature says which one it returned instead of hiding behind an equal-looking number (fault 187's rule).

module tb_ans_store
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16, LANES = 4, W = 48;
    localparam int NB = 8, NF = 64, AW = 6, BAW = 3;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic wr_en = 1'b0;
    logic [BAW-1:0] wr_blk = '0;
    logic [3:0] wr_img = '0;
    logic [5:0] wr_f0 = '0;
    logic signed [W-1:0] wr_v[LANES];
    logic col_en = 1'b0;
    logic [BAW-1:0] col_blk = '0;
    logic [AW-1:0] col_pos = '0;
    logic signed [W-1:0] col_vec[BLOCK];
    logic col_valid;
    logic [31:0] n_written;

    ans_store #(.BLOCK(BLOCK), .LANES(LANES), .W(W), .NB(NB), .NF(NF), .AW(AW), .BAW(BAW)) dut (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_blk(wr_blk), .wr_img(wr_img), .wr_f0(wr_f0), .wr_v(wr_v),
        .col_en(col_en), .col_blk(col_blk), .col_pos(col_pos), .col_vec(col_vec), .col_valid(col_valid),
        .n_written(n_written));

    int checks = 0, fails = 0;
    logic signed [W-1:0] got[NB*BLOCK][NF];

    initial begin
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- WRITE the whole tensor, in the reduction's shape: block, image, four features
        for (int b = 0; b < NB; b++)
            for (int i = 0; i < BLOCK; i++)
                for (int f = 0; f < NF; f += LANES) begin
                    @(negedge clk);
                    wr_en  = 1'b1;
                    wr_blk = BAW'(b);
                    wr_img = 4'(i);
                    wr_f0  = 6'(f);
                    for (int l = 0; l < LANES; l++) wr_v[l] = W'((b * BLOCK + i) * 1000 + f + l);
                    @(negedge clk);
                    while (!dut.ready) @(negedge clk);   // the take is four clocks of read-modify-write
                    wr_en = 1'b0;
                end
        wr_en = 1'b0;
        @(negedge clk);

        checks++;
        if (n_written !== 32'(NB * BLOCK * NF)) begin
            fails++; $display("FAIL: %0d values were written, the tensor is %0d", n_written, NB * BLOCK * NF);
        end

        // ---- READ it back in the butterfly's shape: one feature, sixteen images
        for (int b = 0; b < NB; b++)
            for (int f = 0; f < NF; f++) begin
                @(negedge clk);
                col_en  = 1'b1;
                col_blk = BAW'(b);
                col_pos = AW'(f);
                @(negedge clk);
                col_en = 1'b0;
                checks++;
                if (col_valid !== 1'b1) begin
                    fails++; $display("FAIL: the read of block %0d feature %0d was not valid one clock later", b, f);
                end
                for (int i = 0; i < BLOCK; i++) begin
                    checks++;
                    if ($signed(col_vec[i]) !== $signed(W'((b * BLOCK + i) * 1000 + f))) begin
                        fails++;
                        if (fails <= 10)
                            $display("FAIL: block %0d feature %0d image %0d is %0d, the write put %0d there",
                                     b, f, i, longint'($signed(col_vec[i])), (b * BLOCK + i) * 1000 + f);
                    end
                end
                repeat (2) @(negedge clk);
            end

        // ---- REWRITE one image and read the neighbours, so a write that leaks sideways is visible
        @(negedge clk);
        wr_en  = 1'b1; wr_blk = 3'd2; wr_img = 4'd5; wr_f0 = 6'd8;
        for (int l = 0; l < LANES; l++) wr_v[l] = W'(-7 - l);
        @(negedge clk);
        while (!dut.ready) @(negedge clk);
        wr_en = 1'b0;
        @(negedge clk);
        @(negedge clk);
        col_en = 1'b1; col_blk = 3'd2; col_pos = AW'(8);
        @(negedge clk);
        col_en = 1'b0;
        checks++;
        if ($signed(col_vec[5]) !== $signed(W'(-7))) begin
            fails++; $display("FAIL: the rewrite of image 5 feature 8 read back %0d", longint'($signed(col_vec[5])));
        end
        checks++;
        if ($signed(col_vec[4]) !== $signed(W'((2 * BLOCK + 4) * 1000 + 8))) begin
            fails++; $display("FAIL: the rewrite of image 5 changed image 4");
        end
        checks++;
        if ($signed(col_vec[6]) !== $signed(W'((2 * BLOCK + 6) * 1000 + 8))) begin
            fails++; $display("FAIL: the rewrite of image 5 changed image 6");
        end
        checks++;
        if ($signed(col_vec[5]) !== $signed(W'(-7)) && $signed(col_vec[5]) === $signed(W'(-7 - 1))) begin
            fails++; $display("FAIL: feature 9 landed in feature 8");
        end

        if (fails == 0)
            $display(" PASS: ans_store 128 images by 64 features, four written per clock and sixteen read, %0d checks, 0 failures",
                     checks);
        else
            $display("FAIL: ans_store %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
