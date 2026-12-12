`timescale 1ns/1ps

// tb_ans_block16: the block that puts the right sixteen values in front of the butterfly.
//
// The check is analytic on purpose. A memory's job is to give back what it was given, so the value written at (feature,
// image) is `image * 1000 + feature`, which fails visibly if either index is transposed, dropped or shared: a transposed
// block reads `feature * 1000 + image`, and a bank collision loses a whole feature.
//
// THREE THINGS ARE CHECKED, and the third is the one a careless bench misses:
//   1. every read gives the sixteen features of the image asked for
//   2. the last block written wins, because a second fill must overwrite and not accumulate
//   3. an all-zero feature and a single-bit feature both survive, which all-ones would hide (fault 164's rule)

module tb_ans_block16
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16, LANES = 4, AW = 48;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic                 wr_en = 1'b0;
    logic [3:0]           wr_img = '0, wr_f0 = '0;
    logic signed [AW-1:0] wr_v[LANES];
    logic                 rd_en = 1'b0;
    logic [3:0]           rd_img = '0;
    logic signed [AW-1:0] rd_vec[BLOCK];
    logic                 rd_valid;
    logic [31:0]          n_written;

    ans_block16 #(.BLOCK(BLOCK), .LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_img(wr_img), .wr_f0(wr_f0), .wr_v(wr_v),
        .rd_en(rd_en), .rd_img(rd_img), .rd_vec(rd_vec), .rd_valid(rd_valid),
        .n_written(n_written));

    int checks = 0, fails = 0;

    task automatic fill(input int scale_img, input int scale_feat);
        begin
            for (int i = 0; i < BLOCK; i++) begin
                for (int g = 0; g < BLOCK / LANES; g++) begin
                    @(negedge clk);
                    wr_en  = 1'b1;
                    wr_img = 4'(i);
                    wr_f0  = 4'(g * LANES);
                    for (int l = 0; l < LANES; l++) wr_v[l] = AW'((i * scale_img) + ((g * LANES + l) * scale_feat));
                end
            end
            @(negedge clk);
            wr_en = 1'b0;
        end
    endtask

    task automatic sweep(input int scale_img, input int scale_feat, input string what);
        begin
            for (int i = 0; i < BLOCK; i++) begin
                @(negedge clk);
                rd_en  = 1'b1;
                rd_img = 4'(i);
                @(negedge clk);
                checks++;
                if (rd_valid !== 1'b1) begin fails++; $display("FAIL: %s image %0d gave no valid", what, i); end
                for (int f = 0; f < BLOCK; f++) begin
                    checks++;
                    if (longint'($signed(rd_vec[f])) !== longint'((i * scale_img) + (f * scale_feat))) begin
                        fails++;
                        if (fails <= 10)
                            $display("FAIL: %s image %0d feature %0d is %0d, expected %0d",
                                     what, i, f, longint'($signed(rd_vec[f])), (i * scale_img) + (f * scale_feat));
                    end
                end
            end
            @(negedge clk);
            rd_en = 1'b0;
        end
    endtask

    initial begin
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // 1. a block where every value is distinct, so a transposed index cannot pass
        fill(1000, 1);
        sweep(1000, 1, "distinct");
        $display("NOTE block: %0d values written", n_written);

        // 2. the second fill must overwrite; an accumulator would double the numbers
        fill(1000, 1);
        sweep(1000, 1, "rewrite");

        // 3. zeros and a single set bit, which all-ones would hide
        fill(0, 0);
        sweep(0, 0, "zeros");
        fill(0, 1);
        begin
            // one bit in one place: feature 3 of image 5 is the only non-zero entry
            for (int i = 0; i < BLOCK; i++) begin
                for (int g = 0; g < BLOCK / LANES; g++) begin
                    @(negedge clk);
                    wr_en  = 1'b1;
                    wr_img = 4'(i);
                    wr_f0  = 4'(g * LANES);
                    for (int l = 0; l < LANES; l++)
                        wr_v[l] = AW'(((i == 5) && ((g * LANES + l) == 3)) ? 1 : 0);
                end
            end
            @(negedge clk);
            wr_en = 1'b0;
            for (int i = 0; i < BLOCK; i++) begin
                @(negedge clk);
                rd_en  = 1'b1;
                rd_img = 4'(i);
                @(negedge clk);
                for (int f = 0; f < BLOCK; f++) begin
                    checks++;
                    if (longint'($signed(rd_vec[f])) !== longint'(((i == 5) && (f == 3)) ? 1 : 0)) begin
                        fails++;
                        if (fails <= 10)
                            $display("FAIL: single bit image %0d feature %0d is %0d",
                                     i, f, longint'($signed(rd_vec[f])));
                    end
                end
            end
            @(negedge clk);
            rd_en = 1'b0;
        end

        if (fails == 0)
            $display(" PASS: ans_block16 %0d checks, 0 failures, sixteen banks by sixteen entries, one transpose for free",
                     checks);
        else
            $display("FAIL: ans_block16 %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
