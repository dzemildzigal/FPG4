`timescale 1ns/1ps

// tb_grad_window: the sixteen image window, at both sizes the backward pass needs.
//
// NO VECTOR FILE, AND THAT IS DELIBERATE. This block has no arithmetic, so the only thing a bench can get wrong is the
// plumbing, and a pattern beats a file: every cell holds a DIFFERENT value that encodes its own indexes,
//
//     value = 100000 * image + position
//
// so a row read out of place, a column read out of place, an off by one position, or a stale cell all produce a wrong
// number and the failure line names the cell. A file of real activations would mostly hold values that repeat.
//
// BOTH SIZES RUN. DUT_A is the layer's input window, 64 features of 40 bits. DUT_B is the loss gradient window, 16
// classes of 40 bits. One module serves both, and the bench proves the parameterisation rather than assuming it.
//
// THE SIX CHECKS.
//
//   1  every cell written comes back from the column read at its own position, all 16 * N of them
//   2  a second pass with a DIFFERENT and NEGATIVE pattern proves the memory is not shadowed by the first pass
//   3  `col_valid` is one clock after the read and low when no read was asked for
//   4  a column read that is asked for on consecutive clocks is answered every clock, so the port is pipelined and not
//      one read every other clock
//   5  overwriting ONE image's vector changes exactly that image's contribution and nothing else
//   6  the two sizes are independent, so a width taken from the wrong parameter cannot hide
//   7  THE DEPTH. DUT_A holds eight groups of sixteen images, which is a batch of 128, and every block is read back
//      separately. The pattern carries the block index, so a block read out of place names itself

module tb_grad_window
  import fpg4_pkg::*;
  ();

    localparam int NA = 64, NB = 16, DW = 40;
    localparam int BLK = 8, BAW = 3;          // DUT_A is the whole batch: eight groups of sixteen

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;

    // ---- DUT_A, the activation window
    logic wr_en_a = 1'b0, col_en_a = 1'b0;
    logic [BAW-1:0] wr_blk_a = '0, col_blk_a = '0;
    logic [3:0] wr_img_a = '0;
    logic [5:0] wr_pos_a = '0, col_pos_a = '0;
    logic signed [DW-1:0] wr_val_a = '0;
    logic signed [DW-1:0] col_vec_a[16];
    logic signed [DW-1:0] row_vec_a[16];
    logic col_valid_a, row_valid_a;

    grad_window #(.N(NA), .DW(DW), .AW(6), .NB(BLK), .BAW(BAW)) dut_a (
        .clk(clk), .clr(clr),
        .wr_en(wr_en_a), .wr_blk(wr_blk_a), .wr_img(wr_img_a), .wr_pos(wr_pos_a), .wr_val(wr_val_a),
        .col_en(col_en_a), .col_blk(col_blk_a), .col_pos(col_pos_a), .col_vec(col_vec_a), .col_valid(col_valid_a),
        .tr_en(1'b0), .row_vec(row_vec_a), .row_valid(row_valid_a));

    // ---- DUT_B, the loss gradient window
    logic wr_en_b = 1'b0, col_en_b = 1'b0;
    logic wr_blk_b = 1'b0, col_blk_b = 1'b0;
    logic [3:0] wr_img_b = '0;
    logic [3:0] wr_pos_b = '0, col_pos_b = '0;
    logic signed [DW-1:0] wr_val_b = '0;
    logic signed [DW-1:0] col_vec_b[16];
    logic signed [DW-1:0] row_vec_b[16];
    logic col_valid_b, row_valid_b;

    grad_window #(.N(NB), .DW(DW), .AW(4), .NB(1), .BAW(1)) dut_b (
        .clk(clk), .clr(clr),
        .wr_en(wr_en_b), .wr_blk(wr_blk_b), .wr_img(wr_img_b), .wr_pos(wr_pos_b), .wr_val(wr_val_b),
        .col_en(col_en_b), .col_blk(col_blk_b), .col_pos(col_pos_b), .col_vec(col_vec_b), .col_valid(col_valid_b),
        .tr_en(1'b0), .row_vec(row_vec_b), .row_valid(row_valid_b));

    int checks = 0, fails = 0, clocks = 0;

    // the pattern, in one place, so the writer and the checker cannot drift apart
    function automatic longint pat(input int blk, input int img, input int pos, input int pass);
        return (pass == 0) ? (10000000 * blk + 100000 * img + pos) : (-9999991 * blk - 99991 * img - 3 * pos - 1);
    endfunction

    task automatic fail_cell(input string who, input int img, input int pos, input longint got, input longint want);
        fails++;
        if (fails <= 12) $display("FAIL: %s image %0d position %0d got %0d want %0d", who, img, pos, got, want);
    endtask

    // write the whole window of DUT_A, every block, and read every column of every block back
    task automatic pass_a(input int pass);
        for (int blk = 0; blk < BLK; blk++)
            for (int img = 0; img < 16; img++)
                for (int pos = 0; pos < NA; pos++) begin
                    wr_en_a  = 1'b1;
                    wr_blk_a = BAW'(blk);
                    wr_img_a = 4'(img);
                    wr_pos_a = 6'(pos);
                    wr_val_a = DW'(pat(blk, img, pos, pass));
                    @(negedge clk);
                    clocks++;
                end
        wr_en_a = 1'b0;
        for (int blk = 0; blk < BLK; blk++)
            for (int pos = 0; pos < NA; pos++) begin
                col_en_a  = 1'b1;
                col_blk_a = BAW'(blk);
                col_pos_a = 6'(pos);
                @(negedge clk);
                col_en_a = 1'b0;
                clocks++;
                checks++;
                if (col_valid_a !== 1'b1) begin fails++; $display("FAIL: A block %0d position %0d gave no valid", blk, pos); end
                for (int img = 0; img < 16; img++) begin
                    checks++;
                    if (longint'(col_vec_a[img]) !== pat(blk, img, pos, pass))
                        fail_cell("A", img, pos, longint'(col_vec_a[img]), pat(blk, img, pos, pass));
                end
            end
        @(negedge clk);
        checks++;
        if (col_valid_a !== 1'b0) begin fails++; $display("FAIL: A col_valid high with no read"); end
    endtask

    task automatic pass_b(input int pass);
        for (int img = 0; img < 16; img++)
            for (int pos = 0; pos < NB; pos++) begin
                wr_en_b  = 1'b1;
                wr_img_b = 4'(img);
                wr_pos_b = 4'(pos);
                wr_val_b = DW'(pat(0, img, pos, pass));
                @(negedge clk);
                clocks++;
            end
        wr_en_b = 1'b0;
        // ALSO THE PIPELINED CASE: a read every clock, sixteen in a row, answered sixteen times
        for (int pos = 0; pos < NB; pos++) begin
            col_en_b  = 1'b1;
            col_pos_b = 4'(pos);
            @(negedge clk);
            clocks++;
            checks++;
            if (col_valid_b !== 1'b1) begin fails++; $display("FAIL: B position %0d gave no valid", pos); end
            for (int img = 0; img < 16; img++) begin
                checks++;
                if (longint'(col_vec_b[img]) !== pat(0, img, pos, pass))
                    fail_cell("B", img, pos, longint'(col_vec_b[img]), pat(0, img, pos, pass));
            end
        end
        col_en_b = 1'b0;
        @(negedge clk);
        checks++;
        if (col_valid_b !== 1'b0) begin fails++; $display("FAIL: B col_valid high with no read"); end
    endtask

    initial begin
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        pass_a(0);
        pass_b(0);
        pass_a(1);          // a different and negative pattern in the same memory
        pass_b(1);

        // -------------------------------------------------- overwrite ONE image of ONE block, and check the rest
        for (int pos = 0; pos < NA; pos++) begin
            wr_en_a  = 1'b1;
            wr_blk_a = BAW'(3);
            wr_img_a = 4'd5;
            wr_pos_a = 6'(pos);
            wr_val_a = DW'(7);
            @(negedge clk);
        end
        wr_en_a = 1'b0;
        for (int blk = 0; blk < BLK; blk++)
            for (int pos = 0; pos < NA; pos++) begin
                col_en_a  = 1'b1;
                col_blk_a = BAW'(blk);
                col_pos_a = 6'(pos);
                @(negedge clk);
                col_en_a = 1'b0;
                for (int img = 0; img < 16; img++) begin
                    checks++;
                    if (blk == 3 && img == 5) begin
                        if (longint'(col_vec_a[img]) !== 7) fail_cell("A overwrite", img, pos, longint'(col_vec_a[img]), 7);
                    end else begin
                        if (longint'(col_vec_a[img]) !== pat(blk, img, pos, 1))
                            fail_cell("A neighbour", img, pos, longint'(col_vec_a[img]), pat(blk, img, pos, 1));
                    end
                end
            end

        if (fails == 0)
            $display(" PASS: grad_window two sizes, %0d checks, 0 failures, %0d write clocks", checks, clocks);
        else
            $display("FAIL: grad_window %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
