// grad_window.sv
//
// One building block: the sixteen image window of the backward pass. It holds sixteen vectors of N integer values, and
// it reads them out the OTHER WAY ROUND: a whole vector in, one position across all sixteen vectors out.
//
// WHY A WINDOW IS NEEDED AT ALL. `dW = A^T dZ` sums over the batch, so one operand of the weight-gradient GEMM is
// sixteen values of the same feature taken from sixteen DIFFERENT images. The engine streams one image at a time, so
// those sixteen values do not exist at the same moment. They exist once sixteen images have arrived, and this block is
// the place they sit.
//
// THIS IS NOT A TRANSPOSE BUFFER. Nothing moves. A value goes in at (image, feature) and comes out at (feature, image),
// and those two are the SAME CELL of the same array read through a different pair of indexes. There is no pass over
// the data, no second copy, and no state that a round of eight images would have to flush.
//
// ONE BLOCK, TWO WINDOWS. The layer's input activation is 64 features of 40 bits. The loss gradient is 16 classes of
// 40 bits. Both are sixteen vectors of N values, so both are this block with a different N. The bench runs both.
//
// WHY SIXTEEN BANKS AND NOT ONE ARRAY. A column read touches sixteen different rows in one clock. Sixteen separate
// arrays give sixteen independent reads; one array gives one read and would need sixteen clocks. The rows are therefore
// declared as separate memories, indexed by the image.
//
// THE WINDOW HAS A DEPTH, AND ONE IS A LEGAL DEPTH. `dW` sums over the whole batch, and a batch of 128 is eight groups
// of sixteen images. Two arrangements are possible and both are this block:
//
//   NB = 8   the whole batch sits in the window, so one element set runs to completion in one pass and the lane holds
//            the accumulator. 128 images by 64 features by 40 bits is 41 kB, about nine block RAM tiles.
//   NB = 1   one group at a time, so the accumulators have to live in a store and be read and written eight times per
//            batch. Five kB, and the accumulator store joins the loop.
//
// The depth is a number and not a mode bit, and the address arithmetic is the same either way: a block is one more
// index on the same memory.
//
// NO ARITHMETIC, so nothing here can saturate, round or overflow. The value that goes in is the value that comes out.

`timescale 1ns/1ps

module grad_window
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 64,      // values per image
    parameter int unsigned DW  = 40,      // bits per value, signed
    parameter int unsigned AW  = 6,       // log2 of N, the position width
    parameter int unsigned NB  = 1,       // how many groups of sixteen images the window holds
    parameter int unsigned BAW = 1        // log2 of NB, the block index width
)(
    input  logic                     clk,
    input  logic                     clr,

    // WRITE: one value of one image. Sixteen images of N values are N*16 clocks and nothing is ever overwritten
    // before it is read.
    input  logic                     wr_en,
    input  logic [BAW-1:0]           wr_blk,
    input  logic [3:0]               wr_img,
    input  logic [AW-1:0]            wr_pos,
    input  logic signed [DW-1:0]     wr_val,

    // READ: one position across all sixteen images, one clock
    input  logic                     col_en,
    input  logic [BAW-1:0]           col_blk,
    input  logic [AW-1:0]            col_pos,
    input  logic                     tr_en,     // the record is a ROW of the block, not a column: a different index on the same memory
    output logic signed [DW-1:0]     col_vec[16],
    output logic                     col_valid
);

    // Sixteen rows per block, each row its own memory. A column read is one value from each row of one block.
    logic signed [DW-1:0] row_mem [NB][16][N];

    logic signed [DW-1:0] col_q [16];
    logic                 col_v_q;

    always_ff @(posedge clk) begin
        if (wr_en) row_mem[wr_blk][wr_img][wr_pos] <= wr_val;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            col_v_q <= 1'b0;
            for (int m = 0; m < 16; m++) col_q[m] <= '0;
        end else begin
            col_v_q <= col_en;
            if (col_en) for (int m = 0; m < 16; m++) col_q[m] <= tr_en ? row_mem[col_blk][col_pos][m] : row_mem[col_blk][m][col_pos];
        end
    end

    always_comb begin
        for (int m = 0; m < 16; m++) col_vec[m] = col_q[m];
    end

    assign col_valid = col_v_q;

endmodule
