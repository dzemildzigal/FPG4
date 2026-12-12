// ans_block16.sv
//
// THE SIXTEEN BY SIXTEEN ANSWER BLOCK, and the whole reason it exists is that the reduction and the rotation group the
// same 256 numbers the other way round.
//
//   the reduction answers, per `take`, FOUR features of ONE image    -> acc[0..3] at (image, feature)
//   `rot_bwd` mixes SIXTEEN FEATURES OF ONE IMAGE                    -> hadamard16 needs a row of sixteen features
//
// In the tile store the two groupings are two ports of the same words (ADR-024). Here they are two ports of the same
// register bank: write ONE VALUE at (feature, image), read SIXTEEN FEATURES at one image. Sixteen banks, one per
// feature, each sixteen deep, one per image. A read is sixteen banks' entry at one index, which is a wire each and no
// shifting — the transpose is a port, not an operation.
//
// WHY A BLOCK AND NOT THE WHOLE TENSOR. `hadamard16` is a butterfly over sixteen values, so sixteen is the only size that
// matters; a layer's dA blocks along features in groups of sixteen and each group rotates on its own. The block is
// therefore 256 entries of the answer width, which is sixteen small memories of sixteen words.
//
// THE WRITE PORT IS FOUR WIDE because the reduction hands over four lanes' answers in one clock. All four land in the same
// image (the reduction's row) at four neighbouring features, and a feature IS a bank, so the four writes never collide.
//
// THE READ PORT IS SIXTEEN WIDE and takes one image. `rd_img` selects it, and the sixteen values come out in bank order,
// which is feature order, which is the order `hadamard16` wants.

`timescale 1ns/1ps

module ans_block16
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,      // entries per bank: images per block
    parameter int unsigned LANES = 4,       // writes per clock
    parameter int unsigned AW    = 48       // the answer width
)(
    input  logic                     clk,
    input  logic                     clr,

    input  logic                     wr_en,
    input  logic [3:0]               wr_img,          // which image, inside the block
    input  logic [3:0]               wr_f0,           // the first feature of this write group
    input  logic signed [AW-1:0]     wr_v[LANES],

    // THE ROW WRITE: sixteen images of ONE feature in a single clock. The reduction hands over four features of one image
    // per clock and an answer window hands over sixteen images of one feature; the two are the same 256 values, so a block
    // that can only be filled one way cannot be filled from a window.
    input  logic                     wr_row_en,
    input  logic [3:0]               wr_row_f,
    input  logic signed [AW-1:0]     wr_row_v[BLOCK],

    input  logic                     rd_en,
    input  logic [3:0]               rd_img,
    output logic signed [AW-1:0]     rd_vec[BLOCK],
    output logic                     rd_valid,

    output logic [31:0]              n_written
);

    // SIXTEEN BANKS, ONE PER FEATURE, SIXTEEN ENTRIES, ONE PER IMAGE.
    logic signed [AW-1:0] bank [BLOCK][BLOCK];
    logic                 rd_v_q = 1'b0;
    logic [31:0]          cnt_q = '0;

    // THE FEATURE OF LANE l IS wr_f0 + l, and `wr_f0` is a multiple of four because the reduction walks the columns four at
    // a time. The bank index is that feature's low four bits, which is what the reduction gives.
    always_ff @(posedge clk) begin
        if (clr) begin
            cnt_q <= '0;
        end else if (wr_en) begin
            for (int l = 0; l < LANES; l++) bank[4'(wr_f0 + 4'(l))][wr_img] <= wr_v[l];
            cnt_q <= cnt_q + 32'(LANES);
        end else if (wr_row_en) begin
            for (int i = 0; i < BLOCK; i++) bank[wr_row_f][i] <= wr_row_v[i];
            cnt_q <= cnt_q + 32'(BLOCK);
        end
    end

    // ONE IMAGE, SIXTEEN FEATURES, IN BANK ORDER. A read is one entry from each bank, so no value moves and no value is
    // selected out of a wide word.
    always_ff @(posedge clk) begin
        if (clr) begin
            rd_v_q <= 1'b0;
            for (int f = 0; f < BLOCK; f++) rd_vec[f] <= '0;
        end else begin
            rd_v_q <= rd_en;
            if (rd_en) begin
                for (int f = 0; f < BLOCK; f++) rd_vec[f] <= bank[f][rd_img];
            end
        end
    end

    assign rd_valid  = rd_v_q;
    assign n_written = cnt_q;

endmodule
