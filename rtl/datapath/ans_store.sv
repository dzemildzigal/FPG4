`timescale 1ns/1ps

// ans_store: one layer's activation gradient, held between the reduction that makes it and the rotation that consumes it.
//
// WHY THIS BLOCK EXISTS. The reduction issues four values of one image per clock and cannot pause; the rotation reads sixteen
// images of one feature per clock. Neither shape is the other's, and the value has to sit somewhere between them. That
// somewhere is this store.
//
// THE TWO SHAPES, and both are properties of the reduction and the butterfly, not of this file:
//
//     write: four features of ONE image      `wr_v[LANES]` at `wr_img`, features `wr_f0` upward
//     read:  sixteen images of ONE feature   `col_vec[BLOCK]` at `col_pos`
//
// A transpose is not an operation here. The write puts a value in `mem[feature][image]` and the read walks the images of one
// feature along its low index, so the two shapes are two walks of the same array and no value ever moves twice.
//
// THE SIZE IS THE TENSOR, not the block. Eight image blocks of sixteen images and sixty four features is what a layer of one
// hundred and twenty eight images carries; the caller sends its own shape and the array is as large as the index space
// (fault 186's rule, applied at the declaration).

module ans_store
  import fpg4_pkg::*;
  #(
    parameter int unsigned BLOCK = 16,      // images per block, the rotation's unit
    parameter int unsigned LANES = 4,       // values written per clock
    parameter int unsigned W     = 48,      // the value width
    parameter int unsigned NB    = 8,       // image blocks held
    parameter int unsigned NF    = 64,      // features held
    parameter int unsigned AW    = 6,       // position width, log2 of NF
    parameter int unsigned BAW   = 3        // block width, log2 of NB
)(
    input  logic                 clk,
    input  logic                 clr,

    // THE REDUCTION'S SHAPE: one image, four features, one clock per take
    input  logic                 wr_en,
    input  logic [BAW-1:0]       wr_blk,
    input  logic [3:0]           wr_img,
    // THE FEATURE IDEX IS AS WIDE AS THE FEATURE SPACE, not as wide as a block: the reduction's group start runs to sixty,
    // and four bits hold fifteen (fault 197).
    input  logic [AW-1:0]        wr_f0,
    input  logic signed [W-1:0]  wr_v[LANES],

    // THE ROTATION'S SHAPE: one feature, sixteen images, one clock of latency
    input  logic                 col_en,
    input  logic [BAW-1:0]       col_blk,
    input  logic [AW-1:0]        col_pos,
    output logic signed [W-1:0]  col_vec[BLOCK],
    output logic                 col_valid,

    output logic [31:0]          n_written
);

    // THE ARRAY IS AS LARGE AS ITS INDEX SPACE: one entry per (image, feature).
    logic signed [W-1:0] mem [NB * BLOCK][NF];

    logic                col_v_q = 1'b0;
    logic [BAW-1:0]      col_blk_q;
    logic [AW-1:0]       col_pos_q;
    logic [31:0]         cnt_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            cnt_q <= '0;
        end else if (wr_en) begin
            for (int l = 0; l < LANES; l++)
                mem[{wr_blk, wr_img}][AW'(wr_f0 + AW'(l))] <= wr_v[l];
            cnt_q <= cnt_q + 32'(LANES);
        end
    end

    // THE READ IS REGISTERED, one clock, and the address travels with it: a caller that asks for (block, feature) on one
    // clock reads it on the next, and `col_valid` says when.
    always_ff @(posedge clk) begin
        if (clr) begin
            col_v_q <= 1'b0;
        end else begin
            col_v_q   <= col_en;
            col_blk_q <= col_blk;
            col_pos_q <= col_pos;
        end
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++)
            col_vec[i] = mem[{col_blk_q, 4'(i)}][col_pos_q];
    end

    assign col_valid = col_v_q;
    assign n_written = cnt_q;

endmodule
