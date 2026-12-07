// tile_mem_bank4.sv
//
// One building block: the tile memory with one copy of the weights split four ways, instead of five whole copies.
//
// WHY THIS EXISTS. `tile_mem_bank5` keeps FIVE copies of the whole memory so five reads can answer in one clock: one
// activation bank and four weight banks, each bank a full copy. Measured on build 75 that costs 35 of the 140 block RAM
// tiles for 2,048 blocks, and it caps the memory at 2,048 blocks, which is why a 784-64-64-10 model does not fit.
//
// THE FIVE ADDRESSES DO NOT NEED FIVE COPIES. A step reads one activation block at `ac_row + kb` and four weight blocks
// at `w_row + n0` to `w_row + n0 + 3`. The four weight addresses are CONSECUTIVE. Four consecutive addresses always take
// four different values of the low two bits, and the low two bits are what a four way interleave slices by. So one copy
// of the weights, split into four banks by `addr[1:0]`, serves all four weight reads in one clock. The activation keeps
// its own copy because its address is in another region and can collide with any of the four.
//
// WHAT IT COSTS. One copy of the weights plus one copy of everything = about two fifths of the block RAM, and the block
// depth per bank is a quarter, so the capacity per tile is four times higher. No lookup tables: the bank is a wire.
//
// THE RULE THAT MAKES IT FREE, AND IT IS A DESCRIPTOR RULE. Lane `i` always reads bank `i`, so the four addresses must
// start on a multiple of four and run up. A crossbar would lift that and cost about twelve hundred lookup tables, which
// is a seventh of the whole design, for a case the sequencer never produces. So the rule is `wc_base` is a multiple of
// four and `n_count` is a multiple of four, and the exporter pads the last layer to a multiple of four with columns of
// zeros. `tb_tile_mem_bank4` measures what happens when the rule is broken: the block reads a different answer from
// `tile_mem_bank5`, so a broken rule is a visible mismatch and not a wrong answer that looks right.
//
// THE FOUR BANK INSTANCES ARE WRITTEN OUT AND NOT GENERATED, for the reason `tile_mem_bank5` records: a slice of an
// unpacked array in a port connection does not survive this flow, and it fails as silent X on the bench.
`timescale 1ns/1ps

module tile_mem_bank4
  import fpg4_pkg::*;
#(
    parameter int unsigned DEPTH = 2048,
    parameter int unsigned AW    = 11
)(
    input  logic            clk,

    // ONE WRITE PORT. THE ADDRESS DECIDES WHICH BANK, AND EVERY COPY OF THE ACTIVATION TAKES IT TOO.
    input  logic            wr_en,
    input  logic [AW-1:0]   wr_addr,
    input  payload_t        wr_block[BLOCK],
    input  scale_t          wr_scale,

    // FIVE READ PORTS, ALL ANSWERING NEXT CLOCK. THE FOUR WEIGHT ADDRESSES MUST BE CONSECUTIVE FROM A MULTIPLE OF FOUR
    input  logic            rd_en,
    input  logic [AW-1:0]   rd_addr_a,
    input  logic [AW-1:0]   rd_addr_w0,
    input  logic [AW-1:0]   rd_addr_w1,
    input  logic [AW-1:0]   rd_addr_w2,
    input  logic [AW-1:0]   rd_addr_w3,
    output payload_t        rd_block_a[BLOCK],
    output payload_t        rd_block_w0[BLOCK],
    output payload_t        rd_block_w1[BLOCK],
    output payload_t        rd_block_w2[BLOCK],
    output payload_t        rd_block_w3[BLOCK],
    output scale_t          rd_scale_a,
    output scale_t          rd_scale_w0,
    output scale_t          rd_scale_w1,
    output scale_t          rd_scale_w2,
    output scale_t          rd_scale_w3
);

    // THE BANK DEPTH IS A QUARTER AND ITS ADDRESS IS THE TOP BITS, which is wiring and not arithmetic.
    localparam int unsigned BW  = (AW > 2) ? (AW - 2) : 1;
    localparam int unsigned BD  = (DEPTH + 3) / 4;

    // THE ACTIVATION KEEPS A WHOLE COPY, because its address is anywhere in the memory.
    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_a (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_a), .rd_block(rd_block_a), .rd_scale(rd_scale_a));

    // THE FOUR WEIGHT BANKS. Bank `b` takes the writes whose low two bits are `b`, and lane `b` reads it.
    tile_mem #(.DEPTH(BD), .AW(BW)) u_w0 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd0)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w0[AW-1:2]), .rd_block(rd_block_w0), .rd_scale(rd_scale_w0));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w1 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd1)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w1[AW-1:2]), .rd_block(rd_block_w1), .rd_scale(rd_scale_w1));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w2 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd2)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w2[AW-1:2]), .rd_block(rd_block_w2), .rd_scale(rd_scale_w2));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w3 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd3)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w3[AW-1:2]), .rd_block(rd_block_w3), .rd_scale(rd_scale_w3));

endmodule
