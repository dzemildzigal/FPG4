// tile_mem_bank5.sv
//
// One building block: five copies of the tile memory, one write port shared by all five, and five read ports that
// answer in the same clock. Bank A holds the activation, banks W0 to W3 hold one weight each.
//
// WHY FIVE COPIES RATHER THAN FIVE BANKS. A bank is a slice of one memory, and a read only reaches the bank that holds
// the address. The five blocks a step needs are one activation and four weights, and those sit in two places far apart:
// the activation at `ac_row + kb` and the four weights at `w_row + n0` to `w_row + n0 + 3`. No interleaving puts those
// five addresses in five different slices, because four of them are adjacent and the fifth is in another region. So each
// address gets its own copy of the WHOLE memory. A write goes to all five, at the same address, with the same data,
// which costs nothing because the write port of each copy is driven from the same signals.
//
// WHY THE PORTS ARE NAMED ONE BY ONE AND NOT AN ARRAY OF ARRAYS. The first version passed `payload_t rd_block[NB][BLOCK]`
// and connected `rd_block[b]` from inside a generate loop. It elaborated, it compiled, and on the bench every read came
// back as X: a slice of an unpacked array in a port connection is not something this flow carries. Five named ports cost
// forty lines of wiring and cannot be misread.
//
// WHAT IT COSTS AND WHAT IT BUYS. The array is DEPTH words of 72 bits in each copy, about four block RAM tiles each, so
// the design goes from about four tiles to about twenty. It buys all five reads in one clock, which is the entire point:
// see `forward_seq.sv`, where a step that needed six clocks needs one.
//
// COST: block RAM only, no LUT6 for the arrays.
`timescale 1ns/1ps

module tile_mem_bank5
  import fpg4_pkg::*;
#(
    parameter int unsigned DEPTH = 2048,
    parameter int unsigned AW    = 11
)(
    input  logic            clk,

    // ONE WRITE PORT, BROADCAST TO EVERY COPY
    input  logic            wr_en,
    input  logic [AW-1:0]   wr_addr,
    input  payload_t         wr_block[BLOCK],
    input  scale_t           wr_scale,

    // FIVE READ PORTS, EACH WITH ITS OWN ADDRESS, ALL ANSWERING NEXT CLOCK
    input  logic            rd_en,
    input  logic [AW-1:0]   rd_addr_a,
    input  logic [AW-1:0]   rd_addr_w0,
    input  logic [AW-1:0]   rd_addr_w1,
    input  logic [AW-1:0]   rd_addr_w2,
    input  logic [AW-1:0]   rd_addr_w3,
    output payload_t         rd_block_a[BLOCK],
    output payload_t         rd_block_w0[BLOCK],
    output payload_t         rd_block_w1[BLOCK],
    output payload_t         rd_block_w2[BLOCK],
    output payload_t         rd_block_w3[BLOCK],
    output scale_t           rd_scale_a,
    output scale_t           rd_scale_w0,
    output scale_t           rd_scale_w1,
    output scale_t           rd_scale_w2,
    output scale_t           rd_scale_w3
);

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_a (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_a), .rd_block(rd_block_a), .rd_scale(rd_scale_a));

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_w0 (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w0), .rd_block(rd_block_w0), .rd_scale(rd_scale_w0));

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_w1 (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w1), .rd_block(rd_block_w1), .rd_scale(rd_scale_w1));

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_w2 (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w2), .rd_block(rd_block_w2), .rd_scale(rd_scale_w2));

    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_w3 (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_w3), .rd_block(rd_block_w3), .rd_scale(rd_scale_w3));

endmodule
