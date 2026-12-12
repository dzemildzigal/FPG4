// lane_feeder.sv
//
// THE JOINT BETWEEN THE TILE STORE AND THE LANES. `dgemm` asks for one block pair per `feed` and gives the coordinates of
// the next one a clock early on `ahead`. `tile_bank16` answers a row read and a four-bank read in ONE clock, registered.
// So the address has to be issued on the `ahead` clock and the data is then valid on the `feed` clock, which is exactly
// why `ahead` exists.
//
// WHAT IT OWNS. The address of each operand, the issue of the two reads, and the placement of the answers on the lane's
// ports. It does not own the tile index map: `dw_addr` does, and this file passes its numbers through unchanged.
//
// THE TWO OPERANDS, and why the store can serve both in one clock:
//
//   the ACTIVATION operand for output row m is A[m][sixteen images]     one ROW read, one bank, all lanes share it
//   the GRADIENT operand for output column n is dZ[n][sixteen images]   one QUAD read, four banks, one a lane
//
// `dw_addr` returns one activation tile and bank for every lane and one gradient tile with four banks, so the store sees
// one tile index per port and sixteen bank selectors, and it answers in a clock. Nothing is transposed and nothing is
// copied: a record is sixteen values along the reduction axis because the encoder chose those sixteen (ADR-024).
//
// THE SCALE COMES WITH THE RECORD. A block's scale code is the tile's, read once per record and not per value, so the
// lane's two scale ports are driven from `row_scale` and `quad_scale`.
//
// THIS IS THE dW FAMILY ONLY. `dA = dZ W^T` reduces along the classes and its two operands are the gradient tensor and
// the store; `da_addr` owns those addresses and a feeder for them is the next block. Keeping the two families in one
// file would mean a mode bit on the lane's operand ports, and the lane needs no mode bit (ADR-024).

`timescale 1ns/1ps

module lane_feeder
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 4
)(
    input  logic                     clk,
    input  logic                     clr,

    // THE RUN. `dw_addr` latches these when `start` arrives.
    input  logic                     start,
    input  logic [15:0]              base_a,     // the activation tensor's first tile
    input  logic [15:0]              ng_a,       // activation tiles per batch block
    input  logic [15:0]              base_g,     // the gradient tensor's first tile
    input  logic [15:0]              ng_g,       // gradient tiles per batch block

    // FROM THE SEQUENCER
    input  logic                     ahead,      // the coordinates below belong to the NEXT feed
    input  logic [15:0]              a_m,
    input  logic [15:0]              a_n0,
    input  logic [7:0]               a_b,

    // THE STORE'S TWO READS
    output logic                     row_en,
    output logic [15:0]              row_tile,
    output logic [3:0]               row_bank,
    input  payload_t                 row_block[BLOCK],
    input  scale_t                   row_scale,
    input  logic                     row_valid,

    output logic                     quad_en,
    output logic [15:0]              quad_tile,
    output logic [3:0]               quad_bank[LANES],
    input  payload_t                 quad_vec[LANES][BLOCK],
    input  scale_t                   quad_scale,
    input  logic                     quad_valid,

    // TO THE LANES
    output payload_t                 ia[LANES][BLOCK],
    output payload_t                 iw[LANES][BLOCK],
    output scale_t                   sc_a[LANES],
    output scale_t                   sc_w[LANES],

    // WHAT WAS ISSUED, for the bench: the transport, not the verdict
    output logic [15:0]              dbg_ta,
    output logic [3:0]               dbg_ba,
    output logic [15:0]              dbg_tg,
    output logic [3:0]               dbg_bg0,
    output logic                     dbg_issued
);

    logic [15:0] ta, tg;
    logic [3:0]  ba, bg[LANES];

    dw_addr #(.LANES(LANES)) u_addr (
        .clk(clk), .clr(clr), .start(start),
        .base_a(base_a), .ng_a(ng_a), .base_g(base_g), .ng_g(ng_g),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .ta(ta), .ba(ba), .tg(tg), .bg(bg));

    // ONE CLOCK OF ADDRESS, THEN ONE OF DATA. The store registers its outputs, so the address issued on the `ahead`
    // clock is answered on the `feed` clock.
    assign row_en   = ahead;
    assign row_tile = ta;
    assign row_bank = ba;

    assign quad_en   = ahead;
    assign quad_tile = tg;
    assign quad_bank = bg;

    assign dbg_ta     = ta;
    assign dbg_ba     = ba;
    assign dbg_tg     = tg;
    assign dbg_bg0    = bg[0];
    assign dbg_issued = ahead;

    // THE LANE'S PORTS, taken from the store's registered answers. Every lane shares the activation record and its scale;
    // each lane has its own gradient record, and the four records of a quad read share one tile's scale code.
    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            for (int i = 0; i < BLOCK; i++) begin
                ia[l][i] = row_block[i];
                iw[l][i] = quad_vec[l][i];
            end
            sc_a[l] = row_scale;
            sc_w[l] = quad_scale;
        end
    end

endmodule
