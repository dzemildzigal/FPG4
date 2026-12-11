`timescale 1ns/1ps

// dw_addr: the address generator for one layer's `dW`, the address phase only, no memory.
//
// WHAT IT IS. `dW = A transpose times dZ`, reduced over the BATCH. `dgemm` walks one output element per pass, with four
// lanes along the output columns, and it asks for one block of the reduction on every `feed`. This block turns the
// sequencer's coordinates into the address of the two records that block needs.
//
// THE THREE WORDS THAT MAKE THE ADDRESSING FREE.
//
//   a TILE is sixteen features by sixteen images, held in sixteen BANKS, one feature per bank.
//   a BANK holds one feature, and its sixteen values are the sixteen images of one batch block.
//   a RECORD is one row read: all sixteen values of one bank, which is one feature across one batch block.
//
// A record is exactly what one lane's operand is, so a lane takes one record and no value ever moves. That is the whole
// of ADR-024 as this project now applies it: bank = feature, nibble = batch position.
//
//   the ACTIVATION operand for output row m is A[image][m] over sixteen images  ->  tile (m >> 4), bank (m & 15)
//   the GRADIENT operand for output column n is dZ[image][n] over the same sixteen images  ->  tile (n >> 4), bank
//   (n & 15)
//
// and the block along the reduction axis chooses WHICH sixteen images, and therefore which tile of the tensor:
//
//   tile = base + block * groups_per_batch_block + (feature >> 4)
//
// WHY ALL FOUR LANES SHARE ONE TILE. `LANES` is four and `n0` is a multiple of four, so the four columns of one element
// set always sit inside one group of sixteen. One tile index and four banks, not four tiles: the tile index is one
// adder and the banks are one addition of the lane number.
//
// WHY IT HOLDS NO MEMORY. The store's read structure is a decision with a cost (a four bank wide read port is about
// four times one row read), and it belongs to the layer loop where the tile store is built, not here. This block
// produces addresses and nothing else, so its bench can prove the addressing against Python's own accumulators with a
// plain array standing in for the store.
//
// EVERY VALUE THE RUN ACTS ON IS LATCHED WHEN THE RUN STARTS. The four bases and group counts belong to the run
// (docs/rtl-plan.md section 5.77): a caller that changes one mid run cannot move an address out from under it.

module dw_addr
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4       // output columns per element set, the sequencer's own number
)(
    input  logic                            clk,
    input  logic                            clr,

    // ONE RUN
    input  logic                            start,
    input  logic [15:0]                     base_a,    // the activation tensor's first tile
    input  logic [15:0]                     ng_a,      // activation tiles per batch block
    input  logic [15:0]                     base_g,    // the gradient tensor's first tile
    input  logic [15:0]                     ng_g,      // gradient tiles per batch block

    // THE SEQUENCER'S ADDRESS PHASE. These carry the NEXT block, one clock before `feed` asks for it, which is what a
    // store that answers one clock after it is asked needs.
    input  logic                            ahead,
    input  logic [15:0]                     a_m,
    input  logic [15:0]                     a_n0,
    input  logic [7:0]                      a_b,

    // THE ADDRESSES, valid on the clock `ahead` is high
    output logic [15:0]                     ta,        // the activation tile, one for all four lanes
    output logic [3:0]                      ba,        // the activation bank, the feature inside the tile
    output logic [15:0]                     tg,        // the gradient tile, one for all four lanes
    output logic [3:0]                      bg[LANES]  // the gradient banks, one class per lane
);

    logic [15:0] base_a_q, ng_a_q, base_g_q, ng_g_q;

    // A PRODUCT IS AS WIDE AS THE SUM OF ITS FACTORS (docs/rtl-plan.md, fault 99). `a_b` is eight bits and a group
    // count is sixteen, so the product needs twenty four and it is computed at thirty two, then narrowed at the port.
    logic [31:0] ta_w, tg_w;

    assign ta_w = 32'(base_a_q) + 32'(a_b) * 32'(ng_a_q) + 32'(a_m >> 4);
    assign tg_w = 32'(base_g_q) + 32'(a_b) * 32'(ng_g_q) + 32'(a_n0 >> 4);

    assign ta = 16'(ta_w);
    assign ba = a_m[3:0];
    assign tg = 16'(tg_w);

    // THE FOUR BANKS. `n0` is a multiple of four and a group holds sixteen, so adding the lane number cannot leave the
    // tile: the group part is `n0 >> 4` and the bank part is `(n0 + lane) & 15`.
    always_comb begin
        for (int l = 0; l < LANES; l++) bg[l] = 4'(a_n0[3:0] + 16'(l));
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            base_a_q <= '0;
            ng_a_q   <= '0;
            base_g_q <= '0;
            ng_g_q   <= '0;
        end else if (start) begin
            base_a_q <= base_a;
            ng_a_q   <= ng_a;
            base_g_q <= base_g;
            ng_g_q   <= ng_g;
        end
    end

endmodule
