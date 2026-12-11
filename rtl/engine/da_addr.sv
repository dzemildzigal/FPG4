`timescale 1ns/1ps

// da_addr: the address generator for one layer's `dA`, the address phase only, no memory.
//
// WHAT IT IS. `dA = dZ times W transpose`, reduced over the CLASSES. `dgemm` walks one output element per pass, four
// lanes along the output features, and asks for one block of the reduction on every `feed`. This block turns the
// sequencer's coordinates into the address of the two records that block needs.
//
// THE SAME EXPRESSION AS `dw_addr`, WITH THE AXES SWAPPED. That is the whole of it, and it is worth saying plainly
// because it is the reason one generator shape serves both families:
//
//                reduced over        the record holds        read
//   dW           the batch           one feature             a tile ROW (bank = feature, positions = images)
//   dA           the classes         one class group         a tile COLUMN on the gradient side (one image, all banks)
//
// The two operands of `dA` are not the same kind of read, and that is the difference from `dW`:
//
//   dZ, the first operand:  dZ[image][class] over sixteen classes of ONE image, so the sixteen values are sixteen
//                           BANKS at one position. That is a COLUMN read, and one record serves all four lanes.
//   W, the second operand:  W[class][feature] over the sixteen classes of ONE feature, so the sixteen values are one
//                           bank at sixteen positions. That is a ROW read, and four lanes need four banks of the same
//                           tile.
//
// `W` IS THE COPY BANKED ALONG ITS CLASS AXIS. A weight has two consumers: the forward pass reduces over the features
// and `dA` reduces over the classes, so the two want records that run along different axes. This project keeps two
// copies for now (docs/backward_datapath.md, section 9), and this block addresses the one that runs along the classes:
// bank = feature, position = class.
//
//   gradient tile  = base_z + (image >> 4) * groups_z + class_block      position = image & 15
//   weight   tile  = base_w + class_block * groups_w + (feature >> 4)    bank     = (feature + lane) & 15
//
// Both bases and both group counts are latched when the run starts, because every value a run acts on belongs to the
// run (docs/rtl-plan.md section 5.77).

module da_addr
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4
)(
    input  logic                            clk,
    input  logic                            clr,

    // ONE RUN
    input  logic                            start,
    input  logic [15:0]                     base_z,    // the gradient tensor's first tile
    input  logic [15:0]                     ng_z,      // gradient tiles per image block
    input  logic [15:0]                     base_w,    // the weight copy's first tile
    input  logic [15:0]                     ng_w,      // weight tiles per class block

    // THE SEQUENCER'S ADDRESS PHASE: the NEXT block, one clock before `feed` wants it
    input  logic                            ahead,
    input  logic [15:0]                     a_m,       // the image
    input  logic [15:0]                     a_n0,      // the first output feature of the element set
    input  logic [7:0]                      a_b,       // the block along the classes

    // THE ADDRESSES, valid on the clock `ahead` is high
    output logic [15:0]                     z_tile,    // the gradient tile, one for all four lanes
    output logic [3:0]                      z_pos,     // the image inside its block, the column read's position
    output logic [15:0]                     w_tile,    // the weight tile, one for all four lanes
    output logic [3:0]                      w_bank[LANES]
);

    logic [15:0] base_z_q, ng_z_q, base_w_q, ng_w_q;

    // A PRODUCT IS AS WIDE AS THE SUM OF ITS FACTORS (fault 99), so both products are computed at thirty two bits and
    // narrowed once at the port.
    logic [31:0] z_tile_w, w_tile_w;

    assign z_tile_w = 32'(base_z_q) + 32'(a_m >> 4) * 32'(ng_z_q) + 32'(a_b);
    assign w_tile_w = 32'(base_w_q) + 32'(a_b) * 32'(ng_w_q) + 32'(a_n0 >> 4);

    assign z_tile = 16'(z_tile_w);
    assign z_pos  = a_m[3:0];
    assign w_tile = 16'(w_tile_w);

    // FOUR BANKS, ONE FEATURE EACH. `n0` is a multiple of four and a group holds sixteen, so the four features of one
    // element set always sit in one tile.
    always_comb begin
        for (int l = 0; l < LANES; l++) w_bank[l] = 4'(a_n0[3:0] + 16'(l));
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            base_z_q <= '0;
            ng_z_q   <= '0;
            base_w_q <= '0;
            ng_w_q   <= '0;
        end else if (start) begin
            base_z_q <= base_z;
            ng_z_q   <= ng_z;
            base_w_q <= base_w;
            ng_w_q   <= ng_w;
        end
    end

endmodule
