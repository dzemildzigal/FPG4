// da_feeder.sv
//
// THE dA FAMILY'S JOINT between the tile store and the lanes. It is the twin of `lane_feeder` and it is a DIFFERENT
// feeder, not the same one with a mode bit, because the two gradients have different shapes and the store answers them
// through different ports:
//
//   dW = A^T dZ   reduces along the IMAGES. The activation operand of output row m is A[m][sixteen images], which is a
//                 RECORD the store already holds (bank = feature, payload = image), read with `row_en`. The gradient
//                 operand of a column is dZ[n][sixteen images], four of them, read with `quad_en`.
//
//   dA = dZ W^T   reduces along the CLASSES. The activation operand of output row i (one image) is dZ[i][sixteen
//                 classes] — sixteen values of ONE image across sixteen banks, which is exactly what the store's COLUMN
//                 read returns (ADR-024: the transpose is a position, not an operation). The weight operand of a column
//                 (one feature) is W[f][sixteen classes], four of them, a QUAD read of the weight copy.
//
// SO ONE CLOCK STILL SERVES BOTH OPERANDS: the column read and the quad read are two independent ports of the same store,
// and the address machine for this family, `da_addr`, produces the tile and the position for the one and the tile and the
// four banks for the other.
//
// THE SCALES: the gradient operand's scale is the dZ tile's, read with the column port; the weight operand's scale is the
// weight tile's, read with the quad port. A tile carries one scale code and it comes with the record.
//
// THE ROTATION IS NOT HERE. `fixp_train.rot_bwd` is `hadamard16` with the signs applied first and the point declared two
// lower, and `hadamard16` already applies the signs first. A feeder that also rotated would be a second place for the
// rotation to live.

`timescale 1ns/1ps

module da_feeder
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 4
)(
    input  logic                     clk,
    input  logic                     clr,

    input  logic                     start,
    input  logic [15:0]              base_z,
    input  logic [15:0]              ng_z,
    input  logic [15:0]              base_w,
    input  logic [15:0]              ng_w,

    input  logic                     ahead,
    input  logic [15:0]              a_m,
    input  logic [15:0]              a_n0,
    input  logic [7:0]               a_b,

    // THE STORE'S COLUMN READ: sixteen classes of one image
    output logic                     col_en,
    output logic [15:0]              col_tile,
    output logic [3:0]               col_nib,
    input  payload_t                 col_block[BLOCK],
    input  scale_t                   col_scale,
    input  logic                     col_valid,

    // THE STORE'S QUAD READ: four features, sixteen classes each
    output logic                     quad_en,
    output logic [15:0]              quad_tile,
    output logic [3:0]               quad_bank[LANES],
    input  payload_t                 quad_vec[LANES][BLOCK],
    input  scale_t                   quad_scale,
    input  logic                     quad_valid,

    output payload_t                 ia[LANES][BLOCK],
    output payload_t                 iw[LANES][BLOCK],
    output scale_t                   sc_a[LANES],
    output scale_t                   sc_w[LANES],

    output logic [15:0]              dbg_zt,
    output logic [3:0]               dbg_zp,
    output logic [15:0]              dbg_wt,
    output logic [3:0]               dbg_wbank,
    output logic                     dbg_issued
);

    logic [15:0] z_tile, w_tile;
    logic [3:0]  z_pos, w_bank[LANES];

    da_addr #(.LANES(LANES)) u_addr (
        .clk(clk), .clr(clr), .start(start),
        .base_z(base_z), .ng_z(ng_z), .base_w(base_w), .ng_w(ng_w),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .z_tile(z_tile), .z_pos(z_pos), .w_tile(w_tile), .w_bank(w_bank));

    // ONE CLOCK OF ADDRESS, THEN ONE OF DATA, on both ports at once.
    assign col_en   = ahead;
    assign col_tile = z_tile;
    assign col_nib  = z_pos;

    assign quad_en   = ahead;
    assign quad_tile = w_tile;
    assign quad_bank = w_bank;

    assign dbg_zt     = z_tile;
    assign dbg_zp     = z_pos;
    assign dbg_wt     = w_tile;
    assign dbg_wbank    = w_bank[0];
    assign dbg_issued = ahead;

    // The activation record is the same for all four lanes: every lane contributes the same image to its own product and
    // the lanes differ only in which feature they carry. The weight record differs per lane.
    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            for (int i = 0; i < BLOCK; i++) begin
                ia[l][i] = col_block[i];
                iw[l][i] = quad_vec[l][i];
            end
            sc_a[l] = col_scale;
            sc_w[l] = quad_scale;
        end
    end

endmodule
