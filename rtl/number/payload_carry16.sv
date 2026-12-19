// payload_carry16.sv
//
// Sixteen payload pairs of one block go in, and sixteen numbers that the adder tree can sum come out. It is the
// same job as `payload_mul16`, done in a form that costs less, and the lane imports THIS one.
//
// WHY THE SIGN IS NOT IN EVERY PRODUCT. The signed product in `payload_mul` costs 24 LUT6 and the unsigned
// magnitude product costs 8. The difference is the two's complement negation: invert the bits, then add one.
// Sixteen of those cost 384 LUT6 in `payload_mul16`, which is more than half of the lane.
//
// THE TRICK. A sum of signed numbers needs one negation per term. It does not need one CARRY per term.
// Write the negation of a value v as ~v + 1. Then
//     sum of sixteen signed terms = sum of the sixteen inverted magnitudes + the COUNT of the negatives.
// The "plus one" of every term becomes one small constant that the adder tree adds once.
//
// WHAT IT OUTPUTS. `q` is the magnitude, complemented when the sign bit is set, at the thirteen bit width of the
// block sum. negcnt is how many of the sixteen products are negative, 0 to 16. block_sum16_c adds the sixteen
// values and then adds the count.
`timescale 1ns/1ps

module payload_carry16
    import fpg4_pkg::*;
(
    input  payload_t a[BLOCK],
    input  payload_t b[BLOCK],
    output logic [7:0]        m[BLOCK],   // the unsigned product magnitude, 0 to 144
    output logic [BLOCK-1:0]  rep_o,      // one bit per element: 1 means the product is negative
    output logic [4:0]        negcnt      // how many of the sixteen products are negative
);

    // The same sixty-four entry table that payload_mul holds, indexed by {code_a, code_b}. Four bits per entry
    // would hold it, but eight keep this file a copy of the shipping table and not a new table.
    localparam logic [7:0] MP[64] = '{
        8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0,
        8'd0, 8'd1, 8'd2, 8'd3, 8'd4, 8'd6, 8'd8, 8'd12,
        8'd0, 8'd2, 8'd4, 8'd6, 8'd8, 8'd12, 8'd16, 8'd24,
        8'd0, 8'd3, 8'd6, 8'd9, 8'd12, 8'd18, 8'd24, 8'd36,
        8'd0, 8'd4, 8'd8, 8'd12, 8'd16, 8'd24, 8'd32, 8'd48,
        8'd0, 8'd6, 8'd12, 8'd18, 8'd24, 8'd36, 8'd48, 8'd72,
        8'd0, 8'd8, 8'd16, 8'd24, 8'd32, 8'd48, 8'd64, 8'd96,
        8'd0, 8'd12, 8'd24, 8'd36, 8'd48, 8'd72, 8'd96, 8'd144
    };

    logic [BLOCK-1:0] rep;               // one bit per element: 1 means the product is negative

    for (genvar i = 0; i < BLOCK; i++) begin : g_mul
        assign rep[i] = a[i][PAYLOAD_W-1] ^ b[i][PAYLOAD_W-1];
        assign m[i]   = MP[{a[i][PAYLOAD_MAG_W-1:0], b[i][PAYLOAD_MAG_W-1:0]}];
    end
    assign rep_o  = rep;
    assign negcnt = 5'($countones(rep));

endmodule
