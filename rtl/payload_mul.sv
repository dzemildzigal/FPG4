// payload_mul.sv
//
// One building block: one payload times one payload, SIGN and magnitude. No multiplier, no adder, no clock.
// It is one 64-entry table plus one conditional negate.
//
// WHY IT NEEDS THE SIGN. A payload is E2M1, so it is plus or minus its magnitude. Sixteen products of mixed
// sign do not add up if the signs are thrown away, so the sign is carried here and the block sum is signed.
// THE SIGN IS THE FIRST VERSION'S BUG: this block dropped bit 3 and summed magnitudes only, which is correct
// only when all sixteen products happen to share a sign. Found 2026-11-29 while joining the lane.
//
// THE TABLE. The magnitude field takes 8 values, so two of them make 6 address bits, and 64 entries is one
// LUT6 per output bit. The magnitude product needs 8 bits, so the table is 8 LUT6. The sign costs one XOR and
// a conditional negate of 9 bits.
//
// WHY THERE IS NO FACTOR OF 1/4 HERE. The magnitude is in halves, so a product of magnitudes is four times the
// product of the payloads. That factor of 1/4 is two octaves of the constant exponent OFFSET (K0 - 2, which
// is 68 for UE6M2), so nothing divides.
//
// WORKED EXAMPLE: code 1101 on a is magnitude 6 and negative, code 0011 on b is magnitude 3 and positive.
// The magnitude product is 18 and the signs differ, so the output is -18.
`timescale 1ns/1ps

module payload_mul
  import fpg4_pkg::*;
(
  input  payload_t a,      // one payload, 4-bit code, sign in bit 3
  input  payload_t b,      // the other payload, 4-bit code, sign in bit 3
  output prod_t    p       // the signed product of the two payloads, -144 to +144
);

    // Index is {mag_a, mag_b}, so index = mag_a * 8 + mag_b.
    localparam logic [7:0] MAG[64] = '{
        8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0,      // a = 0.0
        8'd0, 8'd1, 8'd2, 8'd3, 8'd4, 8'd6, 8'd8, 8'd12,     // a = 0.5
        8'd0, 8'd2, 8'd4, 8'd6, 8'd8, 8'd12, 8'd16, 8'd24,    // a = 1.0
        8'd0, 8'd3, 8'd6, 8'd9, 8'd12, 8'd18, 8'd24, 8'd36,   // a = 1.5
        8'd0, 8'd4, 8'd8, 8'd12, 8'd16, 8'd24, 8'd32, 8'd48,  // a = 2.0
        8'd0, 8'd6, 8'd12, 8'd18, 8'd24, 8'd36, 8'd48, 8'd72, // a = 3.0
        8'd0, 8'd8, 8'd16, 8'd24, 8'd32, 8'd48, 8'd64, 8'd96, // a = 4.0
        8'd0, 8'd12, 8'd24, 8'd36, 8'd48, 8'd72, 8'd96, 8'd144 // a = 6.0
    };

    logic [7:0]      mag;
    logic            sgn;

    assign mag = MAG[{a[PAYLOAD_MAG_W-1:0], b[PAYLOAD_MAG_W-1:0]}];
    assign sgn = a[PAYLOAD_W-1] ^ b[PAYLOAD_W-1];
    // A conditional negate is an invert and an add of the sign bit, so it is 9 LUT6 and a short carry.
    assign p   = ($signed({1'b0, mag}) ^ {PROD_W{sgn}}) + sgn;

endmodule
