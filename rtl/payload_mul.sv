// payload_mul.sv
//
// One building block: one payload magnitude times one payload magnitude. It has NO multiplier, NO adder
// and NO clock. It is a table with 64 entries.
//
// HOW IT WORKS
//   The payload magnitude takes 8 values, so the magnitude field is 3 bits. Two of them make 6 address
//   bits, and 64 entries is exactly one LUT6 per output bit. The product needs 8 bits, so the whole
//   multiplier is EIGHT LUT6 and no DSP slice.
//
// WHY THERE IS NO FACTOR OF 1/4 HERE
//   The magnitude is in halves, so a product of magnitudes is four times the product of the payloads.
//   The factor of 1/4 is not in this block. It is the exponent K0, which is a constant added to the
//   block exponent. A constant exponent is a wire, so nothing divides.
//
// WORKED EXAMPLE, code 101 on a and code 011 on b
//   a has magnitude 6 halves, which is 3.0 of the block scale
//   b has magnitude 3 halves, which is 1.5 of the block scale
//   the index is 101_011 = 43, and the table gives 8'd18, which is 6 times 3
`timescale 1ns/1ps

module payload_mul
  import fpg4_pkg::*;
(
  input  payload_mag_t a,      // the magnitude field of the first payload, 3-bit value
  input  payload_mag_t b,      // the magnitude field of the second payload, 3-bit value
  output prod_t        p       // a times b, in halves squared, 0 to 144, 8-bit value
);

    // Index is {a, b}, so index = a * 8 + b.
    localparam prod_t PROD[64] = '{
        8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0,   // a = 0.0
        8'd0, 8'd1, 8'd2, 8'd3, 8'd4, 8'd6, 8'd8, 8'd12,   // a = 0.5
        8'd0, 8'd2, 8'd4, 8'd6, 8'd8, 8'd12, 8'd16, 8'd24,   // a = 1.0
        8'd0, 8'd3, 8'd6, 8'd9, 8'd12, 8'd18, 8'd24, 8'd36,   // a = 1.5
        8'd0, 8'd4, 8'd8, 8'd12, 8'd16, 8'd24, 8'd32, 8'd48,   // a = 2.0
        8'd0, 8'd6, 8'd12, 8'd18, 8'd24, 8'd36, 8'd48, 8'd72,   // a = 3.0
        8'd0, 8'd8, 8'd16, 8'd24, 8'd32, 8'd48, 8'd64, 8'd96,   // a = 4.0
        8'd0, 8'd12, 8'd24, 8'd36, 8'd48, 8'd72, 8'd96, 8'd144    // a = 6.0
    };

    always_comb begin : multiplication
        p = PROD[{a, b}];
    end


endmodule
