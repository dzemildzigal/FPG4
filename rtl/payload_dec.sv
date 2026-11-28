// payload_dec.sv
//
// One building block: the payload decoder. It turns a 4-bit payload code into a sign, a zero flag and a
// magnitude in halves. It has NO arithmetic, NO clock and NO state. It is a table, written as a case.
//
// Why the magnitude is in halves: the payload grid is {0, 0.5, 1, 1.5, 2, 3, 4, 6} of the block scale, so
// the smallest step is 0.5. Multiplying the grid by two makes every value an integer from 0 to 12, which
// fits in 4 bits and needs no fractional logic.
//
//
// SO WHY DO WE DO THIS?
// Because if we do it this way, we turn all float MAC's in our datapath into
// INTEGER MAC's INSTEAD!!! No DSP slices, only MUX's.
//
//
// Worked example, code 5 = 4'b0101:
//     bit 3 is 0, so the sign is positive
//     bits 2:0 are 101, so the magnitude is 6 halves, which is 3.0 of the block scale
// Worked example, code 13 = 4'b1101:
//     bit 3 is 1, so the value is negative
//     bits 2:0 are 101, so the magnitude is 6 halves
//     the value is -3.0 of the block scale
`timescale 1ns/1ps

module payload_dec
  import fpg4_pkg::*;
(
  input  payload_t     code,        // the 4-bit payload code as it sits in memory
  output payload_dec_t dec          // sign, zero flag and magnitude, all three at once
);
// The magnitude table. The index is the three magnitude bits, the value of it
// is magnitude/2.
localparam logic [3:0] MAG_HALF[8] = '{
//int_val // E2M1-> float value
    4'd0, // 000 -> 0.0
    4'd1, // 001 -> 0.5
    4'd2, // 010 -> 1.0
    4'd3, // 011 -> 1.5
    4'd4, // 100 -> 2.0
    4'd6, // 101 -> 3.0
    4'd8, // 110 -> 4.0
    4'd12 // 111 -> 6.0
};

  always_comb begin : decode
    logic [3:0] mag;                // the magnitude in halves, before it goes into the struct

    mag = MAG_HALF[code[PAYLOAD_MAG_W-1:0]];

    // An assignment pattern builds the whole struct in one statement, so no member is left unassigned.
    // `is_zero` is true for both encodings of zero, +0 and -0, because the payload has no signed zero.
    dec = '{
      sign:     code[PAYLOAD_W-1],
      is_zero:  (mag == 4'd0),
      mag_half: mag
    };
  end

endmodule
