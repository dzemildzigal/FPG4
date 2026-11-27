// payload_dec.sv
//
// One building block: the payload decoder. It turns a 4-bit payload code into a sign, a zero flag and a
// magnitude in halves. It has NO arithmetic, NO clock and NO state. It is a table, written as a case.
//
// Why the magnitude is in halves: the payload grid is {0, 0.5, 1, 1.5, 2, 3, 4, 6} of the block scale, so
// the smallest step is 0.5. Multiplying the grid by two makes every value an integer from 0 to 12, which
// fits in 4 bits and needs no fractional logic.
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
  input  payload_t     code,        // the 4-bit payload as it sits in memory
  output payload_dec_t dec          // sign, zero flag and magnitude, all three at once
);

  always_comb begin : decode
    logic [3:0] mag;                // the magnitude in halves, before it goes into the struct

    // A full case over the eight magnitude codes. `unique` tells the tool that the eight cases cover
    // everything, so it may report a case that overlaps or a case that is missing. The default is
    // unreachable and it assigns x, so a stray code shows up in simulation instead of hiding.
    unique case (code[PAYLOAD_MAG_W-1:0])
      3'd0:    mag = 4'd0;          // 0.0
      3'd1:    mag = 4'd1;          // 0.5
      3'd2:    mag = 4'd2;          // 1.0
      3'd3:    mag = 4'd3;          // 1.5
      3'd4:    mag = 4'd4;          // 2.0
      3'd5:    mag = 4'd6;          // 3.0
      3'd6:    mag = 4'd8;          // 4.0
      3'd7:    mag = 4'd12;         // 6.0
      default: mag = 4'bx;
    endcase

    // An assignment pattern builds the whole struct in one statement, so no member is left unassigned.
    // `is_zero` is true for both encodings of zero, +0 and -0, because the payload has no signed zero.
    dec = '{
      sign:     code[PAYLOAD_W-1],
      is_zero:  (mag == 4'd0),
      mag_half: mag
    };
  end

endmodule
