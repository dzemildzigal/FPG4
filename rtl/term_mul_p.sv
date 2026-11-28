// term_mul_p.sv
//
// ONE STAGE: the two significands are multiplied first, into the 8-bit product P, and then S is multiplied
// by P in a single network. It exists to be measured against the two-stage form in term_mul.sv.
//
// WHY THE SPEC EXPECTS THIS ONE TO LOSE. Section 5.4 says: "A single-stage form with P as the constant would
// need 4 adders and 32 look-up tables for UE5M3, and 3 adders and 32 look-up tables for UE6M2, because P
// reaches 225." A multiply by a run-time 8-bit value needs eight conditional shifted copies, and every copy
// is 21 bits wide. The two-stage form pays three copies of 17 bits and three copies of 21 bits.
//
// NOTHING HERE ROUNDS. P is exact, the product is exact, and a bit can only be lost at the alignment shift.
`timescale 1ns/1ps

module term_mul_p
  import fpg4_pkg::*;
(
    input  logic signed [S_W-1:0]    s,   // the block sum, 13 bits, |s| <= 2304
    input  logic        [P_X_W-1:0]  x,   // the significand product P, 8 bits, 0 to 225
    output logic signed [TERM_W-1:0] t    // the term, 21 bits
);

    // S widened to the term width first, so every shifted copy has room. The largest term is
    // 2304 * 225 = 518,400, and 21 signed bits hold 1,048,575.
    logic signed [TERM_W-1:0] sx;

    assign sx = s;

    // ONE STATEMENT OF FOUR ADDENDS, then another, then one final add. This is the shape that measured
    // fastest in block_sum16: four addends per statement cost one carry chain instead of three.
    logic signed [TERM_W-1:0] lo, hi;

    assign lo = (x[0] ?  sx        : 21'sd0)
              + (x[1] ? (sx <<< 1) : 21'sd0)
              + (x[2] ? (sx <<< 2) : 21'sd0)
              + (x[3] ? (sx <<< 3) : 21'sd0);

    assign hi = (x[4] ? (sx <<< 4) : 21'sd0)
              + (x[5] ? (sx <<< 5) : 21'sd0)
              + (x[6] ? (sx <<< 6) : 21'sd0)
              + (x[7] ? (sx <<< 7) : 21'sd0);

    assign t  = lo + hi;

endmodule
