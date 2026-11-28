// term_mul.sv
//
// One building block: it turns ONE block sum S into ONE term T. It has no clock, no divider and no product
// table. It is two chained constant-style multiplies, exactly as spec section 5.4 states.
//
// WHY TWO STAGES AND NOT ONE MULTIPLY BY P
//   The exact quantity is term = S * n_w * n_x, where n_w and n_x are the significands of the two block
//   scales. Their product is P = n_w * n_x, which reaches 225 for UE5M3. Multiplying by P in one stage
//   would need a table of 225 entries to turn P into shifted copies of S. Multiplying by n_w and then by
//   n_x needs a table of 16 entries, because each n is at most 15. The spec section 5.4 chose the two
//   stages for that reason: 16-entry table twice instead of a 225-entry table once.
//
// THE BOUNDS, WHICH DECIDE THE WIDTHS
//   stage 1: |S * n_w| is at most 2304 * 15 = 34,560, which needs 17 bits signed
//   stage 2: |T| is at most 34,560 * 15 = 518,400. A signed 20-bit number holds up to 524,287, so 20 bits
//            hold the bound. The settled term word is 21 significand bits and 7 exponent bits, 28 in total,
//            and that width is not changed here. Both formats are exact in it: UE5M3 needs 20 and UE6M2
//            needs 18, because its n is at most 7 and 2304 * 49 = 112,896.
//
// NOTHING HERE ROUNDS. Both stages are integer products of exact integers, so a bit can only be lost at
// the alignment shift, which is the next block.
`timescale 1ns/1ps

module term_mul
  import fpg4_pkg::*;
(
    input  logic signed [S_W-1:0]  s,    // the block sum, 13 bits, |s| <= 2304
    input  logic        [3:0]      n_w,  // the significand of the weight block scale, 1 to 15
    input  logic        [3:0]      n_x,  // the significand of the other block scale, 1 to 15
    output logic signed [U_W-1:0]  u,    // stage 1, s * n_w, 17 bits, exposed so a test can check it
    output logic signed [TERM_W-1:0] t   // stage 2, the term, 21 bits
);

    // STAGE 1. Four conditional adds of shifted copies of S, in ONE statement. This is spec section 5.4:
    // "built from conditional adds of shifted copies of S_b, and not from a multiplier resource".
    // WHY ONE STATEMENT. Measured on block_sum16, 2026-11-28: four addends in one statement cost 2 LUT6 per
    // bit and ONE carry chain, while a tree of two-addend statements pays a carry chain per level. The same
    // applies here, so the four copies go into one expression.
    // WHY THE WIDTH IS 17. |S| is at most 2304, so the largest shifted copy is 2304 * 8 = 18,432, and the
    // sum of all four is at most 34,560. That needs 16 bits plus a sign, so 17 bits holds every copy and
    // the sum with no truncation.
    logic signed [U_W-1:0] sx;

    assign sx = s;                                     // a signed widening, so the sign is copied

    assign u = (n_w[0] ?  sx         : 17'sd0)
             + (n_w[1] ? (sx <<< 1)  : 17'sd0)
             + (n_w[2] ? (sx <<< 2)  : 17'sd0)
             + (n_w[3] ? (sx <<< 3)  : 17'sd0);

    // STAGE 2. The same network. The largest term is 34,560 * 15 = 518,400, so 20 signed bits hold it and
    // the settled term word carries 21.
    logic signed [TERM_W-1:0] tx;

    assign tx = u;                                     // a signed widening into 21 bits

    assign t = (n_x[0] ?  tx         : 21'sd0)
             + (n_x[1] ? (tx <<< 1)  : 21'sd0)
             + (n_x[2] ? (tx <<< 2)  : 21'sd0)
             + (n_x[3] ? (tx <<< 3)  : 21'sd0);

endmodule
