// term_mul.sv
//
// One building block: it turns ONE block sum S into ONE term T. It has no clock, no divider and no product
// table. It is two chained constant-style multiplies, exactly as spec section 5.4 states.
//
//     term = S * n_w * n_x
//
// THE TWO STAGES STAY, AND THE ADDER COUNT CHANGES. Spec section 5.4 gives the number of adders a stage needs,
// and the number depends only on which values the significand can take:
//
//     | Format | N field values | adders for S * N, one stage | stages | adders in the unit |
//     | UE6M2  | 4 to 7         | 0 or 1                      | 2      | 2 at most          |
//     | UE5M3  | 8 to 15        | 0, 1, or 2                  | 2      | 4 at most          |
//
// The form built before 2026-12-06 used four conditional addends per stage, which is three adders per stage and
// six in the unit, against the spec's two. Build 71 measured the cost: the lane's path from `r2_s` to `r3_t`
// was the worst in the whole design at 9.066 ns over eleven levels with five CARRY4 cells, and that path is
// exactly this block, both stages in series.
//
// WHY THE COUNT DROPS. A number of four bits can always be written as up to four shifted copies of one, which
// is the binary form and needs three adders. But a significand cannot take all sixteen values. UE6M2 takes four
// to seven, and UE5M3 takes eight to fifteen. Over those ranges every value is a sum or a DIFFERENCE of TWO
// shifted copies, which is what the canonical signed digit form gives:
//
//     4 = 4          5 = 4 + 1       6 = 8 - 2       7 = 8 - 1
//     8 = 8          9 = 8 + 1      10 = 8 + 2      11 = 8 + 2 + 1
//    12 = 8 + 4     13 = 16 - 2 - 1 14 = 16 - 2     15 = 16 - 1
//
// Every UE6M2 value needs one shifted copy plus at most one more, so one adder. UE5M3 needs a third copy for
// eleven and thirteen only, so two adders at most. That is the spec's table, reproduced by construction.
//
// A SUBTRACTION COSTS NO EXTRA ADDER. The term that must be subtracted enters the sum inverted, and the one that
// a two's complement negation needs rides in as a carry. So `a + (~b) + 1` is one carry chain, not a negate
// followed by an add.
//
// THE WIDTHS, WHICH DECIDE THE SHIFT ROOM
//   stage 1: |S| is at most 2304, and the largest copy is S * 16 = 36,864, which 17 signed bits hold
//   stage 2: |u| is at most 2304 * 15 = 34,560, and the largest copy is that times 16 = 552,960, which 21
//            signed bits hold. The settled term word is 21 significand bits, and this change does not touch it
//
// NOTHING HERE ROUNDS. Both stages are integer products of exact integers, so a bit can only be lost at the
// alignment shift, which is the next block.
`timescale 1ns/1ps

// ============================================================================ one stage: y = x * n
//
// `csd_mul` is ONE multiply by ONE significand. It is a separate module because the term unit is two of them in
// series, and the same network written twice is two places for a typo to live.
//
// `p1` is the first shifted copy and always present. `b` and `c` are the extra copies, each able to subtract. The
// three are added in one expression so that the two inverted copies and their two carries fold into a single
// carry chain per extra copy.
module csd_mul
  import fpg4_pkg::*;
#(
    parameter int unsigned W   = 17,               // the signed width of x and y
    parameter scale_fmt_e  FMT = SCALE_UE6M2       // which values of n are reachable
)(
    input  logic signed [W-1:0] x,                 // the value to multiply
    input  logic        [3:0]   n,                 // the significand, 4 to 7 or 8 to 15
    output logic signed [W-1:0] y                  // x * n, exact
);

    logic signed [W-1:0] p1;      // the first shifted copy, added
    logic signed [W-1:0] b, c;    // the extra copies
    logic                sb, sc;  // high when that copy is SUBTRACTED

    always_comb begin
        // THE DEFAULTS ARE THE FOUR CASE. Every branch below overwrites what it needs, so no branch can leave a
        // copy switched on from the branch before it.
        p1 = '0;
        b  = '0;
        c  = '0;
        sb = 1'b0;
        sc = 1'b0;

        if (FMT == SCALE_UE6M2) begin
            // N = 4 + m with m in 0 to 3. Four is the low bit of the significand's value, so the two low bits of
            // `n` are m and the top two bits carry nothing.
            //
            //   m = 0  ->  4         p1 = 4x                                  one copy
            //   m = 1  ->  5         p1 = 4x  + x                             one copy, one adder
            //   m = 2  ->  6         p1 = 8x  - 2x                            one copy, one adder
            //   m = 3  ->  7         p1 = 8x  - x                             one copy, one adder
            p1 = n[1] ? (x <<< 3) : (x <<< 2);
            sb = n[1];
            if (n[1]) b = n[0] ? x : (x <<< 1);        // 8x - x, or 8x - 2x
            else      b = x;                            // 4x + x, and the m = 0 case is cleared below
            if (n[1:0] == 2'd0) b = '0;                 // N = 4 is one copy, no adder at all
        end else begin
            // N = 8 + m with m in 0 to 7. Sixteen is the next power of two above eight, so m of 5, 6 and 7 are
            // cheaper as differences from sixteen than as sums from eight.
            p1 = (n[2:0] >= 3'd5) ? (x <<< 4) : (x <<< 3);
            case (n[2:0])
                3'd0: begin b = '0;        sb = 1'b0; c = '0;  sc = 1'b0; end   //  8, no adder
                3'd1: begin b = x;         sb = 1'b0; c = '0;  sc = 1'b0; end   //  9 = 8 + 1
                3'd2: begin b = x <<< 1;   sb = 1'b0; c = '0;  sc = 1'b0; end   // 10 = 8 + 2
                3'd3: begin b = x <<< 1;   sb = 1'b0; c = x;   sc = 1'b0; end   // 11 = 8 + 2 + 1
                3'd4: begin b = x <<< 2;   sb = 1'b0; c = '0;  sc = 1'b0; end   // 12 = 8 + 4
                3'd5: begin b = x <<< 1;   sb = 1'b1; c = x;   sc = 1'b1; end   // 13 = 16 - 2 - 1
                3'd6: begin b = x <<< 1;   sb = 1'b1; c = '0;  sc = 1'b0; end   // 14 = 16 - 2
                3'd7: begin b = x;         sb = 1'b1; c = '0;  sc = 1'b0; end   // 15 = 16 - 1
            endcase
        end
    end

    // THE INVERSION AND THE CARRY. A copy that is subtracted goes in inverted, and the +1 that a two's
    // complement negation needs rides in as a carry into the same chain. `cy` is at most two, so it is widened to
    // the full width and held as a SIGNED value of that width.
    //
    // IT WAS TWO BITS WIDE AND THAT WAS WRONG. A two bit signed vector holds plus one and minus one but not plus
    // two, and two is exactly the value for the one case that subtracts twice: UE5M3 with a significand of
    // thirteen, which is sixteen minus two minus one. Plus two read as minus two and the term was four too small.
    // The bench named the fault in one line: 106,007 failures, which is exactly every check whose significand is
    // thirteen, fifteen pairs of the sixty four times 4,609 values, once for stage one and once again for stage two.
    logic signed [W-1:0] bx, cx;
    logic signed [W-1:0] cy;

    assign bx = b ^ {W{sb}};
    assign cx = c ^ {W{sc}};
    assign cy = {{(W-2){1'b0}}, sb} + {{(W-2){1'b0}}, sc};

    assign y  = p1 + bx + cx + cy;

endmodule

// ============================================================================ the term unit: two stages
module term_mul
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT = SCALE_UE6M2,   // UE6M2 by default, UE5M3 also built
    parameter int unsigned XW = U_W,           // stage 1 width
    parameter int unsigned YW = TERM_W         // stage 2 width
)(
    input  logic signed [S_W-1:0]    s,    // the block sum, 13 bits, |s| <= 2304
    input  logic        [3:0]        n_w,  // the significand of the weight block scale
    input  logic        [3:0]        n_x,  // the significand of the other block scale
    output logic signed [XW-1:0]     u,    // stage 1, s * n_w, exposed so a test can check it
    output logic signed [YW-1:0]     t     // stage 2, the term
);

    // A WIDENING BY ASSIGNMENT, so the sign is copied. A size cast of a signed value is a trap and this is not
    // one: the left hand side is signed, so the right hand side sign extends.
    logic signed [XW-1:0] sx;
    logic signed [YW-1:0] tx;

    assign sx = s;
    assign tx = u;

    csd_mul #(.W(XW), .FMT(FMT)) u_s1 (.x(sx), .n(n_w), .y(u));
    csd_mul #(.W(YW), .FMT(FMT)) u_s2 (.x(tx), .n(n_x), .y(t));

endmodule
