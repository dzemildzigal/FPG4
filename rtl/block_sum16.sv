// block_sum16.sv
//
// THE LANE NO LONGER IMPORTS THIS BLOCK, as of 2026-11-29. It is the straightforward form of the same job and
// it stays as the reference that `block_sum_tree` is measured against. Its own gate still runs.
//
// One building block: it adds the sixteen SIGNED payload products of one block. No clock, no multiplier,
// no DSP slice. It is fifteen adders, written as FIVE statements of FOUR addends each.
//
// SO WHY FOUR ADDENDS PER STATEMENT, AND NOT TWO?
//   A sum bit of four addends plus a carry in is a function of FIVE inputs. A 6-input LUT holds ANY function of
//   five inputs. So Vivado computes that bit in ONE LUT6 and the carry into the CARRY4 chain in a second LUT6.
//   The cost is 2 LUT6 per bit at ONE width, and two carry chains instead of four.
//   MEASURED on xc7z020clg400-1, out of context, strictly combinatorial, both shapes through the same
//   305-check testbench, then re-measured with Vivado's own Slice LUTs counter on 2026-11-29:
//     two addends per statement     131 LUT6, 7.664 ns, 10 logic levels
//     FOUR addends per statement    121 LUT6, 7.223 ns,  9 logic levels   <-- this file
//
// WHY THE SIGN CHANGED ON 2026-11-29. The first version summed magnitudes only, which is correct only when all
// sixteen products share a sign. A payload is E2M1, so products have mixed signs and the sum must carry one.
// The widths grew by one bit and the sum is now 13 bits signed, which is the S_W bound the datapath already had.
//
// WHY THE WIDTHS GROW AND WHY THE PADDING IS TWO BITS
//   Four addends need two extra bits, because four numbers at most quadruple the largest one.
//     level 1, four products at most 4 times 144 = 576, which fits in 11 bits signed
//     level 2, four of those at most 2304, which fits in 13 bits signed
`timescale 1ns/1ps

module block_sum16
  import fpg4_pkg::*;
(
    input  prod_t p[BLOCK],   // sixteen signed products, each -144 to +144
    output s_t    sum         // their signed sum, -2304 to +2304, which is 13 bits
);

    logic signed [SUM1_W-1:0] s1[4];   // four products each, at most 576, which is 11 bits

    // LEVEL 1: sixteen products in, four intermediate sums out. Each statement adds four of them at once.
    // {{2{p[8]}} spreads the sign bit, so the addend is a full 11-bit signed value.
    for (genvar i = 0; i < 4; i++) begin : g_level1
        assign s1[i] = {{(SUM1_W-PROD_W){p[4*i][PROD_W-1]}},   p[4*i]}   +
                       {{(SUM1_W-PROD_W){p[4*i+1][PROD_W-1]}}, p[4*i+1]} +
                       {{(SUM1_W-PROD_W){p[4*i+2][PROD_W-1]}}, p[4*i+2]} +
                       {{(SUM1_W-PROD_W){p[4*i+3][PROD_W-1]}}, p[4*i+3]};
    end

    // LEVEL 2: four intermediate sums in, the block sum out. The sign extension makes the addends 13 bits, so
    // nothing is truncated. The widest case, all sixteen products at 144, gives exactly 2304.
    assign sum = {{(S_W-SUM1_W){s1[0][SUM1_W-1]}}, s1[0]} +
                 {{(S_W-SUM1_W){s1[1][SUM1_W-1]}}, s1[1]} +
                 {{(S_W-SUM1_W){s1[2][SUM1_W-1]}}, s1[2]} +
                 {{(S_W-SUM1_W){s1[3][SUM1_W-1]}}, s1[3]};

endmodule
