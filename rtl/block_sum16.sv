// block_sum16.sv
//
// One building block: it adds the sixteen payload products of one block. It has NO clock, NO multiplier and
// NO DSP slice. It is fifteen adders, written as FIVE statements of FOUR addends each.
//
// SO WHY FOUR ADDENDS PER STATEMENT, AND NOT TWO?
//   A sum bit of four addends plus a carry in is a function of FIVE inputs. A 6-input LUT holds ANY function
//   of five inputs. So Vivado computes that bit in ONE LUT6, and it computes the carry into the CARRY4 chain
//   in a second LUT6. The cost is 2 LUT6 per bit at ONE width.
//   A tree of two-addend statements reaches the same sum, but it pays FOUR carry chains in series instead of
//   two. It is no smaller and it is slower.
//   MEASURED on xc7z020clg400-1, out of context, strictly combinatorial, all four shapes through the same
//   305-check testbench, 2026-11-28:
//     two addends per statement     131 LUT6, 7.664 ns, 10 logic levels
//     FOUR addends per statement    126 LUT6, 7.223 ns,  9 logic levels   <-- this file
//     eight addends per statement   129 LUT6, 7.995 ns, 11 logic levels
//     sixteen addends per statement 132 LUT6, 8.444 ns, 11 logic levels
//
// WHY THE WIDTHS GROW AND WHY THE PADDING IS TWO BITS
//   Four addends need two extra bits, because four numbers at most quadruple the largest one.
//     level 1, four products at most 4 times 144 = 576, which fits in 10 bits, so the padding is 2'b00
//     level 2, four of those at most 2304, which fits in 12 bits, so the padding is 2'b00 again
//   The last number, 16 times 144 = 2304, is the same bound that S_W carries in the datapath.
`timescale 1ns/1ps

module block_sum16
  import fpg4_pkg::*;
(
    input  prod_t p[BLOCK],   // sixteen products, each 0 to 144
    output sum_t  sum         // their sum, 0 to 2304, which is 12 bits
);

    logic [9:0] s1[4];        // four products each, at most 576, which is 10 bits

    // LEVEL 1: sixteen products in, four intermediate sums out. Each statement adds four of them at once.
    for (genvar i = 0; i < 4; i++) begin : g_level1
        assign s1[i] = {2'b00, p[4*i]}   + {2'b00, p[4*i+1]} +
                       {2'b00, p[4*i+2]} + {2'b00, p[4*i+3]};
    end

    // LEVEL 2: four intermediate sums in, the block sum out. The 2'b00 extension makes the addends 12 bits,
    // so nothing is truncated. The widest case, all sixteen products at 144, gives exactly 2304.
    assign sum = {2'b00, s1[0]} + {2'b00, s1[1]} + {2'b00, s1[2]} + {2'b00, s1[3]};

endmodule
