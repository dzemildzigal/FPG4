// block_sum16_quat.sv
//
// Dzemo's version, 2026-11-28. A four-input adder tree: sixteen products in, one sum out. It has NO clock,
// NO multiplier and NO DSP slice. Written here VERBATIM as he sent it, so the synthesis number belongs to
// his shape and not to mine.
//
// THE POINT OF THE SHAPE. Each expression adds FOUR numbers in one statement. A 6-input LUT can compute the
// sum bit of four addends plus a carry in, and it can compute the carry bit of four addends. So Vivado is
// free to map one statement to 2 LUT6 per bit with one carry chain per statement, instead of a chain of
// three separate 2-input adders each with its own carry chain. That is the claim this file tests.
//
// THE WIDTHS ARE HIS AND THEY ARE CORRECT:
//   level 1, four products at most 4 times 144 = 576, which fits in 10 bits
//   level 2, four of those at most 2304, which fits in 12 bits
//   the 2'b00 extension is the extra two bits that four addends need, and it is exactly right
`timescale 1ns/1ps

module block_sum16_quat
  import fpg4_pkg::*;
(
  input  prod_t p[BLOCK],
  output sum_t  sum
);

    logic [9:0] s1[4];

    for (genvar i = 0; i < 4; i++) begin : g_level1
        assign s1[i] = {2'b00, p[4*i]}   + {2'b00, p[4*i+1]} +
                       {2'b00, p[4*i+2]} + {2'b00, p[4*i+3]};
    end

    assign sum = {2'b00, s1[0]} + {2'b00, s1[1]} + {2'b00, s1[2]} + {2'b00, s1[3]};

endmodule
