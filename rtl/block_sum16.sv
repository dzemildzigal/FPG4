// block_sum16.sv
//
// One building block: it adds the sixteen payload products of one block. It has NO clock, NO multiplier and
// NO DSP slice. It is fifteen adders, arranged as a balanced tree of four levels.
//
// WHY A TREE AND NOT A CHAIN
//   A chain of fifteen adders puts fifteen carry delays end to end, which is about fifteen times one adder.
//   A tree puts five: four levels of adders plus the final one. Same number of adders, one third of the
//   delay. The area is the same, so the tree is free.
//
// WHY THE WIDTHS GROW
//   Each level is wider than the one below, because the sum grows. The bound is exact and it is cheap:
//     level 1, 8 adders, 2 products each, at most 288, so 9 bits
//     level 2, 4 adders, 4 products each, at most 576, so 10 bits
//     level 3, 2 adders, 8 products each, at most 1152, so 11 bits
//     level 4, 1 adder, 16 products, at most 2304, so 12 bits
//   The last number, 16 times 144 = 2304, is the same bound that S_W carries in the datapath. It is not a
//   coincidence: a block sum of payload products is the largest that term can ever be.
`timescale 1ns/1ps

module block_sum16
  import fpg4_pkg::*;
(
  input  prod_t p[BLOCK],   // sixteen products, each 0 to 144
  output sum_t  sum         // their sum, 0 to 2304, which is 12 bits
);

  logic [8:0]  s1[8];       // 2 products,  at most 288
  logic [9:0]  s2[4];       // 4 products,  at most 576
  logic [10:0] s3[2];       // 8 products,  at most 1152

  for (genvar i = 0; i < 8; i++) begin : g_level1
    assign s1[i] = {1'b0, p[2*i]} + {1'b0, p[2*i+1]};
  end

  for (genvar i = 0; i < 4; i++) begin : g_level2
    assign s2[i] = {1'b0, s1[2*i]} + {1'b0, s1[2*i+1]};
  end

  for (genvar i = 0; i < 2; i++) begin : g_level3
    assign s3[i] = {1'b0, s2[2*i]} + {1'b0, s2[2*i+1]};
  end

  assign sum = {1'b0, s3[0]} + {1'b0, s3[1]};

endmodule
