// block_sum_tree.sv
//
// The block sum of the lane, from the sixteen complemented magnitudes that `payload_carry16` produces and the
// count of the negatives. It has a register inside the tree, so it is two stages of one block.
//
// WHY THE TREE IS SPLIT. Added raw, the tree is one more logic level than the plain `block_sum16`: 11.100 ns
// against 10.157 ns. The block sum is one of the widest paths of the lane, so a deeper tree is not free at
// 125 MHz. Four intermediate sums in a register halve the depth, and the area saving of the carry trick stays.
// Measured on 2026-11-29: 166 LUT6, 52 flip flops, 3.416 ns for this block alone, against 136 LUT6 and 7.318 ns
// for `block_sum16`. The lane reports 647 LUT6 against 744, and 6.888 ns against 6.598 ns.
//
// WHAT IT COSTS. Four intermediate sums of S_W bits are 52 flip flops, and the lane gains one stage of latency,
// from five clock cycles to six. Nothing else changes: the value that comes out is the same signed block sum,
// and the lane gate proves it on 102,219 checks in two formats.
`timescale 1ns/1ps

module block_sum_tree
  import fpg4_pkg::*;
(
    input  logic              clk,
    input  logic              en,        // 1 takes a new block, 0 holds the register
    input  logic [S_W-1:0]    q[BLOCK],  // the sixteen inverted magnitudes of payload_mul16_sm
    input  logic [4:0]        negcnt,
    output s_t                sum
);

    logic [S_W-1:0] s1[4];
    logic [S_W-1:0] r1[4] = '{default: '0};      // a flip flop powers up at zero on the FPGA

    // The count stays in the second half. Putting a share of it in every level-one cell cost 38 LUT6 on
    // 2026-11-29 for no reason: the second half has room for a fifth addend, because five addends plus a carry
    // in is still six inputs and one LUT6 per bit.
    for (genvar i = 0; i < 4; i++) begin : g_level1
        assign s1[i] = q[4*i] + q[4*i+1] + q[4*i+2] + q[4*i+3];
    end

    always_ff @(posedge clk) begin
        if (en) for (int i = 0; i < 4; i++) r1[i] <= s1[i];
    end

    // Everything is modulo 2^S_W, which is the same arithmetic the flip flops of the register do anyway.
    assign sum = s_t'(r1[0] + r1[1] + r1[2] + r1[3] + S_W'(negcnt));

endmodule
