// block_sum16_cr.sv   EXPERIMENT ONLY, 2026-11-29. The carry trick with a register inside the tree.
//
// WHY. `block_sum16_c` (the carry trick) saves 70 LUT6 against the shipping pair, and it pays for that with one
// more logic level: 11.100 ns out of context against 10.157 ns. The block sum is the second widest path of the
// lane, so a deeper tree is not free at 125 MHz. This file splits the tree in two halves and registers the four
// intermediate sums. Each half is then about half the depth, so the path falls well below the period and the
// area saving stays.
//
// WHAT IT COSTS. Four intermediate sums of S_W bits are 52 flip flops, and the lane gains one stage of latency,
// from five clock cycles to six. Nothing else changes: the value that comes out is the same signed block sum.
`timescale 1ns/1ps

module block_sum16_cr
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
