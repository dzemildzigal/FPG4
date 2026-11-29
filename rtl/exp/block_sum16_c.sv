// block_sum16_c.sv   EXPERIMENT ONLY, 2026-11-29. Not a shipping block.
//
// It adds the sixteen inverted magnitudes of payload_mul16_sm and then adds the count of the negatives. The
// result is the signed block sum, identical to block_sum16 by the identity in the header of that experiment.
//
// WIDTH. Every intermediate is S_W bits and the adders work modulo 2^S_W, which is what a two's complement
// adder does anyway. The true sum lies between -2304 and +2304, so 13 bits hold it. An intermediate may pass
// 4096 and read as a negative number, and that is harmless: the answer is the same mod 8192, and the answer
// itself never leaves the signed range.
`timescale 1ns/1ps

module block_sum16_c
  import fpg4_pkg::*;
(
    input  logic [S_W-1:0]    q[BLOCK],
    input  logic [4:0]        negcnt,
    output s_t                sum
);

    logic [S_W-1:0] s1[4];

    for (genvar i = 0; i < 4; i++) begin : g_level1
        assign s1[i] = q[4*i] + q[4*i+1] + q[4*i+2] + q[4*i+3];
    end

    assign sum = s_t'(s1[0] + s1[1] + s1[2] + s1[3] + {8'd0, negcnt});

endmodule
