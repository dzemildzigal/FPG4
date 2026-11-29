// sum_path_cr.sv   EXPERIMENT ONLY. The carry trick pair with a register inside the tree: one clock of latency.
module sum_path_cr
  import fpg4_pkg::*;
(
    input  logic     clk,
    input  logic     en,
    input  payload_t a[BLOCK],
    input  payload_t b[BLOCK],
    output s_t       sum
);
    logic [S_W-1:0] q[BLOCK];
    logic [4:0]     negcnt;
    payload_mul16_sm u_mul (.a(a), .b(b), .q(q), .negcnt(negcnt));
    block_sum16_cr   u_sum (.clk(clk), .en(en), .q(q), .negcnt(negcnt), .sum(sum));
endmodule
