// sum_path_c.sv   EXPERIMENT ONLY. The carry trick pair, wrapped the same way as sum_path_a.
module sum_path_c
  import fpg4_pkg::*;
(
    input  payload_t a[BLOCK],
    input  payload_t b[BLOCK],
    output s_t       sum
);
    logic [S_W-1:0]    q[BLOCK];
    logic [4:0]        negcnt;
    payload_mul16_sm u_mul (.a(a), .b(b), .q(q), .negcnt(negcnt));
    block_sum16_c    u_sum (.q(q), .negcnt(negcnt), .sum(sum));
endmodule
