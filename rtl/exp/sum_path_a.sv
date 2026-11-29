// sum_path_a.sv   EXPERIMENT ONLY. The shipping pair, wrapped so that one synthesis number covers both.
module sum_path_a
  import fpg4_pkg::*;
(
    input  payload_t a[BLOCK],
    input  payload_t b[BLOCK],
    output s_t       sum
);
    prod_t p[BLOCK];
    payload_mul16 u_mul (.a(a), .b(b), .p(p));
    block_sum16   u_sum (.p(p), .sum(sum));
endmodule
