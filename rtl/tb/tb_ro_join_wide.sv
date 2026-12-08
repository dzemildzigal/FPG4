// tb/tb_ro_join_wide.sv
//
// THE WIDE CASE OF THE JOIN BENCH: three layers, sixteen then sixty four then sixteen.
//
// WHY IT EXISTS. `tb_ro_join` proves the join with a layer that has sixteen outputs, which is four groups and ONE encoder
// block. The model on silicon has a layer with sixty four outputs: sixteen groups, FOUR blocks. Build 91 made the read out
// walk faster and lost half of those four blocks on silicon, and every bench in this directory passed, because no bench
// ever asked the collector for more than one block. This is that bench.
//
// THE MIDDLE LAYER IS THE ENCODED ONE, because the last layer of a model never is: nothing reads its answers. Sixty four
// outputs is the smallest width that asks for four blocks, and the third layer reads all four, so a block that lands empty
// or at the wrong address changes the logits instead of passing unseen.
//
// THE CASE FILE COMES FROM `python/model3_wide.py` AND NOWHERE ELSE.
`timescale 1ns/1ps

module tb_ro_join_wide;
  tb_ro_join #(
    .VEC("tb/vec_wide.txt"),
    .STO("tb/vec_wide_store.txt"),
    .NAME("RO_JOIN_WIDE"),
    .NLAY(3)
  ) u_tb ();
endmodule
