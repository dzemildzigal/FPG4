// tb/tb_block_sum16.sv
//
// The gate for block_sum16. Four directed cases that name the bounds, then three hundred random blocks
// compared against a plain integer sum written here. A failure is $fatal, so the exit code carries the answer.
`timescale 1ns/1ps

module tb_block_sum16;
  import fpg4_pkg::*;

  prod_t p[BLOCK];
  s_t    sum;

  int checks = 0;
  int fails  = 0;

  block_sum16 dut (.p(p), .sum(sum));

  task automatic chk(input int got, input int want, input string what);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL %s: got %0d want %0d", what, got, want);
    end
  endtask

  task automatic fill(input int v);
    for (int i = 0; i < BLOCK; i++) p[i] = prod_t'(v);
    #1;
  endtask

  initial begin
    $display("");
    $display("=== block_sum16: four bounds then 300 random blocks ===");

    fill(0);
    chk(int'(sum), 0, "all products zero");
    $display(" all zero                         sum %0d", sum);

    fill(144);
    chk(int'(sum), 2304, "all products at the maximum");
    $display(" all at 144, the widest case      sum %0d", sum);

    fill(1);
    chk(int'(sum), 16, "all products one");
    $display(" all at 1                         sum %0d", sum);

    // One lane only. This is the case that catches a wrong index in a generate loop.
    fill(0);
    p[15] = 9'sd144; #1;
    chk(int'(sum), 144, "only lane 15 at the maximum");
    $display(" only lane 15 at 144              sum %0d", sum);
    p[0] = 9'sd144; p[15] = 9'sd0; #1;
    chk(int'(sum), 144, "only lane 0 at the maximum");
    $display(" only lane 0 at 144               sum %0d", sum);

    // Three hundred random blocks against a plain integer sum.
    for (int n = 0; n < 300; n++) begin
      int want = 0;
      for (int i = 0; i < BLOCK; i++) begin
        p[i] = prod_t'($urandom_range(2 * 144, 0) - 144);   // SIGNED, so negatives are covered
        want += int'(p[i]);
      end
      #1;
      chk(int'(sum), want, $sformatf("random block %0d", n));
    end
    $display(" 300 random blocks                 all matched");

    $display("");
    if (fails == 0) $display("BLOCK_SUM16 PASS: %0d checks, 0 failures", checks);
    else            $display("BLOCK_SUM16 FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "block_sum16 gate failed");
    $finish;
  end

endmodule
