// tb/tb_rng.sv
//
// The gate for the random number generator. It holds no reference model: the expected sequence comes from the
// same recurrence written in Python in python/small_blocks_vectors.py, and the file also proves the sequence
// does not repeat early, because five hundred and twelve states of a maximal register are all different.
`timescale 1ns/1ps

module tb_rng
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_rng.txt", parameter string NAME = "RNG");

  logic        clk = 1'b0;
  logic        clr = 1'b1, en = 1'b0;
  logic [15:0] q;

  rng dut (.clk(clk), .clr(clr), .en(en), .q(q));

  always #5 clk = ~clk;

  int          fd, n, i, j, checks = 0, fails = 0;
  logic [15:0] seed, exp [512];

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    n = $fscanf(fd, "%h\n", seed);
    if (n != 1) $fatal(1, "%s: the vector file has no seed", NAME);
    for (i = 0; i < 512; i++) begin
      n = $fscanf(fd, "%h\n", exp[i]);
      if (n != 1) $fatal(1, "%s: the vector file is short at line %0d", NAME, i);
    end
    $fclose(fd);

    @(negedge clk);
    clr = 1'b0;
    checks++;
    if (q !== seed) begin
      fails++;
      $display("FAIL %s: after clear, q got %h want %h", NAME, q, seed);
    end
    en = 1'b1;
    for (i = 0; i < 512; i++) begin
      @(negedge clk);
      checks++;
      if (q !== exp[i]) begin
        fails++;
        if (fails <= 10) $display("FAIL %s: state %0d got %h want %h", NAME, i, q, exp[i]);
      end
    end

    // The sequence must not repeat a state within five hundred and twelve steps, or it is not maximal.
    checks++;
    for (i = 0; i < 512; i++) begin
      for (j = i + 1; j < 512; j++) begin
        if (exp[i] == exp[j]) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: state %h appears at %0d and %0d", NAME, exp[i], i, j);
        end
      end
    end

    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
