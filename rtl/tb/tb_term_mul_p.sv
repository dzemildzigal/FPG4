// tb/tb_term_mul_p.sv
//
// The gate for term_mul_p. EXHAUSTIVE on both axes: every block sum from minus 2304 to plus 2304, against
// every 8-bit value of P from 0 to 255. That is 4,609 times 256 = 1,179,904 checks.
// The legal P values are fewer, 16 to 49 and 64 to 225, but the block has 8 input bits, so every one of them
// is checked. A block that is only right on the legal set is a block with a hidden assumption.
`timescale 1ns/1ps

module tb_term_mul_p;
  import fpg4_pkg::*;

  logic signed [S_W-1:0]    s;
  logic        [P_X_W-1:0]  x;
  term_t                    t;

  int checks = 0;
  int fails  = 0;

  term_mul_p dut (.s(s), .x(x), .t(t));

  initial begin
    $display("");
    $display("=== term_mul_p: every S, every 8-bit P ===");

    for (int v = -2304; v <= 2304; v++) begin
      for (int p = 0; p < 256; p++) begin
        s = S_W'(v);
        x = P_X_W'(p);
        #1;
        checks++;
        if (int'(t) !== v * p) begin
          fails++;
          if (fails < 8) $display("FAIL S %0d P %0d: got %0d want %0d", v, p, int'(t), v * p);
        end
      end
    end

    s = 13'sd2304; x = 8'd225; #1;
    $display(" UE5M3 widest term     %0d, want 518400", int'(t));
    s = -13'sd2304; x = 8'd225; #1;
    $display(" UE5M3 widest negative %0d, want -518400", int'(t));
    s = 13'sd2304; x = 8'd49; #1;
    $display(" UE6M2 widest term     %0d, want 112896", int'(t));

    $display("");
    if (fails == 0) $display("TERM_MUL_P PASS: %0d checks, 0 failures", checks);
    else            $display("TERM_MUL_P FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "term_mul_p gate failed");
    $finish;
  end

endmodule
