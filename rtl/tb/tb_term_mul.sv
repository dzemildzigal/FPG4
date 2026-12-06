// tb/tb_term_mul.sv
//
// The gate for term_mul. It is EXHAUSTIVE on both axes that matter: every legal block sum from minus 2304 to
// plus 2304, against every reachable pair of scale significands. For UE6M2 a significand is 4 to 7, so 16
// pairs. For UE5M3 it is 8 to 15, so 64 pairs. That is 4,609 times 80 = 368,720 checks.
//
// Both stages are checked separately, because a chain that is right at the end can still be wrong in the
// middle and only look right at the extremes.
// BOTH FORMATS ARE INSTANTIATED, because the network inside is different for each one. UE6M2 needs one adder per
// stage and UE5M3 needs two, and each instance is only checked over the significand values its own format can
// reach. The other instance is driven with the same stimulus and its answer is ignored, which is what makes it
// safe to drive both from one set of signals.
`timescale 1ns/1ps

module tb_term_mul;
  import fpg4_pkg::*;

  logic signed [S_W-1:0] s;
  logic        [3:0]     n_w, n_x;
  u_t                    u6, u5;
  term_t                 us6, us5;
  term_t                 us;      // u widened to the term width, signed, so the check reads it right
  term_t                 t6, t5, t;

  int checks = 0;
  int fails  = 0;

  term_mul #(.FMT(SCALE_UE6M2)) dut6 (.s(s), .n_w(n_w), .n_x(n_x), .u(u6), .t(t6));
  term_mul #(.FMT(SCALE_UE5M3)) dut5 (.s(s), .n_w(n_w), .n_x(n_x), .u(u5), .t(t5));

  // A signed widening by assignment. A cast would keep the source width and a concatenation would be unsigned.
  assign us6 = u6;
  assign us5 = u5;

  task automatic chk(input logic signed [TERM_W-1:0] got, input int want, input string what);
    checks++;
    if (int'(got) !== want) begin
      fails++;
      if (fails < 8) $display("FAIL %s: got %0d want %0d", what, int'(got), want);
    end
  endtask

  initial begin
    $display("");
    $display("=== term_mul: every S, every reachable significand pair ===");

    for (int f = 0; f < 2; f++) begin
      int lo = (f == 0) ? 4 : 8;      // the smallest significand of the format
      int hi = (f == 0) ? 7 : 15;     // the largest
      for (int a = lo; a <= hi; a++) begin
        for (int b = lo; b <= hi; b++) begin
          for (int v = -2304; v <= 2304; v++) begin
            s   = S_W'(v);
            n_w = 4'(a);
            n_x = 4'(b);
            #1;
            us = (f == 0) ? us6 : us5;
            t  = (f == 0) ? t6  : t5;                       // a signed widening. A concatenation would be unsigned and would read every negative stage-1 value as a large positive one.
            chk(us, v * a, $sformatf("stage1 S %0d n %0d", v, a));
            chk(t, v * a * b, $sformatf("stage2 S %0d n_w %0d n_x %0d", v, a, b));
          end
        end
        $display(" format %s n_w %0d done, %0d checks, %0d failures",
                 (f == 0) ? "UE6M2" : "UE5M3", a, checks, fails);
      end
    end

    // THE FOUR EXTREMES, WRITTEN OUT AND CHECKED. A display that is not a comparison cannot fail, so these are
    // comparisons now: the widest positive term and the widest negative one of each format, and zero.
    s = 13'sd2304; n_w = 4'd7; n_x = 4'd7; #1;
    $display(" UE6M2 widest term   %0d, want 112896", int'(t6));
    chk(t6, 112896, "UE6M2 widest");
    chk(us6, 16128,  "UE6M2 widest stage 1");
    s = 13'sd2304; n_w = 4'd15; n_x = 4'd15; #1;
    $display(" UE5M3 widest term   %0d, want 518400", int'(t5));
    chk(t5, 518400, "UE5M3 widest");
    chk(us5, 34560,  "UE5M3 widest stage 1");
    s = -13'sd2304; n_w = 4'd15; n_x = 4'd15; #1;
    $display(" UE5M3 widest negative %0d, want -518400", int'(t5));
    chk(t5, -518400, "UE5M3 widest negative");
    chk(us5, -34560, "UE5M3 most negative stage 1");
    s = 13'sd0; n_w = 4'd15; n_x = 4'd15; #1;
    $display(" zero block sum      %0d, want 0", int'(t5));
    chk(t5, 0, "zero");

    $display("");
    if (fails == 0) $display("TERM_MUL PASS: %0d checks, 0 failures", checks);
    else            $display("TERM_MUL FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "term_mul gate failed");
    $finish;
  end

endmodule
