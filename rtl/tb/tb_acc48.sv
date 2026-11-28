// tb/tb_acc48.sv
//
// The gate for the 48-bit accumulator, and it drives the saturating variant through the same vectors.
// THE REFERENCE IS 64 BITS. Every expected value is computed in a longint, so the test cannot inherit the
// 48-bit wrap it is checking.
`timescale 1ns/1ps

module tb_acc48;
  import fpg4_pkg::*;

  logic                    clk = 0;
  logic                    rst, clr, en;
  logic signed [ACC_W-1:0] a, acc;
  logic                    ovf;

`ifdef USE_SAT
  acc48_sat dut (.clk(clk), .rst(rst), .clr(clr), .en(en), .a(a), .acc(acc), .ovf(ovf));
`else
  acc48     dut (.clk(clk), .rst(rst), .clr(clr), .en(en), .a(a), .acc(acc), .ovf(ovf));
`endif

  int checks = 0;
  int fails  = 0;
  longint model;

  always #5 clk = ~clk;                       // 100 MHz, so the test does not depend on the target period

  // 48-bit two's complement wrap of a 64-bit value.
  function automatic longint wrap48(input longint v);
    longint m;
    m = v & 64'sh0000FFFFFFFFFFFF;
    if (m >= 64'sh0000800000000000) m = m - 64'sh0001000000000000;
    return m;
  endfunction

  task automatic chk(input string what);
    checks++;
    if (longint'(acc) !== model) begin
      fails++;
      if (fails < 8) $display("FAIL %s: got %0d want %0d", what, longint'(acc), model);
    end
  endtask

  task automatic step(input longint term, input string what);
    longint sum64;
    a  = ACC_W'(term);
    en = 1;                                   // my first version of this task never raised en, so the register
                                              // never loaded and every check read a zero
    #1;
    sum64 = model + longint'(a);
`ifdef USE_SAT
    // The rail in the direction of the sign, exactly as the block does it.
    if (sum64 > 64'sh7FFFFFFFFFFF)      sum64 = 64'sh7FFFFFFFFFFF;
    else if (sum64 < -64'sh800000000000) sum64 = -64'sh800000000000;
`else
    sum64 = wrap48(sum64);
`endif
    @(negedge clk);                           // the posedge in between is the one that loaded the register
    en = 0;
    model = sum64;
    chk(what);
  endtask

  initial begin
    $display("");
    $display("=== acc48: directed extremes, then 20,000 random adds in four ranges ===");

    rst = 1; clr = 0; en = 0; a = '0;
    @(negedge clk); @(negedge clk);
    rst = 0;
    model = 0;
    chk("reset");

    // THE ENABLE. With en low the register must not move, whatever the term is.
    a = ACC_W'(12345); en = 0; #1;
    @(negedge clk);
    checks++;
    if (longint'(acc) !== 0) begin
      fails++;
      $display("FAIL en low: the register moved to %0d", longint'(acc));
    end

    // Zero, one, minus one.
    step(0, "add zero");
    step(1, "add one");
    step(-1, "add minus one");

    // The rails, reached from zero and then crossed.
    clr = 1; @(negedge clk); clr = 0; model = 0; #1;
    step(64'sh7FFFFFFFFFFF, "first rail");
    step(1, "cross the positive rail");
    clr = 1; @(negedge clk); clr = 0; model = 0; #1;
    step(-64'sh800000000000, "second rail");
    step(-1, "cross the negative rail");

    // A whole accumulate of 49 terms, the real length of layer 1, with the register running.
    clr = 1; @(negedge clk); clr = 0; model = 0; #1;
    for (int i = 0; i < 49; i++) step(longint'(i) * 1234567, $sformatf("49-term accumulate %0d", i));

    // 20,000 random adds, in four magnitude ranges so both small and huge terms are covered.
    for (int range = 0; range < 4; range++) begin
      clr = 1; @(negedge clk); clr = 0; model = 0; #1;
      for (int n = 0; n < 5000; n++) begin
        longint term;
        case (range)
          0: term = $urandom_range(10, 0) - 5;                         // tiny
          1: term = $urandom_range(1000000, 0) - 500000;                 // small
          2: term = (longint'($urandom()) << 20) | longint'($urandom()); // large
          default: term = $urandom_range(2147483647, 0) - 1073741824;    // 32-bit spans
        endcase
        step(term, $sformatf("random range %0d n %0d", range, n));
      end
      $display(" range %0d done, %0d checks, %0d failures", range, checks, fails);
    end

    $display("");
    if (fails == 0) $display("ACC48 PASS: %0d checks, 0 failures", checks);
    else            $display("ACC48 FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "acc48 gate failed");
    $finish;
  end

endmodule
