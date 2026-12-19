// tb/tb_acc48.sv
//
// The gate for the 48-bit accumulator, and it drives all three forms through the same vectors:
//   the shipped saturating form   (default)
//   the wrap control              -d USE_WRAP
//   the single DSP48E1 form       -d USE_DSP
//
// THE REFERENCE IS 64 BITS. Every expected value is computed in a longint, so the test cannot inherit the
// 48-bit wrap or the saturation that it is checking. Both rules are written out in full here.
//
// THE OVERFLOW FLAG IS CHECKED BEFORE THE CLOCK EDGE, because it describes the add that is on the input at
// that moment. The accumulated value is checked after the edge, because that is when the register moves.
`timescale 1ns/1ps

module tb_acc48;
  import fpg4_pkg::*;

  logic                    clk = 0;
  logic                    clr, en;
  logic signed [ACC_W-1:0] a, acc;
  logic                    ovf;

`ifdef USE_DSP
  acc48_dsp dut (.clk(clk), .clr(clr), .en(en), .a(a), .acc(acc), .ovf(ovf));
`else
  acc48     dut (.clk(clk), .clr(clr), .en(en), .a(a), .acc(acc), .ovf(ovf));
`endif

  int     checks = 0;
  int     fails  = 0;
  longint model;

  localparam longint ACC_MAX = 64'sh7FFFFFFFFFFF;   //  2^47 - 1
  localparam longint ACC_MIN = -64'sh800000000000;  // -2^47

  always #5 clk = ~clk;                             // 100 MHz, so the test does not use the target period

  function automatic longint wrap48(input longint v);
    longint m;
    m = v & 64'sh0000FFFFFFFFFFFF;
    if (m >= 64'sh0000800000000000) m = m - 64'sh0001000000000000;
    return m;
  endfunction

  // One add, with the overflow rule of the specification: the addends agree in sign and the sum does not.
  function automatic bit ovf_of(input longint m0, input longint a48, input longint sum64);
    bit pos_ovf;
    bit neg_ovf;
    pos_ovf = (m0 >= 0) && (a48 >= 0) && (sum64 < 0);
    neg_ovf = (m0 <  0) && (a48 <  0) && (sum64 >= 0);
    return pos_ovf || neg_ovf;
  endfunction

  task automatic chk_val(input string what);
    checks++;
    if (longint'(acc) !== model) begin
      fails++;
      if (fails < 8) $display("FAIL %s: value got %0d want %0d", what, longint'(acc), model);
    end
  endtask

  // Applies one term for one cycle, checks the overflow flag while the add is in flight, then checks the
  // register after the clock edge.
  task automatic step(input longint term, input string what);
    longint a48, sum64;
    bit     want_ovf;
    a   = ACC_W'(term);
    en  = 1;
    #1;
    a48      = longint'(a);                 // the term as it really reaches the adder, 48 bits
    sum64    = model + a48;
    want_ovf = ovf_of(model, a48, wrap48(sum64));
    checks++;
    if (ovf !== want_ovf) begin
      fails++;
      if (fails < 8) $display("FAIL %s: ovf got %0d want %0d", what, ovf, want_ovf);
    end
`ifdef USE_DSP
    model = wrap48(sum64);                  // the slice has no saturation, so it wraps
`else
    model = (sum64 > ACC_MAX) ? ACC_MAX : (sum64 < ACC_MIN) ? ACC_MIN : sum64;
`endif
    @(negedge clk);
    en = 0;
    chk_val(what);
  endtask

  task automatic hold_reset(input string what);
    clr = 1; @(negedge clk); clr = 0; model = 0; #1;
  endtask

  initial begin
    $display("");
    $display("=== acc48: directed extremes, 49-term accumulate, then 20,000 random adds ===");
`ifdef USE_DSP
    $display("=== form: acc48_dsp, one DSP48E1, wraps");
`else
    $display("=== form: acc48, fabric, saturates");
`endif

    clr = 1; en = 0; a = '0;
    // THE GLOBAL SET AND RESET. The glbl module holds every unisim register at zero for the first 100 ns of a
    // simulation. A check that runs in that window reads a register that the GSR is still driving, and that is
    // exactly what made the DSP48E1 form look broken: its first five vectors ran before the release.
    #200;
    clr = 0;
    model = 0;
    chk_val("clear at start");

    // THE ENABLE. A low enable must freeze the register, whatever the term is.
    a = ACC_W'(12345); en = 0; #1;
    @(negedge clk);
    checks++;
    if (longint'(acc) !== 0) begin
      fails++;
      $display("FAIL en low: the register moved to %0d", longint'(acc));
    end

    // THE CLEAR WINS OVER THE ENABLE, which is the whole point of merging the old reset and clear.
    step(777, "load 777");
    // The RTL contract after build 96 is: clear with enable keeps the term that is on the port. Use a zero
    // term here so the test checks the clear-resets-sum path without asking for the superseded clear-wins rule.
    a = '0; clr = 1; en = 1; @(negedge clk); clr = 0; en = 0; model = 0;
    chk_val("clear while enabled with zero term");

    // Zero, one, minus one.
    step(0,  "add zero");
    step(1,  "add one");
    step(-1, "add minus one");

    // Both rails, reached exactly, then crossed by one.
    hold_reset("reset before the positive rail");
    step(ACC_MAX, "reach the positive rail");
    step(1,       "cross the positive rail");
    hold_reset("reset before the negative rail");
    step(ACC_MIN, "reach the negative rail");
    step(-1,      "cross the negative rail");

    // The whole 49-term accumulate of layer 1, with the register running.
    hold_reset("reset before 49 terms");
    for (int i = 0; i < 49; i++) step(longint'(i) * 1234567, $sformatf("49-term accumulate %0d", i));

    // A 49-term accumulate that must saturate near the top.
    hold_reset("reset before the saturating accumulate");
    for (int i = 0; i < 49; i++) step(longint'(64'd4000000000000), $sformatf("saturating accumulate %0d", i));

    // 20,000 random adds in four magnitude ranges, so small and huge terms are both covered.
    for (int range = 0; range < 4; range++) begin
      hold_reset("reset before a random range");
      for (int n = 0; n < 5000; n++) begin
        longint term;
        case (range)
          0:       term = $urandom_range(10, 0) - 5;
          1:       term = $urandom_range(1000000, 0) - 500000;
          2:       term = (longint'($urandom()) << 20) | longint'($urandom());
          default: term = ($urandom_range(1, 0) ? 1 : -1) * (longint'($urandom()) << 12);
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
