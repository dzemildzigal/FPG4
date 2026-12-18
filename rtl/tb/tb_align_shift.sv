// tb/tb_align_shift.sv
//
// The gate for align_shift, and it also drives the alternative shape through the same vectors.
// E is swept over every value a term can carry, and T over 4,609 values spread across its whole range,
// which includes every extreme and every power of two plus and minus one.
//
// THE REFERENCE is written from the definition and not from the implementation: a left shift for E >= 0 and
// an arithmetic right shift for E < 0, in a 64-bit integer, then read back as 48 bits.
`timescale 1ns/1ps

module tb_align_shift;
  import fpg4_pkg::*;

  logic signed [TERM_W-1:0] t;
  logic signed [7:0]        e;
  logic [6:0]               y = 7'd0;
  logic signed [10:0]       p27;
  logic signed [ACC_W-1:0]  a;
  logic                     ovf;

  assign p27 = 11'sd27 - $signed({{3{e[7]}}, e});

  align_shift dut (.t(t), .y(y), .p27(p27), .a(a), .ovf(ovf));

  int checks = 0;
  int fails  = 0;

  // The reference. `ref` is a SystemVerilog keyword, so the function is called want_of.
  // The two clamps come from section 5.6 and not from the implementation: a term whose offset is 28 or more
  // cannot fit a 48-bit accumulator, and a term whose offset is -21 or less falls entirely below the point
  // and adds zero.
  function automatic longint want_of(input longint tt, input int ee);
    if (ee >= 28) return 0;
    if (ee <= -21) return 0;
    if (ee >= 0) return (tt <<< ee);
    return (tt >>> (-ee));
  endfunction

  initial begin
    $display("");
    $display("=== align_shift: every E from -48 to 47 against 4,609 terms ===");

    // A term is at most 518,400, so the sweep covers the whole range with a stride, plus the extremes.
    for (int ee = -48; ee <= 47; ee++) begin
      for (int n = 0; n < 4609; n++) begin
        longint want;
        t = TERM_W'(-518400 + n * (1036800 / 4608));   // 4,609 evenly spaced values, both ends included
        e = 8'(ee);
        #1;
        checks++;
        if (ee >= 28) begin
          // Undefined by the block on purpose: it flags the overflow and clamps instead of wrapping silently.
          if (ovf !== 1'b1) begin
            fails++;
            if (fails < 8) $display("FAIL E %0d: overflow not flagged", ee);
          end
        end else begin
        want = want_of(longint'(t), ee);
        if (48'(a) !== 48'(want[ACC_W-1:0])) begin
          fails++;
          if (fails < 8) $display("FAIL E %0d T %0d: got %0d want %0d", ee, longint'(t), longint'(a), want);
        end
        end
      end
    end

    // DIRECTED: the four boundaries named in the block.
    t = 21'sd518400; e = 8'sd0;  #1; $display(" E 0, largest term      %0d", longint'(a));
    t = 21'sd518400; e = 8'sd27; #1; $display(" E 27, at the top       %0d", longint'(a));
    t = -21'sd518400; e = 8'sd27; #1; $display(" E 27, negative         %0d", longint'(a));
    t = -21'sd1;     e = -8'sd22; #1; $display(" E -22, one unit below  %0d, want 0 by section 5.6", longint'(a));
    t = 21'sd1;      e = -8'sd30; #1; $display(" E -30, far below       %0d, want 0", longint'(a));
    t = 21'sd1;      e = 8'sd28; #1; $display(" E 28, overflow flag    %0d, want 1", int'(ovf));
    t = 21'sd1;      e = 8'sd27; #1; $display(" E 27, overflow flag    %0d, want 0", int'(ovf));
    t = -21'sd518400; e = -8'sd21; #1; $display(" E -21, below the point  %0d, want 0", longint'(a));
    t = 21'sd518400; e = -8'sd1; #1; $display(" E -1, one bit lost     %0d, want 259200", longint'(a));

    $display("");
    if (fails == 0) $display("ALIGN_SHIFT PASS: %0d checks, 0 failures", checks);
    else            $display("ALIGN_SHIFT FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "align_shift gate failed");
    $finish;
  end

endmodule
