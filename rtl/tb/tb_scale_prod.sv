// tb/tb_scale_prod.sv
//
// The gate for scale_prod. It is EXHAUSTIVE: every one of the 256 scale codes on side A against every one of
// the 256 on side B, for both formats. That is 131,072 checks and there is no random sampling to argue about.
//
// WHAT THE CHECK IS. The reference decodes both scales as real numbers from the definition in the spec,
//   value = (1 + m / 2^M) * 2^(e - bias)
// multiplies them, and compares with what the block produced,
//   got   = (x / K^2) * 2^(y - 2*bias)
// Both sides are exact dyadic numbers, so the only slack is the last bit of a double. The tolerance is 1e-12
// relative, which is far below one part in 10^12 and far above a rounding artefact.
`timescale 1ns/1ps

module tb_scale_prod;
  import fpg4_pkg::*;

  scale_fmt_e fmt;
  scale_t     a, b;
  p_t         p;
  logic       nan;

  int checks = 0;
  int fails  = 0;

  scale_prod dut (.fmt(fmt), .a(a), .b(b), .p(p), .nan(nan));

  // The reference decode of one scale code, as a real number.
  function automatic real decode(input logic [SCALE_W-1:0] code, input scale_fmt_e f);
    int ebits, mbits, bias;
    int e, m;
    if (f == SCALE_UE6M2) begin
      ebits = UE6M2_EXP_W; mbits = UE6M2_MAN_W; bias = UE6M2_BIAS;
    end else begin
      ebits = UE5M3_EXP_W; mbits = UE5M3_MAN_W; bias = UE5M3_BIAS;
    end
    e = int'(code >> mbits);
    m = int'(code & ((1 << mbits) - 1));
    return (1.0 + real'(m) / real'(1 << mbits)) * (2.0 ** (real'(e) - real'(bias)));
  endfunction

  initial begin
    $display("");
    $display("=== scale_prod: every code pair, both formats ===");

    for (int f = 0; f < 2; f++) begin
      fmt = (f == 0) ? SCALE_UE6M2 : SCALE_UE5M3;
      for (int ia = 0; ia < 256; ia++) begin
        for (int ib = 0; ib < 256; ib++) begin
          real want, got, rel;
          a = scale_t'(ia);
          b = scale_t'(ib);
          #1;
          checks++;
          if (ia == 255 || ib == 255) begin
            // The NaN code is not a scale. The block must flag it and must not be trusted otherwise.
            if (nan !== 1'b1) begin
              fails++;
              if (fails < 6) $display("FAIL fmt %0d codes %0d %0d: NaN not flagged", f, ia, ib);
            end
          end else begin
            want = decode(scale_t'(ia), fmt) * decode(scale_t'(ib), fmt);
            got  = (real'(p.x) / (f == 0 ? 16.0 : 64.0)) * (2.0 ** (real'(p.y) - 2.0 * (f == 0 ? 31.0 : 15.0)));
            rel  = (want > got) ? (want - got) / want : (got - want) / want;
            if (nan !== 1'b0 || rel > 1e-12) begin
              fails++;
              if (fails < 6) $display("FAIL fmt %0d codes %0d %0d: want %e got %e", f, ia, ib, want, got);
            end
          end
        end
      end
      $display(" format %s done, %0d checks so far, %0d failures",
               (f == 0) ? "UE6M2" : "UE5M3", checks, fails);
    end

    // The two extreme significands, written out, so the bound is visible and not only asserted.
    fmt = SCALE_UE6M2; a = 8'h03; b = 8'h03; #1;   // mantissa 3 and 3, exponent 0 and 0
    $display(" UE6M2 max significand  x = %0d, want 49 (7 * 7)", p.x);
    fmt = SCALE_UE5M3; a = 8'h07; b = 8'h07; #1;   // mantissa 7 and 7, exponent 0 and 0
    $display(" UE5M3 max significand  x = %0d, want 225 (15 * 15)", p.x);
    fmt = SCALE_UE6M2; a = 8'hFC; b = 8'hFC; #1;   // the largest legal UE6M2 code
    $display(" UE6M2 max exponent sum y = %0d, want 126", p.y);

    $display("");
    if (fails == 0) $display("SCALE_PROD PASS: %0d checks, 0 failures", checks);
    else            $display("SCALE_PROD FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "scale_prod gate failed");
    $finish;
  end

endmodule
