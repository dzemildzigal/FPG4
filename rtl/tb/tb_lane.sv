// tb/tb_lane.sv
//
// The gate for the whole lane: six measured parts, four registers, one 48-bit saturating accumulator.
// THE REFERENCE IS 64 BITS AND IT IS WRITTEN FROM THE SPECIFICATION, not from the blocks: it decodes the
// payloads from the E2M1 grid, forms the signed block sum, multiplies the two significands, shifts by
// E = Y - point, and saturates the accumulator. Every step is an integer, so nothing can be off by a rounding.
`timescale 1ns/1ps

module tb_lane;
  import fpg4_pkg::*;

  localparam int YMIN = 62;                      // the lowest raw exponent sum in this test, ea + eb
  localparam logic signed [8:0] YMIN_Q = 9'sd62; // the same number as the lane's parameter. A sized literal
                                                 // cannot take a parenthesised value, so it is a localparam.
  localparam longint ACC_MAX =  64'sh7FFFFFFFFFFF;
  localparam longint ACC_MIN = -64'sh800000000000;

  logic                    clk = 0;
  logic                    clr = 1, in_valid = 0;
  payload_t                ia[BLOCK], iw[BLOCK];
  scale_t                  sc_a, sc_w;
  logic signed [ACC_W-1:0] acc;
  logic                    ovf, acc_valid;

  lane #(.FMT(SCALE_UE6M2), .P_EXP(YMIN_Q)) dut (
      .clk(clk), .clr(clr), .in_valid(in_valid),
      .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
      .acc(acc), .ovf(ovf), .acc_valid(acc_valid)
  );

  localparam int MAG[8] = '{0, 1, 2, 3, 4, 6, 8, 12};   // the payload grid in halves

  int     checks = 0;
  int     fails  = 0;
  longint model;

  always #5 clk = ~clk;

  function automatic longint sat48(input longint v);
    return (v > ACC_MAX) ? ACC_MAX : (v < ACC_MIN) ? ACC_MIN : v;
  endfunction

  // Pushes one block and checks the accumulator after the five-cycle latency.
  task automatic push(input int ea, input int eb, input int ma, input int mb, input string what);
    longint s, t, av, add;
    int     e, want_ovf;
    s = 0;
    for (int i = 0; i < BLOCK; i++) begin
      ia[i] = payload_t'({$urandom_range(1, 0), 3'($urandom_range(7, 0))});
      iw[i] = payload_t'({$urandom_range(1, 0), 3'($urandom_range(7, 0))});
      s += ((ia[i][3] ? -1 : 1) * MAG[ia[i][2:0]]) * ((iw[i][3] ? -1 : 1) * MAG[iw[i][2:0]]);
    end
    sc_a = scale_t'({6'(ea), 2'(ma)});
    sc_w = scale_t'({6'(eb), 2'(mb)});

    t   = s * longint'(4 + ma) * longint'(4 + mb);      // the significand product, exact
    e   = (ea + eb) - YMIN;
    want_ovf = (e > 27) ? 1 : 0;
    if (e > 27)      add = 0;                            // not checked, the flag is
    else if (e >= 0) add = t <<< e;
    else             add = t >>> (-e);
    model = sat48(model + add);

    // THE STIMULUS MOVES ON THE NEGEDGE ONLY. My first version raised in_valid just before a posedge and
    // dropped it in the same time step as that posedge, which is a race: the register could sample the drop.
    // Every transition below sits half a cycle away from an edge, so there is no race to lose.
    in_valid = 1;
    @(negedge clk);                 // in_valid stays high across exactly one posedge
    in_valid = 0;
    repeat (5) @(posedge clk);      // five edges: four pipeline registers and the accumulator's own
    @(negedge clk);

    checks++;
    if (longint'(acc) !== model) begin
      fails++;
      $display("FAIL %s: acc got %0d want %0d (S %0d, t %0d, e %0d)", what, longint'(acc), model, s, t, e);
    end
    checks++;
    if (ovf !== want_ovf[0]) begin
      fails++;
      $display("FAIL %s: ovf got %0d want %0d", what, ovf, want_ovf);
    end
  endtask

  initial begin
    $display("");
    $display("=== lane: directed blocks, then 49-block reductions and one saturating reduction ===");

    clr = 1; in_valid = 0;
    repeat (2) @(negedge clk);
    clr = 0;
    model = 0;
    @(negedge clk);

    // e = 0, the whole block at the point.
    push(YMIN, 0, 3, 3, "lowest exponent, mantissas max");
    // e = 27, the top of the alignment range.
    push(YMIN + 20, 7, 0, 0, "exponent offset 27");
    // e = 28, above the range, so the flag must rise.
    push(YMIN + 20, 8, 0, 0, "exponent offset 28 is past the range");

    // A whole 49-block reduction, the real length of layer 1, with the exponents inside the range.
    clr = 1; @(negedge clk); clr = 0; model = 0;
    for (int b = 0; b < 49; b++)
      push(YMIN + (b % 20), $urandom_range(7, 0), $urandom_range(3, 0), $urandom_range(3, 0),
           $sformatf("49-block reduction %0d", b));

    // A reduction that must saturate: every block at the top of the range.
    clr = 1; @(negedge clk); clr = 0; model = 0;
    for (int b = 0; b < 49; b++)
      push(YMIN + 20, 7, 3, 3, $sformatf("saturating reduction %0d", b));

    $display("");
    if (fails == 0) $display("LANE PASS: %0d checks, 0 failures", checks);
    else            $display("LANE FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "lane gate failed");
    $finish;
  end

endmodule
