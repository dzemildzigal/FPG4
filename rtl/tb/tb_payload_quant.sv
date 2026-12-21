// tb/tb_payload_quant.sv
//
// The gate for the quantizer of one element. It holds NO reference model. Every expected code comes from exact
// rational arithmetic in python/payload_quant_vectors.py, so the RTL is checked against a calculation that does
// not share its shift trick.
//
// The vector file also covers the values that sit exactly on a grid point and exactly on the midpoint between
// two, one unit either side, because that is where a rounding rule can be wrong and still look right.
//
// The block has two stages, so the stimulus changes on the falling edge and the answer is read one clock later.
`timescale 1ns/1ps

module tb_payload_quant
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_pquant_UE6M2.txt",
    parameter string             NAME  = "PQUANT UE6M2",
    // TWO MODES, ONE BLOCK. With `SR` low the vectors carry five fields and the block runs with STOCH off, which is
    // the inference path and must stay bit identical to what it was. With `SR` high the vectors carry a draw as a
    // sixth field, the block is built with STOCH on, and the expected code is the stochastic one from the same exact
    // rational reference.
    parameter bit                SR    = 1'b0
);

  logic                    clk = 1'b0;
  logic                    in_valid = 1'b0;
  logic signed [ACC_W-1:0] v = '0;
  scale_t                  code = '0;
  payload_t                p;
  logic                    clip, nan, out_valid;

  // THE SHIFT IS BUILT BY ITS OWN BLOCK AND THE VECTORS DO NOT CARRY IT. This bench is here to check the quantiser
  // against exact rational arithmetic, so the shift must come from somewhere. It comes from `quant_shift`, which has
  // its own gate and its own integer vectors in `tb_quant_shift`. If `quant_shift` is wrong the payload codes come out
  // wrong and the fraction reference in `python/payload_quant_vectors.py` says so, because that reference computes the
  // scale exactly and does not share the shift trick.
  logic signed [6:0] sft;
  quant_shift #(.FMT(FMT)) u_qsh (.p_exp(P_EXP), .code(code), .sft(sft));

  // THE BLOCK NOW TAKES THE MAGNITUDE AND THE SIGN, NOT THE SIGNED VALUE, because the magnitude is computed in the
  // collector where it is one register earlier and therefore free. The bench still reads a signed value from the
  // vectors, so it splits it here. This does not weaken the check: what this bench proves is the window, the ladder and
  // the count against exact rational arithmetic, and none of that changed.
  logic        [ACC_W-1:0] mag;
  logic                    sign;
  assign mag  = v[ACC_W-1] ? (ACC_W'(~v) + 1'b1) : ACC_W'(v);
  assign sign = v[ACC_W-1];

  // THE FRACTION BELOW THE SHIFT. In the encoder one barrel shifter computes this for the whole block and hands it to
  // all sixteen quantisers, so the bench models that split here: it computes the same value from `mag` and `sft`, and
  // if the block and the bench disagreed the stochastic vectors would say so on nearly every line.
  //
  //     frac16 = (mag mod 2^sft) * 2^16 >> sft
  //
  // A negative or zero shift loses no bits, so the fraction is zero there.
  // THE TWO PIECES THE ENCODER COMPUTES ONCE PER BLOCK: the value of the low bits scaled to sixteen bits, and whether
  // anything was lost below those sixteen.
  // THE BLOCK COMPUTES THE FRACTION ITSELF, from `mag` and `sft`, so the bench only supplies the draw. The first
  // version of this bench computed it outside and got the width wrong twice, which is exactly the class of fault
  // that puts a harness bug in the fault record.
  logic [15:0] draw = 16'd0;

  payload_quant #(.FMT(FMT), .STOCH(SR)) dut (.clk(clk), .in_valid(in_valid), .en_sr(SR), .sft(sft), .mag(mag), .sign(sign),
                                                  .code(code), .thr_pack('0), .draw(draw),
                                                  .nw_left(1'b0), .nw_d(6'd0), .nw_dl(6'd0), .nw_big(1'b0),
                                                  .p(p), .clip(clip), .nan(nan), .out_valid(out_valid));

  always #5 clk = ~clk;

  int          fd, n;
  logic [47:0] vv;
  logic [7:0]  vc;
  logic [15:0] vd;
  int          vp, vclip, vnan;
  int          checks = 0, fails = 0, k = 0;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    @(negedge clk);
    while (!$feof(fd)) begin
      vd = 16'd0;
      n = SR ? $fscanf(fd, "%h %h %h %h %d %d\n", vv, vc, vd, vp, vclip, vnan)
             : $fscanf(fd, "%h %h %h %d %d\n", vv, vc, vp, vclip, vnan);
      if (n == (SR ? 6 : 5)) begin
        // ONE VALUE PER TRANSACTION AND THE ANSWER IS POLLED FOR, NOT COUNTED AT.
        //
        // The first version held `in_valid` high on every clock and read the answer exactly one clock later, because
        // the block had two stages. That tied the bench to a pipeline depth. Adding a third stage made every code read
        // one value out of step, and the bench reported 6,457 failures that were its own. A bench that hard-codes the
        // latency of the block it checks cannot be used to measure a change to that latency.
        //
        // THE PIPELINED CASE IS NOT LOST. `tb_enc_block` feeds `in_valid` on eight consecutive clocks and checks all
        // sixteen payloads of every block, so back-to-back operation is gated there.
        v        = signed'(vv);
        code     = vc;
        draw     = vd;
        in_valid = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;

        // Poll for the answer, and LOOK BEFORE WAITING.
        //
        // My first version of this poll was a `do ... while`, which runs its body first and therefore waits one clock
        // before its first look. A two stage block answers in exactly that first clock, so the poll arrived one clock
        // after the answer had gone and the bench reported 5,666 failures on a design that was correct. Check, THEN
        // wait. Eight clocks is more than twice the deepest pipeline this block can have.
        k = 0;
        while ((out_valid !== 1'b1) && (k < 8)) begin
          @(negedge clk);
          k++;
        end

        checks++;
        if (out_valid !== 1'b1) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: v=%h code=%h no out_valid within eight clocks", NAME, vv, vc);
        end else begin
          checks += 4;
          if (p !== payload_t'(vp)) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: v=%h code=%h draw=%h p got %h want %h", NAME, vv, vc, vd, p, vp);
            // FOURTEEN ARGUMENTS FOR THIRTEEN SPECIFIERS SHIFTED EVERY FIELD BY ONE on the first version of this
            // line, so the bench reported a threshold of 10378 that was really the draw. Count the arguments against
            // the format before believing a debug print.
            if (SR && fails <= 3) $display("  NOTE sft=%0d n_q=%0d cnt=%0d g_lo=%0d r_win_q=%0d rem=%0d thr16=%0d lhs=%0d up=%b clp=%b frac16=%h nz=%b draw=%h",
                                           sft, dut.n_q, dut.cnt, dut.g_lo, dut.r_win_q,
                                           dut.r_win_q - dut.g_lo, dut.thr_q, dut.lhs_q, dut.up, dut.clp_q,
                                           dut.frac_q, dut.nz_q, dut.draw_q);
          end
          if (clip !== (vclip != 0)) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: v=%h code=%h clip got %b want %b", NAME, vv, vc, clip, vclip);
          end
          if (nan !== (vnan != 0)) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: v=%h code=%h nan got %b want %b", NAME, vv, vc, nan, vnan);
          end
          if (out_valid !== 1'b1) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: v=%h code=%h out_valid was low", NAME, vv, vc);
          end
        end

        // Let the answer clear before the next value, so the next poll cannot see this one's flag.
        while (out_valid === 1'b1) @(negedge clk);
      end
    end
    $fclose(fd);
    @(negedge clk);
    in_valid = 1'b0;
    @(negedge clk);
    checks++;
    if (out_valid !== 1'b0) begin
      fails++;
      $display("FAIL %s: out_valid stayed high after the last value", NAME);
    end
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule

module tb_pquant_ue6m2;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_pquant_UE6M2.txt"),
                     .NAME("PQUANT UE6M2")) t();
endmodule

module tb_pquant_ue5m3;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_pquant_UE5M3.txt"),
                     .NAME("PQUANT UE5M3")) t();
endmodule

// THE TWO STOCHASTIC BENCHES, built with STOCH on and reading a draw on every line.
module tb_pquant_sr_ue6m2;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_pquant_sr_UE6M2.txt"),
                     .NAME("PQUANT SR UE6M2"), .SR(1'b1)) t();
endmodule

module tb_pquant_sr_ue5m3;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_pquant_sr_UE5M3.txt"),
                     .NAME("PQUANT SR UE5M3"), .SR(1'b1)) t();
endmodule
