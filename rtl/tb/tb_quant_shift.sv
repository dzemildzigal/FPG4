// tb/tb_quant_shift.sv
//
// The gate for the shift amount of one block. It holds NO reference model. Every expected answer comes from integer
// arithmetic in `python/quant_shift_vectors.py`, which does not share a line of code with the RTL.
//
// WHY THIS BLOCK GETS ITS OWN GATE. It is four lines of datapath and it sits in front of both quantisers, so a wrong
// constant here makes every payload code in the design wrong while the payload gate still passes its own cases. Two
// things can be wrong: the sum of the format constants, and the clamp. The vector file is built to expose both.
//
// WHAT THE FILE MUST CONTAIN, or the gate cannot fail on the faults it guards:
//
//   1. both formats, because the format decides M and SH0, and a wrong M is one addition away from a right answer
//      for most codes
//   2. layer points from -256 to +255, well past the real window of -96 to +80
//   3. cases that land exactly on +63 and -63 and one past each, so removing the clamp fails the gate
//   4. codes 0 to 255, so every exponent field is walked
//
// THE BLOCK IS COMBINATIONAL, so the stimulus moves on the falling edge and the answer is read one nanosecond later.
// Reading it on the edge would sample the value from before the stimulus changed.
`timescale 1ns/1ps

module tb_quant_shift
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT  = SCALE_UE6M2,
    parameter string      VEC  = "tb/vec_qshift_UE6M2.txt",
    parameter string      NAME = "QSHIFT UE6M2"
);

  logic                    clk = 1'b0;
  logic signed [8:0]       p_exp = 9'sd0;
  scale_t                  code = '0;
  logic signed [6:0]       sft;

  quant_shift #(.FMT(FMT)) dut (.p_exp(p_exp), .code(code), .sft(sft));

  always #5 clk = ~clk;

  int         fd, n;
  logic [7:0] vc;
  int         vp, ws;
  int         checks = 0, fails = 0;
  int         nclamp = 0;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %d %d\n", vc, vp, ws);
      if (n == 3) begin
        @(negedge clk);
        code  = vc;
        p_exp = 9'(vp);          // the point is nine bits signed, and the file stays inside that
        #1;                      // combinational block: it has settled one nanosecond after the stimulus moved
        checks++;
        if (ws == 63 || ws == -63) nclamp++;
        if (sft !== 7'(ws)) begin
          fails++;
          if (fails <= 10)
            $display("FAIL %s: code=%h p_exp=%0d sft got %0d want %0d", NAME, vc, vp, sft, ws);
        end
      end
    end
    $fclose(fd);

    // THE CLAMP MUST BE EXERCISED, or the gate cannot fail on a missing clamp. If the vector file ever loses its
    // saturated cases this line stops the gate instead of letting it pass on unsaturated ones.
    if (nclamp < 100) begin
      fails++;
      $display("FAIL %s: only %0d saturated cases in %0d. The clamp is not being tested.", NAME, nclamp, checks);
    end

    if (fails == 0) $display("%s PASS: %0d checks, %0d saturated, 0 failures", NAME, checks, nclamp);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule

module tb_qshift_ue6m2;
  tb_quant_shift #(.FMT(fpg4_pkg::SCALE_UE6M2), .VEC("tb/vec_qshift_UE6M2.txt"),
                   .NAME("QSHIFT UE6M2")) t();
endmodule

module tb_qshift_ue5m3;
  tb_quant_shift #(.FMT(fpg4_pkg::SCALE_UE5M3), .VEC("tb/vec_qshift_UE5M3.txt"),
                   .NAME("QSHIFT UE5M3")) t();
endmodule
