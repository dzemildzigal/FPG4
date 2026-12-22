// tb/tb_scale_snap.sv
//
// The gate for the scale chooser. It holds no reference model. Every expected code comes from
// `python/fixp.scale_code`, and `python/scale_snap_vectors.py` checks its own step by step model against that
// reference before it writes a line, so the file carries answers that the hardware never produced.
//
// The vector file carries both rules on every value: `nearest` for the forward pass and `up` for the backward
// pass, so one run proves both. The block has eight clocks of pipeline, so the stimulus changes on the falling edge
// and the answer is read eight clocks later.
`timescale 1ns/1ps

module tb_scale_snap
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_snap_UE6M2.txt",
    parameter string             NAME  = "SNAP UE6M2"
);

  logic                    clk = 1'b0;
  logic                    in_valid = 1'b0, up = 1'b0;
  logic        [ACC_W-1:0] amax = '0;
  scale_t                  code;
  logic                    out_valid;

  logic signed [8:0] pe_r;   // DECLARED BEFORE THE INSTANCE, or it is implicitly declared there and this is a duplicate
  scale_snap #(.FMT(FMT)) dut (.clk(clk), .in_valid(in_valid), .p_exp(pe_r), .amax(amax), .up(up),
                                               .code(code), .out_valid(out_valid));

  always #5 clk = ~clk;

  int          fd, n, vup, vcode, vpe, checks = 0, fails = 0;
  logic [47:0] vamax;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    @(negedge clk);
    in_valid = 1'b1;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %d %h %d\n", vamax, vup, vcode, vpe);
      if (n == 4) begin
        amax = vamax;
        up   = (vup != 0);
        pe_r = 9'(vpe);
        repeat (8) @(negedge clk);          // eight clocks
        checks += 3;
        if (out_valid !== 1'b1) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: amax=%h out_valid was low", NAME, vamax);
        end
        if (code !== 8'(vcode)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: amax=%h up=%0d code got %h want %h", NAME, vamax, vup, code, vcode);
        end
        // The window cannot overflow when the shift is the position of amax's own top bit.
        if (dut.fhi !== 1'b0) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: amax=%h the window overflowed", NAME, vamax);
        end
      end
    end
    $fclose(fd);
    @(negedge clk);
    in_valid = 1'b0;
    repeat (8) @(negedge clk);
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

module tb_snap_ue6m2;
  tb_scale_snap #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_snap_UE6M2.txt"),
                  .NAME("SNAP UE6M2")) t();
endmodule

module tb_snap_ue5m3;
  tb_scale_snap #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_snap_UE5M3.txt"),
                  .NAME("SNAP UE5M3")) t();
endmodule
