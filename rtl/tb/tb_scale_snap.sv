// tb/tb_scale_snap.sv
//
// The gate for the scale chooser. It holds no reference model. Every expected code comes from
// `python/fixp.scale_code`, and `python/scale_snap_vectors.py` checks its own step by step model against that
// reference before it writes a line, so the file carries answers that the hardware never produced.
//
// The vector file also carries the two rules on every value: `nearest` for the forward pass and `up` for the
// backward pass, so one run of this gate proves both.
`timescale 1ns/1ps

module tb_scale_snap
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_snap_UE6M2.txt",
    parameter string             NAME  = "SNAP UE6M2"
);

  logic        [ACC_W-1:0] amax = '0;
  logic                    up = 1'b0;
  scale_t                  code;

  scale_snap #(.FMT(FMT), .P_EXP(P_EXP)) dut (.amax(amax), .up(up), .code(code));

  int          fd, n, vup, vcode, checks = 0, fails = 0;
  logic [47:0] vamax;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %d %h\n", vamax, vup, vcode);
      if (n == 3) begin
        amax = vamax;
        up   = (vup != 0);
        #1;
        checks += 2;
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
