// tb/tb_payload_quant.sv
//
// The gate for the quantizer of one element. It holds NO reference model. Every expected code comes from exact
// rational arithmetic in python/payload_quant_vectors.py, so the RTL is checked against a calculation that does
// not share its shift trick.
//
// The vector file also covers the values that sit exactly on a grid point and exactly on the midpoint between
// two, one unit either side, because that is where a rounding rule can be wrong and still look right.
`timescale 1ns/1ps

module tb_payload_quant
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_pquant_UE6M2.txt",
    parameter string             NAME  = "PQUANT UE6M2"
);

  logic signed [ACC_W-1:0] v = '0;
  scale_t                  code = '0;
  payload_t                p;
  logic                    clip, nan;

  payload_quant #(.FMT(FMT), .P_EXP(P_EXP)) dut (.v(v), .code(code), .p(p), .clip(clip), .nan(nan));

  int          fd, n;
  logic [47:0] vv;
  logic [7:0]  vc;
  int          vp, vclip, vnan;
  int          checks = 0, fails = 0;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %h %h %d %d\n", vv, vc, vp, vclip, vnan);
      if (n == 5) begin
        v    = signed'(vv);
        code = vc;
        #1;
        checks += 3;
        if (p !== payload_t'(vp)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: v=%h code=%h p got %h want %h", NAME, vv, vc, p, vp);
        end
        if (clip !== (vclip != 0)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: v=%h code=%h clip got %b want %b", NAME, vv, vc, clip, vclip);
        end
        if (nan !== (vnan != 0)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: v=%h code=%h nan got %b want %b", NAME, vv, vc, nan, vnan);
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

module tb_pquant_ue6m2;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_pquant_UE6M2.txt"),
                     .NAME("PQUANT UE6M2")) t();
endmodule

module tb_pquant_ue5m3;
  tb_payload_quant #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_pquant_UE5M3.txt"),
                     .NAME("PQUANT UE5M3")) t();
endmodule
