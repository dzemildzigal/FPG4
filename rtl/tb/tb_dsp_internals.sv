// tb/tb_dsp_internals.sv  (a diagnostic, not a gate)
//
// One DSP48E1 slice, driven as a 48-bit accumulator, with the INTERNAL signals of the unisim model printed
// so a single run shows exactly where the value stops. The instance path reaches into the model on purpose.
`timescale 1ns/1ps

module tb_dsp_internals;

  logic        clk = 0;
  logic [47:0] a   = 48'd777;
  logic [47:0] p;

  always #5 clk = ~clk;

  DSP48E1 #(
      .USE_MULT("NONE"), .USE_DPORT("FALSE"), .USE_SIMD("ONE48"),
      .A_INPUT("DIRECT"), .B_INPUT("DIRECT"),
      .OPMODEREG(0), .ALUMODEREG(0), .CARRYINSELREG(0),
      .AREG(0), .BREG(0), .CREG(0), .DREG(0), .MREG(0), .PREG(1), .ADREG(0),
      .ACASCREG(0), .BCASCREG(0), .USE_PATTERN_DETECT("NO_PATDET")
  ) dut (
      .CLK(clk), .OPMODE(7'b0100011), .ALUMODE(4'b0000), .CARRYINSEL(3'b000), .CARRYIN(1'b0),
      .A(a[47:18]), .B(a[17:0]), .C(48'd0), .D(25'd0), .INMODE(5'b00000),
      .PCIN(48'd0), .ACIN(30'd0), .BCIN(18'd0),
      .CEA1(1'b0), .CEA2(1'b0), .CEB1(1'b0), .CEB2(1'b0), .CEC(1'b0), .CED(1'b0), .CEM(1'b0),
      .CEP(1'b1), .CEAD(1'b0), .CEALUMODE(1'b0), .CECTRL(1'b0), .CECARRYIN(1'b0),
      .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0), .RSTM(1'b0), .RSTP(1'b0),
      .RSTALUMODE(1'b0), .RSTCTRL(1'b0), .RSTALLCARRYIN(1'b0),
      .P(p), .PCOUT(), .ACOUT(), .BCOUT(), .CARRYOUT(), .OVERFLOW(), .UNDERFLOW()
  );

  initial begin
    $display("");
    repeat (3) @(negedge clk);
    $display(" CLK      %b", dut.clk_in);
    $display(" cep      %b   rstp %b", dut.cep_in, dut.rstp_in);
    $display(" a=%h  b=%h", a[47:18], a[17:0]);
    $display(" qa_o_mux %h", dut.qa_o_mux);
    $display(" qb_o_mux %h", dut.qb_o_mux);
    $display(" qopmode  %b", dut.qopmode_o_mux);
    $display(" qx_o_mux %h", dut.qx_o_mux);
    $display(" qy_o_mux %h", dut.qy_o_mux);
    $display(" qz_o_mux %h", dut.qz_o_mux);
    $display(" alu_o    %h", dut.alu_o);
    $display(" qp_o_reg1 %h", dut.qp_o_reg1);
    $display(" P        %h", p);
    $finish;
  end

endmodule
