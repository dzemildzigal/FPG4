// tb/tb_dsp_probe.sv  (a diagnostic, not a gate)
//
// The DSP48E1 form of the accumulator did not load, so this drives THREE OPMODE codes with the same stimulus.
// The point is to find out which half is broken: the A:B input path, or the P feedback in the Z mux.
//   0100011   Z = P,  X = A:B    the first attempt. RESULT: dead, A:B stayed zero.
//   1000010   Z = C,  X = P      the term on the 48-bit C input, P fed back through the X mux
//   1000000   Z = C,  X = 0      a plain load of C, no feedback, which proves C is wired up
// The term drives A:B, C and D at the same time, so every instance sees the same number.
`timescale 1ns/1ps

module tb_dsp_probe;

  localparam logic [6:0] OPM [3] = '{7'b0100011, 7'b1000010, 7'b1000000};

  logic        clk = 0;
  logic [47:0] a   = 48'd777;
  logic [47:0] p   [3];

  always #5 clk = ~clk;

  for (genvar i = 0; i < 3; i++) begin : g_slice
    DSP48E1 #(
        .USE_MULT("NONE"), .USE_DPORT("FALSE"), .USE_SIMD("ONE48"),
        .A_INPUT("DIRECT"), .B_INPUT("DIRECT"),
        .OPMODEREG(0), .ALUMODEREG(0), .CARRYINSELREG(0),
        .AREG(0), .BREG(0), .CREG(0), .DREG(0), .MREG(0), .PREG(1), .ADREG(0),
        .ACASCREG(0), .BCASCREG(0), .USE_PATTERN_DETECT("NO_PATDET")
    ) u_slice (
        .CLK(clk), .OPMODE(OPM[i]), .ALUMODE(4'b0000), .CARRYINSEL(3'b000), .CARRYIN(1'b0),
        .A(a[47:18]), .B(a[17:0]), .C(a), .D(25'd0), .INMODE(5'b00000),
        .PCIN(48'd0), .ACIN(30'd0), .BCIN(18'd0),
        .CEA1(1'b0), .CEA2(1'b0), .CEB1(1'b0), .CEB2(1'b0), .CEC(1'b0), .CED(1'b0), .CEM(1'b0),
        .CEP(1'b1), .CEAD(1'b0), .CEALUMODE(1'b0), .CECTRL(1'b0), .CECARRYIN(1'b0),
        .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0), .RSTM(1'b0), .RSTP(1'b0),
        .RSTALUMODE(1'b0), .RSTCTRL(1'b0), .RSTALLCARRYIN(1'b0),
        .P(p[i]), .PCOUT(), .ACOUT(), .BCOUT(), .CARRYOUT(), .OVERFLOW(), .UNDERFLOW()
    );
  end

  initial begin
    $display("");
    repeat (2) @(negedge clk);
    $display(" two adds of 777:   Z=P,X=A:B %0d | Z=C,X=P %0d | Z=C,X=0 %0d", p[0], p[1], p[2]);
    $display("   want             %0d | %0d | %0d", 48'd1554, 48'd1554, 48'd777);
    a = 48'd1;
    repeat (2) @(negedge clk);
    $display(" two adds of 1:     Z=P,X=A:B %0d | Z=C,X=P %0d | Z=C,X=0 %0d", p[0], p[1], p[2]);
    $display("   want             %0d | %0d | %0d", 48'd1556, 48'd1556, 48'd1);
    $finish;
  end

endmodule
