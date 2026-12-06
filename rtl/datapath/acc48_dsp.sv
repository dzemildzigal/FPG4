// acc48_dsp.sv  (a measured alternative, kept in the repository on Dzemo's instruction)
//
// STATUS: UNVERIFIED. It synthesizes to 49 LUT6, 0 fabric flip flops, one DSP48E1 and a 0.973 ns path, but its
// gate does NOT pass. In simulation the P register stayed at zero for the accumulate code 0100011, even though
// the unisim model lists that code as valid, so the term never reached the slice. Nothing here is claimed as
// working. The way to settle it is a post-synthesis simulation, which tests the mapped hardware instead of the
// primitive model.
//
// THE SAME ACCUMULATOR IN ONE DSP48E1 SLICE, with the multiplier switched off. This file is the one exception
// to the standing rule that every synthesis report shows DSP48E1 = 0, and it exists so the rule has a price
// attached to it instead of being an article of faith.
//
// WHY IT FITS IN ONE SLICE. DSP48E1 holds a 48-bit adder followed by a 48-bit register P. The adder adds three
// muxed inputs, and one of its inputs is the 48-bit concatenation A:B. So `P = P + A:B` is exactly a 48-bit
// accumulate, with the register inside the slice and no fabric logic at all.
//   OPMODE 010 00 11   Z mux selects P, Y mux selects zero, X mux selects A:B
//   ALUMODE 0000       W = X + Y + Z
//   USE_MULT "NONE"    the multiplier is switched off, so the slice is a plain 48-bit adder
//
// WHAT IT CANNOT DO. It cannot saturate. The register sits inside the slice, so the rail cannot be loaded
// without an adder that forms `rail - acc`, which is 48 bits of subtracted fabric logic, or a mux on the
// output, which would make the output disagree with the state. So this form WRAPS, and it reports the
// overflow. Measured either way, and the report records the conflict.
`timescale 1ns/1ps

module acc48_dsp
  import fpg4_pkg::*;
(
    input  logic                    clk,
    input  logic                    clr,   // drives the P register reset
    input  logic                    en,    // drives the P register clock enable
    input  logic signed [ACC_W-1:0] a,
    output logic signed [ACC_W-1:0] acc,
    output logic                    ovf
);

    logic signed [ACC_W-1:0] sum;

    assign sum = acc + a;
    assign ovf = (acc[ACC_W-1] == a[ACC_W-1]) && (sum[ACC_W-1] != a[ACC_W-1]);

    DSP48E1 #(
        .USE_MULT          ("NONE"),   // no multiplier, this slice is an adder
        .USE_DPORT         ("FALSE"),
        .USE_SIMD          ("ONE48"),
        .A_INPUT           ("DIRECT"),
        .B_INPUT           ("DIRECT"),
        .OPMODEREG         (0),        // OPMODE is a constant, so it needs no register and no enable
        .ALUMODEREG        (0)     ,
        .CARRYINSELREG     (0)     ,
        .AREG              (0),        // no register on the way in: the term must reach the adder on the
        .BREG              (0),        // same cycle it arrives, because the adder is the accumulator
        .CREG              (0),
        .DREG              (0),
        .MREG              (0),
        .PREG              (1),        // the accumulator register, the only register in this block
        .ADREG             (0),
        .ACASCREG          (0),          // the A cascade register must be off when AREG is off
        .BCASCREG          (0),
        .USE_PATTERN_DETECT("NO_PATDET")
    ) u_acc (
        .CLK          (clk),
        .OPMODE       (7'b0100011),
        .ALUMODE      (4'b0000),
        .CARRYINSEL   (3'b000),
        .CARRYIN      (1'b0),
        .A            (a[ACC_W-1:18]),   // A:B is the 48-bit adder input, A is the top 30 bits
        .B            (a[17:0]),         // B is the low 18 bits
        .C            (48'd0),
        .D            (25'd0),
        .INMODE       (5'b00000),
        .PCIN         (48'd0),
        .ACIN         (30'd0),
        .BCIN         (18'd0),
        .CEA1         (1'b0),
        .CEA2         (1'b0),
        .CEB1         (1'b0),
        .CEB2         (1'b0),
        .CEC          (1'b0),
        .CED          (1'b0),
        .CEM          (1'b0),
        .CEP          (en),
        .CEAD         (1'b0),
        .CEALUMODE    (1'b0),
        .CECTRL       (1'b0),
        .CECARRYIN    (1'b0),
        .RSTA         (1'b0),
        .RSTB         (1'b0),
        .RSTC         (1'b0),
        .RSTD         (1'b0),
        .RSTM         (1'b0),
        .RSTP         (clr),
        .RSTALUMODE   (1'b0),
        .RSTCTRL      (1'b0),
        .RSTALLCARRYIN(1'b0),
        .P            (acc),
        .PCOUT        (),
        .ACOUT        (),
        .BCOUT        (),
        .CARRYOUT     (),
        .PATTERNDETECT(),
        .PATTERNBDETECT(),
        .OVERFLOW     (),
        .UNDERFLOW    ()
    );

endmodule
