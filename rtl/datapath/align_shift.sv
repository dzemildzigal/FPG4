// align_shift.sv
//
// One building block: it moves ONE term from its own exponent to the one binary point of the layer
// accumulator. It has no clock, no multiplier and no divide.
//
// WHAT THE SHIFT IS. A term carries the value T * 2^y, where y = Y - OFFSET (68 for UE6M2). The layer sums at ONE point p, which
// is a field of the layer descriptor. So the term must be multiplied by 2^(y - p) = 2^E. A power of two
// multiply is a shift, so this block is a shifter, and spec section 5.6 calls it that.
//
// THE STRUCTURE: NORMALISE TO THE TOP, THEN SHIFT RIGHT ONCE.
//   The term is 21 bits and the accumulator is 48, so ACC_W - TERM_W = 27. Place the term at the TOP of the
//   accumulator field, which is the wire {t, 27'd0} and costs nothing, then shift RIGHT by s = 27 - E.
//     E = 27 gives s = 0 and the term lands at the top of the field
//     E = 0  gives s = 27 and the term lands at the bottom, which is exactly the point
//     E negative gives a larger s and the low bits fall off the bottom. That is the only place in the whole
//     datapath where a bit can be lost, and spec section 5.4 says so.
//   So one right shifter replaces a left shifter AND a right shifter, which is the obvious way to write it
//   and needs twice the hardware. The alternative was built and measured, see align_shift_bi.sv.
//
// WHY 6 STAGES. s is clamped to 0..63, because 1 + 2 + 4 + 8 + 16 + 32 = 63 covers any shift that can leave
// a bit in a 48-bit field.
//
// THE OUT-OF-RANGE CASES, both from the spec and not invented here:
//   s >= 48, so E <= -21: the whole term falls below the point. Section 5.6 says such a term "adds zero".
//   E > 27: the term does not fit the accumulator at all. Section 5.6 says overflow is not defined, so this
//           block CLAMPS the shift at 0 and raises ovf, which lets the layer counter see it instead of
//           wrapping silently.
`timescale 1ns/1ps

module align_shift
  import fpg4_pkg::*;
(
    input  logic signed [TERM_W-1:0] t,    // the term, 21 bits, exact
    input  logic [6:0]               y,    // raw exponent sum Y = ea + eb
    input  logic signed [10:0]       p27,  // shared p_exp + 27
    output logic signed [ACC_W-1:0]  a,    // the term at the point of the layer
    output logic                     ovf   // 1 means E is above 27, so the term cannot fit
);

    // The term sits at the top of the field. This is a rewiring, not a gate.
    logic signed [ACC_W-1:0] w;
    assign w = {t, 27'd0};

    // s = 27 - (Y - p_exp) = (p_exp + 27) - Y. The p_exp + 27 term is shared by the
    // whole lane array, so each lane does one subtract and no 9-bit exponent clamp.
    logic signed [10:0] s_full;
    assign s_full = p27 - $signed({4'b0000, y});

    // CLAMP. Above 63 the shift has no effect on a 48-bit field, below 0 the term is already at the top.
    logic [5:0] s;
    assign s   = (s_full < 0)   ? 6'd0  :
                 (s_full > 63)  ? 6'd63 : s_full[5:0];
    assign ovf = (s_full < 0);

    // SIX STAGES. Stage i shifts by 2^i when bit i of s is set. An arithmetic shift keeps the sign, so a
    // negative term stays negative all the way down.
    logic signed [ACC_W-1:0] v[7];
    assign v[0] = w;

    for (genvar i = 0; i < 6; i++) begin : g_stage
        assign v[i+1] = s[i] ? (v[i] >>> (1 << i)) : v[i];
    end

    // A term that falls entirely below the point adds zero, and it adds zero for either sign.
    assign a = (s >= 6'd48) ? '0 : v[6];

endmodule
