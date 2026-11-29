// scale_snap.sv
//
// One building block: the largest magnitude of a block goes in, and the 8 bit scale code of that block comes
// out. No clock, no multiplier, no division.
//
// WHERE IT SITS. This is spec 4.4 step 2, the scale choice. `amax16` finds the largest |v| of the block and this
// block turns it into the code whose scale puts that magnitude at six payload units, because the payload codes
// saturate at six. The reference is `python/fixp.py` `scale_code`, and `python/scale_snap_vectors.py` proves this
// block agrees with it on 176,572 values before it writes a single vector line.
//
// THE RULE. A scale code c means the scale `S(c) = N << sh` with `N = 2^M + m` and `sh = e + SH0 - P_EXP`. The
// encoder asks for the code whose `6 S` is closest to `amax`:
//
//     nearest:  the code whose midpoint to its neighbour is above amax, and a tie takes the EVEN code
//     up:       the smallest code whose `6 S` is at or above amax, so the payload never clips
//
// `nearest` is the forward rule and `up` is the backward rule of ADR-032, so the caller picks with the `up` port
// at run time, which is the standing rule that the user picks the mode and not the file.
//
// HOW IT FINDS THE CODE WITHOUT A DIVIDER OR A 255 ENTRY COMPARISON. The thresholds `6 N 2^sh` are a ladder in
// which every step doubles every `2^M` rungs, so ONE octave of `amax` covers exactly one exponent step and only
// the `2^M` rungs inside it have to be compared. The block therefore:
//
//   1. finds the top set bit of amax, `b`, which is the octave,
//   2. normalises amax into an eleven bit window `fw = amax >> (b-10)` and keeps a sticky bit,
//   3. tests `fw` against 1536 to decide which side of the ladder the octave is on, and so the shift `sh`,
//   4. cuts a nine bit window `win = amax >> (sh-2)`, two bits of room below the point so that every boundary of
//      the ladder lands on an integer,
//   5. counts how many of the `2^M` boundaries the value has passed, which is the mantissa of the code,
//   6. puts the exponent beside it and saturates.
//
// WHY TWO ROOM BITS. The boundaries are `12 (2N+1)` in the window domain, which is an integer; with one room bit
// they would be `6 (2N+1)`, also an integer, but a boundary that falls between two steps would need a half. Two
// bits make every boundary an integer for both formats and both sides of the ladder, which is what makes the
// count exact.
//
// COST, measured out of context on xc7z020clg400-1 with -max_dsp 0: see docs/rtl-plan.md section 5.11.
`timescale 1ns/1ps

module scale_snap
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,   // the scale format of the layer
    parameter logic signed [8:0] P_EXP = 9'sd62         // the raw exponent sum of the layer point
)(
    input  logic [ACC_W-1:0] amax,      // the largest magnitude of the block, unsigned
    input  logic             up,        // 0 = nearest to amax/6, 1 = at or above amax/6
    output scale_t           code       // the 8 bit scale code, 255 is never produced
);

    localparam int unsigned M    = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int unsigned NCOD = 1 << M;                  // 4 or 8 rungs inside one exponent step
    localparam int signed  SH0   = (FMT == SCALE_UE6M2) ? 35 : 20;   // off - bias - M
    localparam int signed  G     = (FMT == SCALE_UE6M2) ? 4 : 5;     // floor(log2(6 * 2^M))

    // ---------------------------------------------------------------- 1. the octave of amax
    // A balanced tree, not a chain. The chain over forty eight bits was fifteen levels deep and the whole block
    // measured 15.482 ns because of it. The tree is three levels: the highest non zero group of sixteen bits, then
    // eight, four, two and one inside that group, all in parallel.
    logic [2:0]  gor;                       // gor[i] is one when the sixteen bits of group i are not all zero
    logic [2:0]  gsel;                      // the highest non zero group, named gsel because g3 is a rung below
    logic [15:0] gwin;                      // that group's bits
    logic [7:0]  w8;
    logic [3:0]  w4;
    logic [1:0]  w2;
    // Four bits each, because eight does not fit in three. This is the third time in this project that a sized
    // literal too small for its value silently became zero: `3'd8` is 0, and the octave of every amax above 255
    // came out as zero with it.
    logic [3:0]  o8, o4, o2, o1;

    assign gor[0] = |amax[15:0];
    assign gor[1] = |amax[31:16];
    assign gor[2] = |amax[47:32];

    always_comb begin
        if (gor[2])      begin gsel = 3'd2; gwin = amax[47:32]; end
        else if (gor[1]) begin gsel = 3'd1; gwin = amax[31:16]; end
        else             begin gsel = 3'd0; gwin = amax[15:0];  end
    end

    always_comb begin
        if (|gwin[15:8]) begin w8 = gwin[15:8]; o8 = 4'd8; end
        else             begin w8 = gwin[7:0];  o8 = 4'd0; end
    end
    always_comb begin
        if (|w8[7:4]) begin w4 = w8[7:4]; o4 = 4'd4; end
        else          begin w4 = w8[3:0]; o4 = 4'd0; end
    end
    always_comb begin
        if (|w4[3:2]) begin w2 = w4[3:2]; o2 = 4'd2; end
        else          begin w2 = w4[1:0]; o2 = 4'd0; end
    end
    assign o1 = w2[1] ? 4'd1 : 4'd0;

    logic [5:0] b;
    assign b = 6'((6'(gsel) << 4) + 6'(o8) + 6'(o4) + 6'(o2) + 6'(o1));   // 0 to 47

    // ---------------------------------------------------------------- 2. the mantissa window and the sticky bit
    // The size cast comes FIRST. `signed'(b)` is a six bit signed value, so every b above thirty one is negative
    // and the shift went onto the shift-up path for half the range; the gate caught it on 24,188 lines.
    logic signed [6:0] b7, sft;
    assign b7  = 7'(b);
    assign sft = b7 - 7'sd10;

    logic [10:0] fw;
    logic        fst, fhi;
    // `high` is always zero here: the shift is the position of amax's own top bit, so the top bit of the window is
    // bit ten by construction. The testbench checks it, and the port stays connected so that a fault shows.
    norm_window u_win (.x(amax), .sft(sft), .win(fw), .sticky(fst), .high(fhi));

    // ---------------------------------------------------------------- 3. which side of the ladder
    // The step range is [6 * 2^M, 12 * 2^M) in units of 2^sh. With `sh = b - G` the value is `f * 2^G` and it
    // reaches the bottom of the range only when f is at least 6 * 2^M / 2^G, which is 1.5 for both formats.
    logic fb;
    assign fb = (fw >= 11'd1536);

    logic signed [6:0] sh;                                  // the shift of the chosen scale
    assign sh = b7 - 7'(G) - (fb ? 7'sd0 : 7'sd1);

    // ---------------------------------------------------------------- 4. the window with two room bits
    // win = amax >> (sh - 2). The window `fw` is amax >> (b - 10), so the extra shift is t = sh - b + 8, which is
    // 4 or 3 for UE6M2 and 3 or 2 for UE5M3, a constant once the format and the side are known.
    logic [2:0] t;
    assign t = 3'((8 - G) - (fb ? 0 : 1));      // 4 or 3 for UE6M2, 3 or 2 for UE5M3
    logic [9:0] win;
    logic       low, stw;
    always_comb begin
        case (t)
            3'd2: begin win = 10'(fw >> 2); low = |fw[1:0]; end
            3'd3: begin win = 10'(fw >> 3); low = |fw[2:0]; end
            default: begin win = 10'(fw >> 4); low = |fw[3:0]; end
        endcase
    end
    assign stw = fst | low;

    // ---------------------------------------------------------------- 5. the rungs, in the window domain
    // The mantissa of the code is the number of boundaries the value has passed. `nearest` compares against the
    // midpoints 12 (2N+1); `up` compares against the thresholds 24 N. An odd rung counts a tie, because a tie
    // between an odd code and an even one takes the even code, which is the upper one.
    localparam logic [9:0] M0 = (FMT == SCALE_UE6M2) ? 10'd108 : 10'd204;
    localparam logic [9:0] M1 = (FMT == SCALE_UE6M2) ? 10'd132 : 10'd228;
    localparam logic [9:0] M2 = (FMT == SCALE_UE6M2) ? 10'd156 : 10'd252;
    localparam logic [9:0] M3 = (FMT == SCALE_UE6M2) ? 10'd180 : 10'd276;
    localparam logic [9:0] M4 = 10'd300;
    localparam logic [9:0] M5 = 10'd324;
    localparam logic [9:0] M6 = 10'd348;
    localparam logic [9:0] M7 = 10'd372;
    localparam logic [9:0] T0 = (FMT == SCALE_UE6M2) ? 10'd96  : 10'd192;
    localparam logic [9:0] T1 = (FMT == SCALE_UE6M2) ? 10'd120 : 10'd216;
    localparam logic [9:0] T2 = (FMT == SCALE_UE6M2) ? 10'd144 : 10'd240;
    localparam logic [9:0] T3 = (FMT == SCALE_UE6M2) ? 10'd168 : 10'd264;
    localparam logic [9:0] T4 = 10'd288;
    localparam logic [9:0] T5 = 10'd312;
    localparam logic [9:0] T6 = 10'd336;
    localparam logic [9:0] T7 = 10'd360;

    logic g0, g1, g2, g3, g4, g5, g6, g7;
    assign g0 = up ? ((win > T0) | ((win == T0) & stw)) : ((win > M0) | ((win == M0) & (stw | 1'b0)));
    assign g1 = up ? ((win > T1) | ((win == T1) & stw)) : ((win > M1) | ((win == M1) & (stw | 1'b1)));
    assign g2 = up ? ((win > T2) | ((win == T2) & stw)) : ((win > M2) | ((win == M2) & (stw | 1'b0)));
    assign g3 = up ? ((win > T3) | ((win == T3) & stw)) : ((win > M3) | ((win == M3) & (stw | 1'b1)));
    assign g4 = up ? ((win > T4) | ((win == T4) & stw)) : ((win > M4) | ((win == M4) & (stw | 1'b0)));
    assign g5 = up ? ((win > T5) | ((win == T5) & stw)) : ((win > M5) | ((win == M5) & (stw | 1'b1)));
    assign g6 = up ? ((win > T6) | ((win == T6) & stw)) : ((win > M6) | ((win == M6) & (stw | 1'b0)));
    assign g7 = up ? ((win > T7) | ((win == T7) & stw)) : ((win > M7) | ((win == M7) & (stw | 1'b1)));

    // The low half of the rungs is 4 or 8 wide, the high half only exists in the wider format.
    logic [3:0] cnt4, cnt8;
    assign cnt4 = 4'(g0) + 4'(g1) + 4'(g2) + 4'(g3);
    assign cnt8 = cnt4 + 4'(g4) + 4'(g5) + 4'(g6) + 4'(g7);

    // ---------------------------------------------------------------- 6. the code
    logic [3:0] cnt;                                        // 0 to NCOD inclusive
    assign cnt = (NCOD == 8) ? cnt8 : cnt4;

    logic        carry;
    logic [2:0]  man;                                       // the mantissa field of the code
    assign carry = (cnt == 4'(NCOD));                       // past the last rung: the next step, mantissa zero
    assign man   = carry ? 3'd0 : 3'(cnt);

    logic signed [10:0] e;                                  // the exponent field before saturation
    assign e = 11'(sh) - 11'(SH0) + 11'(P_EXP) + 11'(carry);

    // The code is the exponent field above the mantissa, `code = e * 2^M + man`. An exponent field of zero is a
    // legal field, so only a field BELOW zero saturates at zero; anything past 254 saturates at 254. Code 255 is the NaN code and this block never produces it,
    // because the scale of a real block is a real number and never a NaN.
    logic [14:0] raw;
    assign raw = (e < 11'sd0) ? 15'd0 : (15'(e) << M) + 15'(man);

    always_comb begin
        if (raw > 15'd254) code = 8'd254;
        else               code = 8'(raw);
    end

endmodule
