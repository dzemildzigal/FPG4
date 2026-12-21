// scale_snap.sv
//
// One building block: the largest magnitude of a block goes in, and the 8 bit scale code of that block comes out
// four clocks later. No multiplier, no division.
//
// WHERE IT SITS. This is spec 4.4 step 2, the scale choice. `amax16` finds the largest |v| of the block and this
// block turns it into the code whose scale puts that magnitude at six payload units, because the payload codes
// saturate at six. The reference is `python/fixp.py` `scale_code`, and `python/scale_snap_vectors.py` proves this
// block agrees with it on 20,286 values per format before it writes a single vector line.
//
// THE RULE. A scale code c means the scale `S(c) = N << sh` with `N = 2^M + m` and `sh = e + SH0 - p_exp`. The
// encoder asks for the code whose `6 S` is closest to `amax`:
//
//     nearest:  the code whose midpoint to its neighbour is above amax, and a tie takes the EVEN code
//     up:       the smallest code whose `6 S` is at or above amax, so the payload never clips
//
// `nearest` is the forward rule and `up` is the backward rule of ADR-032, so the caller picks with `up` at run
// time, which is the standing rule that the user picks the mode and not the file.
//
// HOW IT FINDS THE CODE WITHOUT A DIVIDER OR A 255 ENTRY COMPARISON. The thresholds `6 N 2^sh` form a ladder in
// which every step doubles once every `2^M` rungs, so ONE octave of `amax` covers exactly one exponent step and
// only the `2^M` rungs inside it have to be compared. The block therefore:
//
//   1. finds the top set bit of amax, `b`, which is the octave,
//   2. normalises amax into an eleven bit window `fw = amax >> (b-10)` and keeps a sticky bit,
//   3. tests `fw` against 1536 to decide which side of the ladder the octave is on, and so the shift `sh`,
//   4. cuts a ten bit window `win = amax >> (sh-2)`, two bits of room below the point so that every boundary of
//      the ladder lands on an integer,
//   5. counts how many of the `2^M` boundaries the value has passed, which is the mantissa of the code,
//   6. puts the exponent beside it and saturates.
//
// WHY THREE STAGES. Combinational this measured 19.095 ns over 17 levels, which does not meet an eight nanosecond
// clock. The chain is the octave, then the window, then the rungs, and a register between each pair cuts it into
// three pieces of about five levels. The encoder pass has sixteen clocks per block to spare, so three clocks of
// latency cost nothing at the system level.
//
// COST, measured out of context on xc7z020clg400-1 with -max_dsp 0: see docs/rtl-plan.md section 5.11.
`timescale 1ns/1ps

module scale_snap
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2    // the scale format of the layer
)(
    input  logic                    clk,
    input  logic                    in_valid,   // 1 when amax and up carry a block
    // THE LAYER POINT IS A PORT AND NOT A PARAMETER, since 2026-12-04. The engine holds it in a register at 0x20 and
    // hands the same value to the lanes, so a constant here would let the encoder and the multiplier disagree about
    // which point the numbers are at. The parameter was a constant and the encoder could not be wired into a run.
    input  logic signed [8:0]       p_exp,      // the raw exponent sum of the layer point
    input  logic [ACC_W-1:0]        amax,       // the largest magnitude of the block, unsigned
    input  logic                    up,         // 0 = nearest to amax/6, 1 = at or above amax/6
    output scale_t                  code,       // the 8 bit scale code, 255 is never produced
    output logic                    out_valid   // 1 three clocks after in_valid
);

    localparam int unsigned M    = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int unsigned NCOD = 1 << M;                  // 4 or 8 rungs inside one exponent step
    localparam int signed  SH0   = (FMT == SCALE_UE6M2) ? 35 : 20;   // off - bias - M
    localparam int signed  G     = (FMT == SCALE_UE6M2) ? 4 : 5;     // floor(log2(6 * 2^M))

    // ================================================================== stage one: the octave of amax
    // A balanced tree, not a chain. The chain over forty eight bits was fifteen levels deep on its own.
    logic [2:0]  gor;                       // gor[i] is one when the sixteen bits of group i are not all zero
    logic [2:0]  gsel;                      // the highest non zero group, named gsel because g3 is a rung below
    logic [15:0] gwin;
    logic [7:0]  w8;
    logic [3:0]  w4;
    logic [1:0]  w2;
    logic [3:0]  o8, o4, o2, o1;            // four bits each, because eight does not fit in three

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

    // ---------------------------------------------------------------- the register after stage one
    logic        [ACC_W-1:0] r_amax;
    logic        [5:0]       r_b;
    logic signed [8:0]       r_pe, r_pe2;
    (* shreg_extract = "no" *) logic signed [8:0] r_pe3;
    logic                    r_up, r_v1;
    logic                    r_z1, r_z2;    // an all zero block, carried down the pipeline beside its own value

    always_ff @(posedge clk) begin
        r_amax <= amax;
        r_b    <= b;
        r_pe   <= p_exp;
        r_up   <= up;
        r_v1   <= in_valid;
        r_z1   <= (amax == '0);
    end

    // ================================================================== stage two: the window with two room bits
    // `fw` is the mantissa of amax in eleven bits. The test against 1536 asks whether the octave sits on the upper
    // side of the ladder, which decides the shift `sh`. Then `win = amax >> (sh - 2)` puts the value in the window
    // where every boundary of the ladder is an integer.
    // The size cast comes FIRST. `signed'(b)` is a six bit signed value, so every b above thirty one is negative
    // and the shift went onto the shift-up path for half the range; the gate caught it on 24,188 lines.
    logic signed [6:0] b7, sft10;
    assign b7    = 7'(r_b);
    assign sft10 = b7 - 7'sd10;

    logic [10:0] fw;
    logic        fst, fhi;
    // `high` is always zero here: the shift is the position of amax's own top bit, so the top bit of the window is
    // bit ten by construction. The testbench checks it.
    norm_window u_win (.x(r_amax), .sft(sft10), .pre_left(1'b0), .pre_d(6'd0), .pre_dl(6'd0), .pre_big(1'b0),
                       .win(fw), .sticky(fst), .high(fhi));

    logic fb;
    assign fb = (fw >= 11'd1536);                            // the step range bottom on the upper side

    logic signed [6:0] sh;                                   // the shift of the chosen scale
    assign sh = b7 - 7'(G) - (fb ? 7'sd0 : 7'sd1);

    // t = sh - b + 8, a constant once the format and the side are known: 4 or 3 for UE6M2, 3 or 2 for UE5M3.
    logic [2:0] t;
    assign t = 3'((8 - G) - (fb ? 0 : 1));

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

    // ---------------------------------------------------------------- the register after stage two
    logic [9:0]       r_win;
    logic             r_stw, r_up2, r_v2;
    logic signed [6:0] r_sh;

    always_ff @(posedge clk) begin
        r_win  <= win;
        r_stw  <= stw;
        r_sh   <= sh;
        r_pe2  <= r_pe;
        r_up2  <= r_up;
        r_v2   <= r_v1;
        r_z2   <= r_z1;
    end

    // ================================================================== stage three: the rungs and the code
    // The mantissa is the number of boundaries the value has passed. `nearest` compares against the midpoints
    // 12 (2N+1); `up` compares against the thresholds 24 N. An odd rung counts a tie, because a tie between an
    // odd code and an even one takes the even code, which is the upper one.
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
    assign g0 = r_up2 ? ((r_win > T0) | ((r_win == T0) & r_stw)) : ((r_win > M0) | ((r_win == M0) & (r_stw | 1'b0)));
    assign g1 = r_up2 ? ((r_win > T1) | ((r_win == T1) & r_stw)) : ((r_win > M1) | ((r_win == M1) & (r_stw | 1'b1)));
    assign g2 = r_up2 ? ((r_win > T2) | ((r_win == T2) & r_stw)) : ((r_win > M2) | ((r_win == M2) & (r_stw | 1'b0)));
    assign g3 = r_up2 ? ((r_win > T3) | ((r_win == T3) & r_stw)) : ((r_win > M3) | ((r_win == M3) & (r_stw | 1'b1)));
    assign g4 = r_up2 ? ((r_win > T4) | ((r_win == T4) & r_stw)) : ((r_win > M4) | ((r_win == M4) & (r_stw | 1'b0)));
    assign g5 = r_up2 ? ((r_win > T5) | ((r_win == T5) & r_stw)) : ((r_win > M5) | ((r_win == M5) & (r_stw | 1'b1)));
    assign g6 = r_up2 ? ((r_win > T6) | ((r_win == T6) & r_stw)) : ((r_win > M6) | ((r_win == M6) & (r_stw | 1'b0)));
    assign g7 = r_up2 ? ((r_win > T7) | ((r_win == T7) & r_stw)) : ((r_win > M7) | ((r_win == M7) & (r_stw | 1'b1)));

    logic [3:0] cnt4, cnt8;
    assign cnt4 = 4'(g0) + 4'(g1) + 4'(g2) + 4'(g3);
    assign cnt8 = cnt4 + 4'(g4) + 4'(g5) + 4'(g6) + 4'(g7);

    logic [3:0] cnt;                                        // 0 to NCOD inclusive
    assign cnt = (NCOD == 8) ? cnt8 : cnt4;

    // ---------------------------------------------------------------- register after the rungs
    // The rung count no longer shares a clock with the exponent add, shift and
    // clamp. That last clock was the worst path at LANES=32: 9.013 ns from
    // r_win_reg[2] to scale_q_reg[0]. The encoder waits on snap_valid, so the
    // extra clock costs nothing at the system level.
    logic [2:0]        r_man;
    logic              r_carry;
    (* shreg_extract = "no" *) logic r_v3, r_z3;
    logic signed [6:0] r_sh3;
    logic              carry_w;
    logic [2:0]        man_w;
    assign carry_w = (cnt == 4'(NCOD));
    assign man_w   = carry_w ? 3'd0 : 3'(cnt);

    always_ff @(posedge clk) begin
        r_man   <= man_w;
        r_carry <= carry_w;
        r_sh3   <= r_sh;
        r_pe3   <= r_pe2;
        r_v3    <= r_v2;
        r_z3    <= r_z2;
    end

    assign out_valid = r_v3;

    logic        carry;
    logic [2:0]  man;                                       // the mantissa field of the code
    assign carry = r_carry;
    assign man   = r_man;

    logic signed [10:0] e;                                  // the exponent field before saturation
    assign e = 11'(r_sh3) - 11'(SH0) + 11'(r_pe3) + 11'(carry);

    // The code is the exponent field above the mantissa, `code = e * 2^M + man`. An exponent field of zero is a
    // legal field, so only a field BELOW zero saturates at zero; anything past 254 saturates at 254. Code 255 is
    // the NaN code and this block never produces it, because the scale of a real block is never a NaN.
    // A BLOCK OF ZEROS TAKES CODE ZERO, WHATEVER THE POINT IS. The eleven bits of `fw` are zero and every rung test
    // fails, so the ladder says "rung zero", but the exponent field still carried p_exp and the code came out at
    // `p_exp - 40` steps instead of zero. At the point the vectors were made at, that difference is invisible: the
    // field was zero there and the saturation hid the fault. At any point above it the same block returned a code
    // sixteen steps up. Measured on the encoder bench, block 41: code 0x10 where the model says 0x00.
    // It matters because `layer_point` SKIPS blocks whose code is zero, so a dead block with a live code drags the
    // point of the whole layer with it.
    logic [14:0] raw;
    assign raw = r_z3 ? 15'd0 : ((e < 11'sd0) ? 15'd0 : (15'(e) << M) + 15'(man));

    always_comb begin
        if (raw > 15'd254) code = 8'd254;
        else               code = 8'(raw);
    end

endmodule
