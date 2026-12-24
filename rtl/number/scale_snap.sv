// scale_snap.sv
//
// One building block: the largest magnitude of a block goes in, and the 8 bit scale code of that block comes out
// eight clocks later. The input has its own register, the normaliser is pipelined after its first shift stage,
// the side test and window select have their own register stage, and the exponent sum and final code each have
// their own register. No clock holds the full shifter, the rung count, and the code arithmetic. No multiplier,
// no division.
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
    output logic                    out_valid   // 1 eight clocks after in_valid
);

    localparam int unsigned M    = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int unsigned NCOD = 1 << M;                  // 4 or 8 rungs inside one exponent step
    localparam int signed  SH0   = (FMT == SCALE_UE6M2) ? 35 : 20;   // off - bias - M
    localparam int signed  G     = (FMT == SCALE_UE6M2) ? 4 : 5;     // floor(log2(6 * 2^M))

    // Four-bit highest set bit inside one twelve-bit chunk (0..11), two LUT levels from bits.
    function automatic logic [3:0] pos12(input logic [11:0] v);
        logic [2:0]  nz;
        logic [2:0]  bp1, bp0;
        logic [3:0]  nib;
        logic [1:0]  idx;
        logic        sel1, sel0;
        for (int j = 0; j < 3; j++) begin
            nib = v[4*j +: 4];
            nz[j]  = |nib;
            bp1[j] = nib[3] | nib[2];
            bp0[j] = nib[3] | (~nib[2] & nib[1]);
        end
        idx[1] = nz[2];
        idx[0] = ~nz[2] & nz[1];
        sel1 = nz[2] ? bp1[2] : (nz[1] ? bp1[1] : bp1[0]);
        sel0 = nz[2] ? bp0[2] : (nz[1] ? bp0[1] : bp0[0]);
        pos12 = {idx[1], idx[0], sel1, sel0};
    endfunction

    // ================================================================== stage zero: input register
    // The encoder shares its amax input with an external source through a mux. Register the
    // input here so that mux and the octave tree sit in different clocks.
    // The chunk position bits are also precomputed here (two LUT levels from amax), leaving
    // only the four-chunk merge in stage one.
    logic [ACC_W-1:0]  r_amax0;
    logic signed [8:0] r_pe0;
    logic              r_up0, r_v0;
    logic [3:0]        r_cpos [0:3];
    logic [3:0]        r_cnz;
    logic [11:0]       ch0, ch1, ch2, ch3;
    logic [3:0]        cp0, cp1, cp2, cp3;
    assign ch0 = amax[11:0];
    assign ch1 = amax[23:12];
    assign ch2 = amax[35:24];
    assign ch3 = amax[47:36];
    assign cp0 = pos12(ch0);
    assign cp1 = pos12(ch1);
    assign cp2 = pos12(ch2);
    assign cp3 = pos12(ch3);

    always_ff @(posedge clk) begin
        r_amax0 <= amax;
        r_pe0   <= p_exp;
        r_up0   <= up;
        r_v0    <= in_valid;
        r_cpos[0] <= cp0;
        r_cpos[1] <= cp1;
        r_cpos[2] <= cp2;
        r_cpos[3] <= cp3;
        r_cnz[0] <= |ch0;
        r_cnz[1] <= |ch1;
        r_cnz[2] <= |ch2;
        r_cnz[3] <= |ch3;
    end

    // ================================================================== stage one: the octave of amax
    // Merge the four twelve-bit chunk positions.
    logic [1:0]  ci;
    logic [3:0]  cpos_sel;
    logic [5:0]  cbase;
    logic [5:0]  b;
    assign ci[1] = r_cnz[3] | r_cnz[2];
    assign ci[0] = r_cnz[3] | (~r_cnz[2] & r_cnz[1]);
    always_comb begin
        case (ci)
            2'd0: begin cpos_sel = r_cpos[0]; cbase = 6'd0;  end
            2'd1: begin cpos_sel = r_cpos[1]; cbase = 6'd12; end
            2'd2: begin cpos_sel = r_cpos[2]; cbase = 6'd24; end
            default: begin cpos_sel = r_cpos[3]; cbase = 6'd36; end
        endcase
    end
    assign b = cbase + {2'b00, cpos_sel};

    // ---------------------------------------------------------------- the register after stage one
    logic        [ACC_W-1:0] r_amax;
    logic        [5:0]       r_b;
    logic signed [8:0]       r_pe, r_pe2;
    (* shreg_extract = "no" *) logic signed [8:0] r_pe3;
    logic                    r_up, r_v1;
    logic                    r_z1, r_z2;   // an all zero block, carried down the pipeline beside its own value

    always_ff @(posedge clk) begin
        r_amax <= r_amax0;
        r_b    <= b;
        r_pe   <= r_pe0;
        r_up   <= r_up0;
        r_v1   <= r_v0;
        r_z1   <= (r_amax0 == '0);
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
    norm_window #(.PIPE(1'b1), .SAT(1'b0)) u_win (
        .clk(clk), .x(r_amax), .sft(sft10), .pre_left(1'b0), .pre_d(6'd0), .pre_dl(6'd0), .pre_big(1'b0),
        .win(fw), .sticky(fst), .high(fhi));

    // ---------------------------------------------------------------- pipeline delay and stage two A register
    // norm_window PIPE=1 registers its first shift stage and presents fw/fst one clock after r_amax/r_b.
    // Delay the block metadata by that same clock, then register fw/fst before the side compare.
    logic [5:0]        m_b;
    logic signed [8:0] m_pe;
    logic              m_up, m_v, m_z;
    logic [10:0]       r_fw;
    logic              r_fst, r_up2a, r_v2a, r_z2a;
    logic [5:0]        r_b2a;
    logic signed [8:0] r_pe2a;

    always_ff @(posedge clk) begin
        m_b  <= r_b;
        m_pe <= r_pe;
        m_up <= r_up;
        m_v  <= r_v1;
        m_z  <= r_z1;
    end
    always_ff @(posedge clk) begin
        r_fw   <= fw;
        r_fst  <= fst;
        r_b2a  <= m_b;
        r_pe2a <= m_pe;
        r_up2a <= m_up;
        r_v2a  <= m_v;
        r_z2a  <= m_z;
    end

    logic signed [6:0] b7b;
    assign b7b = 7'(r_b2a);

    logic fb;
    assign fb = (r_fw >= 11'd1536);                          // the step range bottom on the upper side

    logic signed [6:0] sh;                                   // the shift of the chosen scale
    assign sh = b7b - 7'(G) - (fb ? 7'sd0 : 7'sd1);

    // t = sh - b + 8, a constant once the format and the side are known: 4 or 3 for UE6M2, 3 or 2 for UE5M3.
    logic [2:0] t;
    assign t = 3'((8 - G) - (fb ? 0 : 1));

    logic [9:0] win;
    logic       low, stw;
    always_comb begin
        case (t)
            3'd2: begin win = 10'(r_fw >> 2); low = |r_fw[1:0]; end
            3'd3: begin win = 10'(r_fw >> 3); low = |r_fw[2:0]; end
            default: begin win = 10'(r_fw >> 4); low = |r_fw[3:0]; end
        endcase
    end
    assign stw = r_fst | low;

    // ---------------------------------------------------------------- the register after stage two B
    logic [9:0]       r_win;
    logic             r_stw, r_up2, r_v2;
    logic signed [6:0] r_sh;

    always_ff @(posedge clk) begin
        r_win  <= win;
        r_stw  <= stw;
        r_sh   <= sh;
        r_pe2  <= r_pe2a;
        r_up2  <= r_up2a;
        r_v2   <= r_v2a;
        r_z2   <= r_z2a;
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
        r_sh3   <= r_sh + (carry_w ? 7'sd1 : 7'sd0);
        r_pe3   <= r_pe2;
        r_v3    <= r_v2;
        r_z3    <= r_z2;
    end

    // ---------------------------------------------------------------- stage four: exponent sum
    // The exponent sum and the final code arithmetic each have their own register. The old path
    // ran from r_pe3 through two adders, the clamp and the encoder input mux in one clock.
    logic signed [10:0] e;
    assign e = 11'(r_sh3) - 11'(SH0) + 11'(r_pe3);

    localparam int unsigned E_MAX  = (254 >> M);
    localparam int unsigned MAXMAN = (254 & (NCOD - 1));
    localparam int unsigned ELOW   = 8 - M;

    logic signed [10:0] r_e;
    logic [2:0]         r_man4;
    logic               r_z4, r_v4;
    logic               r_zero5, r_sat5;
    logic               e_neg, e_hi_nz, e_hi_eqmax, man_over, sat_w, zero_w;
    assign e_neg     = e[10];
    assign e_hi_nz   = |e[9:ELOW];
    assign e_hi_eqmax = !e_neg && !e_hi_nz && (&e[ELOW-1:0]);
    assign man_over  = (r_man > 3'(MAXMAN));
    assign zero_w    = r_z3 | e_neg;
    assign sat_w     = !e_neg && (e_hi_nz | (e_hi_eqmax && man_over));

    always_ff @(posedge clk) begin
        r_e    <= e;
        r_man4 <= r_man;
        r_z4   <= r_z3;
        r_v4   <= r_v3;
        r_zero5 <= zero_w;
        r_sat5  <= sat_w;
    end

    logic        carry;
    logic [2:0]  man;                                       // the mantissa field of the code
    assign carry = r_carry;
    assign man   = r_man;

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
    logic [7:0] cand8;
    assign cand8 = {r_e[ELOW-1:0], r_man4[M-1:0]};

    logic [7:0] code_w;
    always_comb begin
        if (r_zero5)      code_w = 8'd0;
        else if (r_sat5)  code_w = 8'd254;
        else              code_w = cand8;
    end

    // ---------------------------------------------------------------- stage five: the code register
    logic [7:0] r_code;
    logic       r_v5;
    always_ff @(posedge clk) begin
        r_code <= code_w;
        r_v5   <= r_v4;
    end
    assign out_valid = r_v5;
    always_comb code = scale_t'(r_code);

endmodule
