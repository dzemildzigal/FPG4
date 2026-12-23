// payload_quant.sv
//
// One building block: ONE value and the scale code of its block go in, and the 4 bit payload code comes out,
// six clocks later. No multiplier, no division.
//
// WHY TWO STAGES. Combinational it measured 12.315 ns over 23 levels, which does not meet an eight nanosecond
// clock. The chain is the shift, the comparisons and the count, and one register between the window and the
// comparisons cuts it in two. The cost is eleven flip flops. The encoder pass has sixteen clocks per block
// to spare, so the extra clock costs nothing at the system level.
//
// WHERE IT SITS. This is the quantizer of spec 4.4 step 7. A block of sixteen values becomes one 8 bit scale
// code and sixteen 4 bit payload codes, and this block does one element of that. Sixteen of them quantize a
// whole block in one clock.
//
// THE RULE, exactly. Let `S` be the scale in accumulator units, `S = N << sh` with `N = 2^M + m` and
// `sh = e + off - bias - M - p_exp`. The payload grid is the eight magnitudes h/2 for h in {0,1,2,3,4,6,8,12},
// and each of them means the value (h/2) * S. The nearest one to |v| wins, and a tie goes to the LOWER code.
// `python/fixp.py` computes the same rule in integers and `python/payload_quant_vectors.py` computes it in exact
// fractions. The fractions are the reference of this block.
//
// WHY THERE IS A SHIFTER AND NO DIVIDER. Dividing |v| by S needs a divider. Instead the normaliser produces a
// window `w` with TWO bits of room below the point,
//
//     w = |v| >> (sh - 2)      sticky = "bits exist below the two room bits"      high = "it does not fit"
//
// and then the two bits of room turn every boundary of the rule into an integer. With `w` in those units a value
// `(h_lo + h_hi) / 4` of one scale unit lands exactly on `(h_lo + h_hi) * N`, so the SEVEN midpoints between the
// eight grid points are the integers N * {1, 3, 5, 7, 10, 14, 20}, and the clip point is 24 N.
//
// WHY THAT IS THE WHOLE ANSWER. The payload code is "how many of the seven midpoints the value has passed",
// because the codes are in the same order as the grid points. So seven comparators, a count, and nothing else:
// no multiplexer selects a midpoint, there is no priority chain, and there is no answer table. The count IS the
// magnitude code.
//
// THE ONE AMBIGUOUS CASE. A value exactly on a midpoint must round DOWN to the lower code. The window is
// truncated, so a value just above a midpoint and a value exactly on it can look the same. `sticky` separates
// them: at a midpoint, a value counts as passed only when `sticky` is set, which means there are bits below the
// window and the true value is above the midpoint.
//
// COST, measured out of context on xc7z020clg400-1 with -max_dsp 0: see docs/rtl-plan.md section 5.11.
`timescale 1ns/1ps

module payload_quant
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,   // the scale format of the layer
    // STOCHASTIC ROUNDING IS A BUILD PARAMETER, NOT A PORT, and that is a hardware decision. The rule needs a
    // sixteen by seven multiply in every quantiser, about two hundred LUT6 each, so an inference build that never
    // trains must not pay for it. The training build sets STOCH = 1 and every quantiser carries the multiply.
    parameter bit                STOCH = 1'b0,
    // When SHARE_THR is 1 the eight threshold values arrive on `thr_pack`. One encoder has sixteen
    // quantisers with the same block scale, so the encoder computes and registers those thresholds once.
    parameter bit                SHARE_THR = 1'b0,
    parameter bit                PRE_CTL = 1'b0,
    parameter int unsigned       WW = (FMT == SCALE_UE6M2) ? 8 : 9,
    // SHARE_THR carries three consecutive block threshold packs: stage zero for the first compare,
    // stage one for the second compare, and stage two for the third compare. One block has one copy
    // of each pack for all sixteen values.
    parameter int unsigned       THRW = (SHARE_THR ? 3 : 1) * 8 * WW
)(
    input  logic                    clk,
    input  logic                    in_valid,   // 1 when v and code carry a value
    input  logic                    en_sr,      // 1 = use the draw (stochastic); 0 = nearest count
    // THE SHIFT AMOUNT ARRIVES ON A PORT AND IS NOT COMPUTED HERE, and it is ONE value for the whole block.
    //
    // The shift is `e + SH0 - p_exp`. `e` comes from the block's scale code and `p_exp` is the layer point, so the sum
    // is the same for every value in the block. Computing it inside this block meant every quantiser computed it, and
    // it is three carry chains in a row. `quant_shift` computes it once, the encoder registers it once, and the
    // quantisers share it. That split took the worst path in the design from 9.258 ns over 10 levels to two paths of
    // about four nanoseconds each. See docs/rtl-plan.md section 5.55.
    //
    // The point must still be the same point the lanes used, or the payload codes describe a different scale from the
    // one the multiplier used. That rule did not change: the encoder now carries it into `quant_shift`.
    input  logic signed [6:0]       sft,        // how far to shift the magnitude, from `quant_shift`
    input  logic                    nw_left,
    input  logic        [5:0]       nw_d,
    input  logic        [5:0]       nw_dl,
    input  logic                    nw_big,
    // THE MAGNITUDE ARRIVES ALREADY COMPUTED, AND THAT IS LEVER SIX. This block used to take the signed value and run
    // `mag48` on it, a forty eight bit conditional negate: eleven CARRY4 cells in one column. On the routed build 67
    // checkpoint that chain plus the LUT and net in front of it carried 2.1 ns of the 9.149 ns path from the encoder's
    // select register to `r_win`, which was the worst path in the design at +0.663 ns. The magnitude now comes from the
    // collector, which is one register earlier, so it costs no clock and no wait anywhere.
    input  logic        [ACC_W-1:0] mag,        // |value| at the point of its layer, unsigned
    input  logic                    sign,       // the sign of the same value, bit 47 of it
    input  scale_t                  code,       // the 8 bit scale code of its block
    input  logic [THRW-1:0]         thr_pack,   // stage 0..2 packs of {b24,b20,b14,b10,b7,b5,b3,b1}
    // THE DRAW ARRIVES, AND IT IS ONE PER QUANTISER.
    //
    // THE FRACTION IS COMPUTED HERE, NOT HANDED IN. `sft` is one value for the whole block but `mag` is not, so a
    // single shared shifter cannot produce it: sixteen values need sixteen shifts with a common shift amount. That is
    // why this block does its own arithmetic and the widest thing in it is one barrel shifter, pruned away when
    // STOCH is off.
    //
    // TWO PIECES, AND BOTH ARE NEEDED:
    //
    //     frac16 = (mag mod 2^sft) * 2^16 >> sft       the value of the bits below the shift, sixteen bits
    //     frac_nz = (mag mod 2^sft) * 2^16 mod 2^sft   whether anything lies below those sixteen
    //
    // The compare is then exact: `lhs` and `rem * 2^16 + frac16` are integers, so the answer is below, above, or
    // EQUAL, and equality turns on `frac_nz`. With the value alone the deep case (a remainder of 2^-56 of a window
    // unit) went the wrong way; with the flag alone the ordinary case went the wrong way, because the value can be
    // almost a whole unit.
    input  logic        [15:0]      draw,
    output payload_t                p,          // the 4 bit payload code, sign in bit 3
    output logic                    clip,       // 1 means the magnitude is above 6 scale units
    output logic                    nan,        // 1 means the scale code is the NaN code
    output logic                    out_valid   // 1 when p, clip and nan carry the answer
);

    // ---------------------------------------------------------------- stage one: the window
    // The threshold ceiling is 24*N: 168 for UE6M2 and 360 for UE5M3. An 8-bit window (9 bits for UE5M3)
    // already holds the largest threshold; a value above it saturates to all ones and compares above every
    // threshold. This keeps the normaliser and all seven comparators narrower than the old 11-bit form.
    logic [WW-1:0] win;
    logic          sticky, high;
    norm_window #(.WIN_W(WW), .PRE_CTL(PRE_CTL), .PIPE(2), .SAT(1'b1)) u_win (
        .clk(clk), .x(mag), .sft(sft), .pre_left(nw_left), .pre_d(nw_d), .pre_dl(nw_dl), .pre_big(nw_big),
        .win(win), .sticky(sticky), .high(high));

    // THE FRACTION IS A SMALL SHIFT OF A 64-BIT WORD, NOT A 128-BIT MASK. frac16 is the low sixteen bits of
    // (mag * 2^16) >> sft; frac_nz is true when any bit of mag below sft-16 is set. This is identical to the old
    // 128-bit mask formulation and saves the wide mask and shift logic.
    logic [63:0] frac_shift;
    logic [15:0] frac16_w;
    logic        frac_nz_w;
    always_comb begin
        frac16_w  = 16'd0;
        frac_nz_w = 1'b0;
        frac_shift = '0;
        if (sft > 7'sd0) begin
            frac_shift = ({16'd0, mag} << 16) >> 7'(sft);
            frac16_w   = frac_shift[15:0];
            if (7'(sft) > 7'd16) begin
                if (7'(sft) >= 7'd64) frac_nz_w = (mag != 48'd0);
                else                  frac_nz_w = ((48'(mag) << (7'd64 - 7'(sft))) != 48'd0);
            end
        end
    end

    // ---------------------------------------------------------------- metadata for the pipelined window
    // norm_window PIPE=2 registers two internal shift stages and presents its outputs two clocks
    // after the inputs. Delay the block metadata by those two clocks so the window and its
    // metadata meet at the stage-one register.
    scale_t       m1_code, m2_code;
    logic         m1_sign, m2_sign, m1_valid, m2_valid;
    logic [15:0]  m1_frac, m1_draw, m2_frac, m2_draw;
    logic         m1_nz, m2_nz;

    always_ff @(posedge clk) begin
        m1_code  <= code;
        m1_sign  <= sign;
        m1_frac  <= frac16_w;
        m1_nz    <= frac_nz_w;
        m1_draw  <= draw;
        m1_valid <= in_valid;

        m2_code  <= m1_code;
        m2_sign  <= m1_sign;
        m2_frac  <= m1_frac;
        m2_nz    <= m1_nz;
        m2_draw  <= m1_draw;
        m2_valid <= m1_valid;
    end

    // ---------------------------------------------------------------- the register between the two stages
    logic [WW-1:0] r_win;
    logic        r_sticky;
    scale_t      r_code;
    logic        r_sign, r_valid;
    logic [15:0] r_frac, r_draw;
    logic        r_nz;

    always_ff @(posedge clk) begin
        if (m2_valid) begin
            r_win    <= win;
            r_sticky <= sticky;
            r_code   <= m2_code;
            r_sign   <= m2_sign;
            r_frac   <= m2_frac;
            r_nz     <= m2_nz;
            r_draw   <= m2_draw;
            r_valid  <= 1'b1;
        end
        else r_valid <= 1'b0;
    end

    // `out_valid` IS DRIVEN BY THE THIRD STAGE, WHICH E1 ADDS AT THE BOTTOM OF THIS FILE. When E1 is off the
    // output valid is `r_valid`, the second stage's own flag.

    // ---------------------------------------------------------------- stage two: the seven midpoints, in N units
    // N = 2^M + m, and every midpoint is N times a small integer, so they are shifts and two term adds.
    logic [3:0] n;
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: n = 4'd4 + {2'b00, r_code[1:0]};
            SCALE_UE5M3: n = 4'd8 + {1'b0, r_code[2:0]};
        endcase
    end

    // The clip point is the only nearest threshold the stochastic build still needs. With STOCH on, nearest
    // rounding is the same comparison with a draw of one half (0x8000), so the seven midpoint comparators and
    // their population count are only built for the STOCH=0 build.
    logic clp_w, d2_w, d1_w, d0_w;
    logic [WW-1:0] th2_w, th3_w;
    logic [WW-1:0] b7_s, b24_s;
    // pipelined binary-search state
    logic        d2_q, d1_q, d2_q2;
    logic [WW-1:0] win_q1, win_q2;
    logic        stk_q1, stk_q2;

    // The seven midpoint decisions form a thermometer code. A binary search finds the same
    // count in three comparisons instead of seven; its three decisions ARE the count bits.
    // The search is split across the three pipeline clocks so each clock holds one comparator.
    //
    // SHARE_THR=1: one encoder block supplies three delayed threshold packs. Every quantiser
    // reads the same pack at each compare clock and no quantiser stores its own copy.
    // SHARE_THR=0: every quantiser stores its own two-stage copy of the block thresholds.
    generate
        if (SHARE_THR) begin : g_thr_shared
            localparam int unsigned PB = 8 * WW;
            assign b7_s    = thr_pack[0*PB + 3*WW +: WW];
            assign b24_s   = thr_pack[0*PB + 7*WW +: WW];
            assign th2_w   = d2_q ? thr_pack[1*PB + 5*WW +: WW]
                                  : thr_pack[1*PB + 1*WW +: WW];
            always_comb begin
                unique case ({d2_q2, d1_q})
                    2'b00:   th3_w = thr_pack[2*PB + 0*WW +: WW];
                    2'b01:   th3_w = thr_pack[2*PB + 2*WW +: WW];
                    2'b10:   th3_w = thr_pack[2*PB + 4*WW +: WW];
                    default: th3_w = thr_pack[2*PB + 6*WW +: WW];
                endcase
            end
        end else begin : g_thr_local
            logic [WW-1:0] b1, b3, b5, b7, b10, b14, b20, b24;
            logic [WW-1:0] b3_q1, b14_q1;
            logic [WW-1:0] b1_q1, b5_q1, b10_q1, b20_q1;
            logic [WW-1:0] b1_q2, b5_q2, b10_q2, b20_q2;

            assign b1    = WW'(n);
            assign b3    = (WW'(n) << 1) + WW'(n);
            assign b5    = (WW'(n) << 2) + WW'(n);
            assign b7    = (WW'(n) << 3) - WW'(n);
            assign b10   = (WW'(n) << 3) + (WW'(n) << 1);
            assign b14   = (WW'(n) << 4) - (WW'(n) << 1);
            assign b20   = (WW'(n) << 4) + (WW'(n) << 2);
            assign b24   = (WW'(n) << 4) + (WW'(n) << 3);
            assign b7_s  = b7;
            assign b24_s = b24;

            always_ff @(posedge clk) begin
                b3_q1  <= b3;  b14_q1 <= b14;
                b1_q1  <= b1;  b5_q1  <= b5;  b10_q1 <= b10; b20_q1 <= b20;
                b1_q2  <= b1_q1; b5_q2 <= b5_q1; b10_q2 <= b10_q1; b20_q2 <= b20_q1;
            end
            assign th2_w = d2_q ? b14_q1 : b3_q1;
            always_comb begin
                unique case ({d2_q2, d1_q})
                    2'b00:   th3_w = b1_q2;
                    2'b01:   th3_w = b5_q2;
                    2'b10:   th3_w = b10_q2;
                    default: th3_w = b20_q2;
                endcase
            end
        end
    endgenerate

    assign clp_w = ({r_win, r_sticky} > {b24_s, 1'b0});
    generate
        if (STOCH) begin : g_near_stoch
            assign d2_w = 1'b0; assign d1_w = 1'b0; assign d0_w = 1'b0;
        end else begin : g_near
            // stage two: test the middle threshold b7
            assign d2_w = ({r_win, r_sticky} > {b7_s, 1'b0});
            // stage three: test b14 or b3 using the registered d2 bit
            assign d1_w  = ({win_q1, stk_q1} > {th2_w, 1'b0});
            // stage four: test b1, b5, b10 or b20 using the registered two decisions
            assign d0_w  = ({win_q2, stk_q2} > {th3_w, 1'b0});
        end
    endgenerate

    // ---------------------------------------------------------------- E1: THE COUNT GETS ITS OWN CLOCK
    //
    // WHAT WAS WRONG. The seven comparators and the population count of their results sat in one clock. The count is
    // three levels deep, and its bit two depends on nearly every comparator, so the path ended on payload bit 2 through
    // seven levels of count logic. Measured in the routed design of build ZZ: 0.290 ns of slack, the worst path in the
    // whole design, ending on `p_q_reg[5][2]`.
    //
    // WHY A REGISTER FIXES IT. The comparisons and the count answer different questions and neither needs the other in
    // the same clock. Registering the seven results, the clip flag, the sign and the NaN flag puts a clock between them
    // and takes three levels out of the path.
    //
    // WHAT IT COSTS. Eleven flip flops, and ONE CLOCK of latency inside the quantiser. That clock is free at the
    // system level: the encoder collects payloads by this block's own `out_valid` and its DONE state already waits
    // for all sixteen to come back. Block time goes from 20 clocks to 21, and the measured stall counter on silicon
    // reads zero over a whole pass, so this block is still not the limit.
    //
    // THE ENABLE IS `r_valid` AND NOT `in_valid`. `r_valid` is `in_valid` delayed by one clock, which is exactly the
    // clock the comparisons are valid on. Gating on `in_valid` would drop the last value of every block, because
    // `in_valid` falls one clock before the last set of comparisons is ready.
    logic       clp_q, sign_q, nan_q, v2;

    // A NaN block adds nothing to the accumulator, so it carries no payload either. The lane ignores it.
    logic isnan;
    assign isnan = (r_code == SCALE_NAN);

    always_ff @(posedge clk) begin
        if (r_valid) begin
            clp_q  <= clp_w;
            sign_q <= r_sign;
            nan_q  <= isnan;
            d2_q   <= d2_w;
            win_q1 <= r_win;
            stk_q1 <= r_sticky;
            v2     <= 1'b1;
        end else begin
            v2 <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- STOCHASTIC ROUNDING, spec 4.4 and ADR-034
    //
    // THE COUNT IS NOT THE LOWER GRID POINT, and the first version of this code assumed it was. `cnt` counts the
    // MIDPOINTS the value passed, which is the code nearest to it. The rule needs the grid point at or below it,
    // which is a different number: a value six tenths of a window unit above code zero has passed one midpoint and
    // sits below the NEXT grid point, so the nearest code is one and the lower grid point is still zero. Measured:
    // `v=6 code=1c` gave `rem` as a negative number that wrapped to 2046.
    //
    // SO THE GRID GETS ITS OWN SEVEN COMPARISONS. The grid points are 0, 2n, 4n, 6n, 8n, 12n, 16n and 24n, so the
    // count of those at or below the value IS the lower index, and `>=` and not `>` is the rule: a value exactly on a
    // grid point belongs to that point.
    //
    // THE RULE, exactly as `python/fixp.py` writes it and as the vectors of `python/payload_quant_vectors.py`
    // expect it:
    //
    //     up  when   draw * (grid[lo+1] - grid[lo])  <  (value - grid[lo]) * 2^16
    //
    // In this block every span is `n << j` with j in {1,2,3}: a shift of a shared value, and the multiply is sixteen
    // bits by seven.

    // The value and its low bits, registered once more so they line up with the grid comparisons.
    logic [10:0] r_win_q;
    logic [9:0]  n_q;
    logic [15:0] draw_q, frac_q;
    logic        nz_q;
    logic [15:0] draw_eff;
    assign draw_eff = (STOCH && !en_sr) ? 16'h8000 : r_draw;

    always_ff @(posedge clk) begin
        if (r_valid) begin
            r_win_q <= 11'(r_win);
            n_q     <= 10'(n);
            draw_q  <= draw_eff;
            frac_q  <= r_frac;
            nz_q    <= r_nz;
        end
    end

    logic [10:0] g1, g2, g3, g4, g5, g6;
    assign g1 = 11'(n_q) << 1;                      // 2n
    assign g2 = 11'(n_q) << 2;                      // 4n
    assign g3 = (11'(n_q) << 1) + (11'(n_q) << 2);  // 6n
    assign g4 = 11'(n_q) << 3;                      // 8n
    assign g5 = (11'(n_q) << 2) + (11'(n_q) << 3);  // 12n
    assign g6 = 11'(n_q) << 4;                      // 16n

    logic [5:0] gpass;
    assign gpass[0] = (r_win_q >= g1);
    assign gpass[1] = (r_win_q >= g2);
    assign gpass[2] = (r_win_q >= g3);
    assign gpass[3] = (r_win_q >= g4);
    assign gpass[4] = (r_win_q >= g5);
    assign gpass[5] = (r_win_q >= g6);

    logic [2:0] lov;
    assign lov = 3'(gpass[0]) + 3'(gpass[1]) + 3'(gpass[2])
               + 3'(gpass[3]) + 3'(gpass[4]) + 3'(gpass[5]);

    // THE GRID POINT OF `lo`. The span above it is always n << j, so the later stage applies the shift to the
    // small product draw*n; the six comparisons can never report lov = 7.
    logic [10:0] g_lo;
    logic [1:0]  j_span;
    always_comb begin
        unique case (lov)
            3'd0:    g_lo = 11'd0;
            3'd1:    g_lo = 11'(n_q) << 1;
            3'd2:    g_lo = 11'(n_q) << 2;
            3'd3:    g_lo = (11'(n_q) << 1) + (11'(n_q) << 2);
            3'd4:    g_lo = 11'(n_q) << 3;
            3'd5:    g_lo = (11'(n_q) << 2) + (11'(n_q) << 3);
            3'd6:    g_lo = 11'(n_q) << 4;
            default: g_lo = (11'(n_q) << 3) + (11'(n_q) << 4);
        endcase
        j_span = (lov <= 3'd3) ? 2'd1 : ((lov <= 3'd5) ? 2'd2 : 2'd3);
    end

    // PIPELINE CUTS FOR THE STOCHASTIC PATH. The grid selection, the small multiply and the compare were one path
    // of 14.7 ns in the full synthesis. The multiply is only draw * n (n = 4..7 for UE6M2) followed by a shift by j,
    // because every span is n << j. Register the grid selection, then the small product and threshold, then compare.
    logic [10:0] rem_q;
    logic [3:0]  n4_q;
    logic [2:0]  lov_q;
    logic [1:0]  j_q;
    logic [15:0] draw_q2, frac_q2;
    logic        nz_q2, clp_q2, sign_q2, nan_q2, v3;
    always_ff @(posedge clk) begin
        if (v2) begin
            rem_q     <= r_win_q - g_lo;
            n4_q      <= n_q[3:0];
            lov_q     <= lov;
            j_q       <= j_span;
            draw_q2   <= draw_q;
            frac_q2   <= frac_q;
            nz_q2     <= nz_q;
            clp_q2    <= clp_q;
            sign_q2   <= sign_q;
            nan_q2    <= nan_q;
            d1_q      <= d1_w;
            d2_q2     <= d2_q;
            win_q2    <= win_q1;
            stk_q2    <= stk_q1;
            v3        <= 1'b1;
        end else begin
            v3        <= 1'b0;
        end
    end

    logic [19:0] lhs_q;
    logic [26:0] thr_q;
    logic [2:0]  lov_q2, code_q2;
    logic [1:0]  j_q2;
    logic        nz_q3, clp_q3, sign_q3, nan_q3, v4;
    always_ff @(posedge clk) begin
        if (v3) begin
            lhs_q       <= 20'(draw_q2) * 20'(n4_q);
            thr_q       <= ({16'd0, rem_q} << 16) + {11'd0, frac_q2};
            lov_q2      <= lov_q;
            code_q2     <= {d2_q2, d1_q, d0_w};
            j_q2        <= j_q;
            nz_q3       <= nz_q2;
            clp_q3      <= clp_q2;
            sign_q3     <= sign_q2;
            nan_q3      <= nan_q2;
            v4          <= 1'b1;
        end else begin
            v4          <= 1'b0;
        end
    end

    logic [22:0] lhs_shift;
    logic up;
    logic [2:0] idx;
    assign lhs_shift = 23'(lhs_q) << j_q2;
    assign up  = (27'(lhs_shift) < thr_q) || ((27'(lhs_shift) == thr_q) && nz_q3);
    assign idx = up ? 3'(lov_q2 + 3'd1) : lov_q2;

    // ---------------------------------------------------------------- the answers, from the same clock
    assign nan   = nan_q3;
    assign clip  = ~nan_q3 & clp_q3;
    // WITH STOCHASTIC ROUNDING OFF THE ANSWER IS THE COUNT, bit for bit what this block did before. With it on the
    // answer is the count or one above it, and a clipped value is code seven either way.
    logic [2:0] code_sel;
    // Debug alias kept for the stochastic-rounding bench printout.
    logic [2:0] cnt;
    assign cnt = code_q2;
    generate
        if (STOCH) begin : g_code_stoch
            assign code_sel = idx;
        end else begin : g_code_near
            assign code_sel = code_q2;
        end
    endgenerate
    assign p     = nan_q3 ? payload_t'(4'd0)
                 : {sign_q3, clp_q3 ? 3'd7 : code_sel};
    assign out_valid = v4;

endmodule
