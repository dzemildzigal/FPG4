// payload_quant.sv
//
// One building block: ONE value and the scale code of its block go in, and the 4 bit payload code comes out, two
// clocks later. No multiplier, no division.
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
    parameter bit                STOCH = 1'b0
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
    // THE MAGNITUDE ARRIVES ALREADY COMPUTED, AND THAT IS LEVER SIX. This block used to take the signed value and run
    // `mag48` on it, a forty eight bit conditional negate: eleven CARRY4 cells in one column. On the routed build 67
    // checkpoint that chain plus the LUT and net in front of it carried 2.1 ns of the 9.149 ns path from the encoder's
    // select register to `r_win`, which was the worst path in the design at +0.663 ns. The magnitude now comes from the
    // collector, which is one register earlier, so it costs no clock and no wait anywhere.
    input  logic        [ACC_W-1:0] mag,        // |value| at the point of its layer, unsigned
    input  logic                    sign,       // the sign of the same value, bit 47 of it
    input  scale_t                  code,       // the 8 bit scale code of its block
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
    // THERE IS NO MAGNITUDE CIRCUIT HERE ANY MORE, and the line that was here is why this block got faster. `mag` is a
    // port, `sign` is a port, and the only arithmetic left in stage one is the barrel shift.
    logic [10:0] win;
    logic        sticky, high;
    norm_window u_win (.x(mag), .sft(sft), .win(win), .sticky(sticky), .high(high));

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

    // ---------------------------------------------------------------- the register between the two stages
    logic [10:0] r_win;
    logic        r_sticky, r_high;
    scale_t      r_code;
    logic        r_sign, r_valid;
    logic [15:0] r_frac, r_draw;
    logic        r_nz;

    always_ff @(posedge clk) begin
        if (in_valid) begin
            r_win    <= win;
            r_sticky <= sticky;
            r_high   <= high;
            r_code   <= code;
            r_sign   <= sign;
            r_frac   <= frac16_w;
            r_nz     <= frac_nz_w;
            r_draw   <= draw;
            r_valid  <= 1'b1;
        end
        else r_valid <= 1'b0;
    end

    // `out_valid` IS DRIVEN BY THE THIRD STAGE, WHICH E1 ADDS AT THE BOTTOM OF THIS FILE. When E1 is off the
    // output valid is `r_valid`, the second stage's own flag.

    // ---------------------------------------------------------------- stage two: the seven midpoints, in N units
    // N = 2^M + m, and every midpoint is N times a small integer, so they are shifts and two term adds.
    logic [9:0] n;
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: n = 10'd4 + 10'(r_code[1:0]);
            SCALE_UE5M3: n = 10'd8 + 10'(r_code[2:0]);
        endcase
    end

    logic [9:0] b1, b3, b5, b7, b10, b14, b20, b24;
    assign b1  = n;                 // the midpoint between code 0 and code 1
    assign b5  = (n << 2) + n;
    assign b3  = (n << 1) + n;      // the midpoint between code 1 and code 2
    assign b7  = (n << 3) - n;      // the midpoint between code 3 and code 4
    assign b10 = (n << 3) + (n << 1);
    assign b14 = (n << 4) - (n << 1);
    assign b20 = (n << 4) + (n << 2);
    assign b24 = (n << 4) + (n << 3);   // the clip point, six scale units

    // ---------------------------------------------------------------- how many midpoints the value passed
    // A midpoint counts as passed when the value is strictly above it, or exactly on it with `sticky` set. That
    // is the tie rule: a tie keeps the lower code.
    logic [6:0] ge;
    assign ge[0] = (r_win > b1)  | ((r_win == b1)  & r_sticky);
    assign ge[1] = (r_win > b3)  | ((r_win == b3)  & r_sticky);
    assign ge[2] = (r_win > b5)  | ((r_win == b5)  & r_sticky);
    assign ge[3] = (r_win > b7)  | ((r_win == b7)  & r_sticky);
    assign ge[4] = (r_win > b10) | ((r_win == b10) & r_sticky);
    assign ge[5] = (r_win > b14) | ((r_win == b14) & r_sticky);
    assign ge[6] = (r_win > b20) | ((r_win == b20) & r_sticky);

    // The clip flag is the point above six scale units. `high` means the value is far above the window.
    logic clp;
    assign clp = r_high | (r_win > b24) | ((r_win == b24) & r_sticky);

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
    logic [6:0] ge_q;
    logic       clp_q, sign_q, nan_q, v2;

    // A NaN block adds nothing to the accumulator, so it carries no payload either. The lane ignores it.
    logic isnan;
    assign isnan = (r_code == SCALE_NAN);

    always_ff @(posedge clk) begin
        if (r_valid) begin
            ge_q   <= ge;
            clp_q  <= clp;
            sign_q <= r_sign;
            nan_q  <= isnan;
            v2     <= 1'b1;
        end else begin
            v2 <= 1'b0;
        end
    end


    // ---------------------------------------------------------------- the count, now from registered compares
    logic [2:0] cnt;
    assign cnt = 3'(ge_q[0]) + 3'(ge_q[1]) + 3'(ge_q[2]) + 3'(ge_q[3])
               + 3'(ge_q[4]) + 3'(ge_q[5]) + 3'(ge_q[6]);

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
    logic        en_sr_q;

    always_ff @(posedge clk) begin
        if (r_valid) begin
            r_win_q <= r_win;
            n_q     <= n;
            draw_q  <= r_draw;
            frac_q  <= r_frac;
            nz_q    <= r_nz;
            en_sr_q <= en_sr;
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

    // THE GRID POINT OF `lo`, and the span above it, both by a case on that index. Code seven has no neighbour,
    // which is the clip point, so the span is zero there and no draw can move it.
    logic [10:0] g_lo, span;
    always_comb begin
        unique case (lov)
            3'd0:    begin g_lo = 11'd0;                          span = 11'(n_q) << 1; end
            3'd1:    begin g_lo = 11'(n_q) << 1;                  span = 11'(n_q) << 1; end
            3'd2:    begin g_lo = 11'(n_q) << 2;                  span = 11'(n_q) << 1; end
            3'd3:    begin g_lo = (11'(n_q) << 1) + (11'(n_q) << 2); span = 11'(n_q) << 1; end  // 6n
            3'd4:    begin g_lo = 11'(n_q) << 3;                  span = 11'(n_q) << 2; end        // 8n
            3'd5:    begin g_lo = (11'(n_q) << 2) + (11'(n_q) << 3); span = 11'(n_q) << 2; end  // 12n
            3'd6:    begin g_lo = 11'(n_q) << 4;                  span = 11'(n_q) << 3; end        // 16n
            default: begin g_lo = (11'(n_q) << 3) + (11'(n_q) << 4); span = 11'd0;          end  // 24n, no neighbour
        endcase
    end

    // PIPELINE CUTS FOR THE STOCHASTIC PATH. The grid selection, the small multiply and the compare were one path
    // of 14.7 ns in the full synthesis. The multiply is only draw * n (n = 4..7 for UE6M2) followed by a shift by j,
    // because every span is n << j. Register the grid selection, then the small product and threshold, then compare.
    logic [10:0] rem_q;
    logic [3:0]  n4_q;
    logic [2:0]  lov_q, cnt_q;
    logic [15:0] draw_q2, frac_q2;
    logic        nz_q2, span_nz_q, en_sr_q2, clp_q2, sign_q2, nan_q2, v3;
    always_ff @(posedge clk) begin
        if (v2) begin
            rem_q     <= r_win_q - g_lo;
            n4_q      <= n_q[3:0];
            span_nz_q <= (span != 11'd0);
            lov_q     <= lov;
            cnt_q     <= cnt;
            draw_q2   <= draw_q;
            frac_q2   <= frac_q;
            nz_q2     <= nz_q;
            en_sr_q2  <= en_sr_q;
            clp_q2    <= clp_q;
            sign_q2   <= sign_q;
            nan_q2    <= nan_q;
            v3        <= 1'b1;
        end else begin
            v3        <= 1'b0;
        end
    end

    logic [19:0] lhs_q;
    logic [26:0] thr_q;
    logic [2:0]  lov_q2, cnt_q2;
    logic [1:0]  j_q2;
    logic        nz_q3, span_nz_q2, en_sr_q3, clp_q3, sign_q3, nan_q3, v4;
    always_ff @(posedge clk) begin
        if (v3) begin
            lhs_q       <= 20'(draw_q2) * 20'(n4_q);
            thr_q       <= ({16'd0, rem_q} << 16) + {11'd0, frac_q2};
            lov_q2      <= lov_q;
            cnt_q2      <= cnt_q;
            j_q2        <= (lov_q <= 3'd3) ? 2'd1 : ((lov_q <= 3'd5) ? 2'd2 : 2'd3);
            nz_q3       <= nz_q2;
            span_nz_q2  <= span_nz_q;
            en_sr_q3    <= en_sr_q2;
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
    assign up  = span_nz_q2 && ((27'(lhs_shift) < thr_q) || ((27'(lhs_shift) == thr_q) && nz_q3));
    assign idx = up ? 3'(lov_q2 + 3'd1) : lov_q2;

    // ---------------------------------------------------------------- the answers, from the same clock
    assign nan   = nan_q3;
    assign clip  = ~nan_q3 & clp_q3;
    // WITH STOCHASTIC ROUNDING OFF THE ANSWER IS THE COUNT, bit for bit what this block did before. With it on the
    // answer is the count or one above it, and a clipped value is code seven either way.
    logic [2:0] code_sel;
    assign code_sel = (STOCH && en_sr_q3) ? idx : cnt_q2;
    assign p     = nan_q3 ? payload_t'(4'd0)
                 : {sign_q3, clp_q3 ? 3'd7 : code_sel};
    assign out_valid = v4;

endmodule
