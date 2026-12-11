`timescale 1ns/1ps

// v_ema: the second moment, `v = b2 v + (1 - b2) g^2`, PER ELEMENT.
//
// WHY IT IS NOT `m_ema` WITH A SQUARE. The first moment keeps ONE exponent per sixteen rows and column, so one scalar
// shift serves a block. The second moment keeps AN EXPONENT PER ELEMENT, because a second moment spans as many decades
// as its gradients do and one exponent per block would lose the small ones. So there is no block maximum here: every
// element chooses its own larger term, its own unit exponent and its own shift.
//
// THE FOUR STEPS OF `fixp_train.v_ema`, in its own order:
//
//   1  the gradient is cut to its top 23 bits:  s = max(bit_length(|g|) - 23, 0), gn = shr_rn(|g|, s). Twenty three
//      bits is the width of a float32 mantissa, and it is what lets the square stay in an integer container.
//   2  the two terms:  t1 = B2_Q * vm  at  e1 = ve - 16,   and   t2 = B2C_Q * gn * gn  at  e2 = 2 (eg + s) - 16.
//      Squaring doubles the value AND the shift, which is why `s` moves the exponent by two.
//   3  the larger term picks the unit: `top` is that term's top-bit exponent, `ec = top - 60`, and the other term is
//      shifted onto the same unit. Without this the smaller term would vanish: `t1` can be 2^57 and `t2` 2^53 with
//      exponents tens apart.
//   4  NORMALISE: `bl = bit_length(S)`, `vm = shift_rn(S, 40 - bl)`, one halving if the rounding carried into bit forty,
//      and `ve = ec + bl - 40 + carry`. That is what makes the answer storable as forty bits and an exponent.
//
// THE FIXTURE AND THE WIDTHS IT DICTATES. `rtl/tb/vec_v_ema.txt` is the six `v_ema` calls of the SECOND step of
// `fixp_train.train_step` under L7d, recorded by `python/v_ema_vectors.py`. It measures `ve` from minus seventy six to
// nought, an output exponent down to minus seventy six, and a forty bit mantissa throughout, which is `V_BITS`.

module v_ema
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 16,      // values in a record
    // THE MANTISSA IS UNSIGNED, AND THE FIRST MOMENT'S IS NOT. `v_norm` returns a value in [2^39, 2^40), so the top bit
    // is always set: a signed forty bit port reads every second moment as a NEGATIVE number, and the product goes
    // negative with it. `m` is signed because it carries the sign of the gradient; `v` is a magnitude and has no sign.
    parameter int unsigned VW  = 40,      // the stored mantissa's width, UNSIGNED, `V_BITS`
    parameter int unsigned GW  = 48,      // the gradient's width, signed
    parameter int unsigned EW  = 11,      // the exponent's width, signed
    parameter int unsigned SW  = 64       // the wide sum's width, signed
)(
    input  logic                    clk,
    input  logic                    clr,

    input  logic                    vec_en,        // one record of N values
    input  logic signed [EW-1:0]    g_exp,         // the real exponent of the gradient: its point minus OFFSET
    input  logic        [VW-1:0]    vm[N],         // the stored mantissa of v, per element, unsigned
    input  logic signed [EW-1:0]    ve[N],         // the stored exponent of v, per element
    input  logic signed [GW-1:0]    g[N],

    // TWO CLOCKS AFTER `vec_en`
    output logic        [VW-1:0]    vm_out[N],
    output logic signed [EW-1:0]    ve_out[N],
    output logic                    valid
);

    // `fixp_train`'s constants: b2 and one minus b2 in units of 2^-16, and the mantissa the stored v keeps.
    localparam logic signed [16:0]  B2_Q   = 17'sd65470;     // past 32767, so seventeen bits and not sixteen
    localparam logic signed [15:0]  B2C_Q  = 16'sd66;
    localparam logic [6:0]          V_BITS = 7'd40;
    localparam logic signed [EW-1:0] NEG_E = -11'sd512;      // the exponent of a zero term, below every real one
    localparam logic signed [SW-1:0] V_ONE  = 64'sd1099511627776;   // 2^40, the mantissa's carry point

    // ---------------------------------------------------------------- steps one and two
    logic [GW-1:0]        ag[N];
    logic [6:0]           bl_ag[N], s_g[N];
    logic signed [SW-1:0] gn[N], t1[N], t2[N];
    logic signed [EW-1:0] e1[N], e2[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            ag[i]    = (g[i] < 0) ? GW'(-g[i]) : GW'(g[i]);
            bl_ag[i] = bl64(64'(ag[i]));
            s_g[i]   = (bl_ag[i] > 7'd23) ? (bl_ag[i] - 7'd23) : 7'd0;
            // THE CUT IS THE REFERENCE'S ROUNDING RIGHT SHIFT. `shift_rn64` with a negative amount rounds a half away
            // from zero, which is exactly what `shr_rn` does, so `gn` is the reference's `gn`.
            gn[i]    = shift_rn64(64'(ag[i]), -9'(s_g[i]));
            t1[i]    = B2_Q * 64'(vm[i]);       // an unsigned mantissa zero extends
            t2[i]    = B2C_Q * gn[i] * gn[i];
            e1[i]    = ve[i] - EW'(16);
            e2[i]    = EW'(2) * (g_exp + EW'(s_g[i])) - EW'(16);
        end
    end

    // ---------------------------------------------------------------- step three: which term is larger
    logic signed [EW-1:0] tp1[N], tp2[N], top[N], ec[N];
    logic                 hi[N], zero[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            tp1[i]  = (t1[i] == '0) ? NEG_E : (e1[i] + EW'(bl64(t1[i])));
            tp2[i]  = (t2[i] == '0) ? NEG_E : (e2[i] + EW'(bl64(t2[i])));
            top[i]  = (tp1[i] >= tp2[i]) ? tp1[i] : tp2[i];
            zero[i] = (top[i] == NEG_E);
            hi[i]   = (tp1[i] >= tp2[i]);
            ec[i]   = zero[i] ? '0 : (top[i] - EW'(60));
        end
    end

    // ---------------------------------------------------------------- the aligned sum, registered
    logic signed [SW-1:0] S_q[N];
    logic signed [EW-1:0] ec_q[N];
    logic                 v1_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            v1_q <= 1'b0;
        end else begin
            v1_q <= vec_en;
        end
    end

    always_ff @(posedge clk) begin
        if (vec_en) begin
            for (int i = 0; i < N; i++) begin
                automatic logic signed [EW-1:0] eh, el;
                automatic logic signed [SW-1:0] th, tl;
                automatic logic signed [8:0]    c1, c2;
                // THE TWO TERMS AND THEIR EXPONENTS, chosen by the comparison, with a zero term given NEG so it
                // contributes nought rather than a shifted nought.
                th = hi[i] ? t1[i] : t2[i];
                tl = hi[i] ? t2[i] : t1[i];
                eh = hi[i] ? ((t1[i] == '0) ? NEG_E : e1[i]) : e2[i];
                el = hi[i] ? e2[i] : ((t1[i] == '0) ? NEG_E : e1[i]);
                c1 = clip_shift(eh - ec[i]);
                c2 = clip_shift(el - ec[i]);
                ec_q[i] <= ec[i];
                S_q[i]  <= (zero[i] || th == '0 ? 64'sd0 : shift_rn64(th, c1))
                         + (zero[i] || tl == '0 ? 64'sd0 : shift_rn64(tl, c2));
            end
        end
    end

    // ---------------------------------------------------------------- step four: normalise to forty bits
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) begin
                vm_out[i] <= '0;
                ve_out[i] <= '0;
            end
            valid <= 1'b0;
        end else begin
            valid <= v1_q;
            if (v1_q) begin
                for (int i = 0; i < N; i++) begin
                    automatic logic [6:0]           blS;
                    automatic logic signed [8:0]    sh;
                    automatic logic signed [SW-1:0] vmo;
                    automatic logic                 carry;
                    blS   = bl64(S_q[i]);
                    sh    = 9'(V_BITS) - 9'(blS);
                    vmo   = shift_rn64(S_q[i], sh);
                    // THE CARRY IS A COMPARISON ON A VALUE THAT IS NEVER NEGATIVE: both terms are magnitudes, so the sum
                    // is not negative and an unsigned test is the right one.
                    carry = (vmo >= V_ONE);
                    vmo   = carry ? (vmo >>> 1) : vmo;
                    if (S_q[i] == '0) begin
                        vm_out[i] <= '0;
                        ve_out[i] <= '0;
                    end else begin
                        vm_out[i] <= VW'(vmo);           // already normalised below 2^40, so the cut keeps every bit
                        ve_out[i] <= ec_q[i] + EW'(blS) - EW'(V_BITS) + EW'(carry);
                    end
                end
            end
        end
    end

    // the reference's clip is minus sixty three to plus sixty two, and `shift_rn64` then clips the right shift to sixty
    // two, so an amount of minus sixty three behaves as minus sixty two
    function automatic logic signed [8:0] clip_shift(input logic signed [EW-1:0] v);
        clip_shift = (v > EW'(62)) ? 9'sd62 : ((v < -EW'(63)) ? -9'sd63 : 9'(v));
    endfunction

endmodule
