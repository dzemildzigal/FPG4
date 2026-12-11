`timescale 1ns/1ps

// inject: error compensation, ADR-036, `m += A_t sqrt(v) e`. THIS IS THE BLOCK THE LADDER MEASURED AS WORTH 9.88 OF
// ITS 10.72 POINTS, and it is the one with the most constants in it.
//
// WHAT IT DOES. The store's projection puts the weight back on the FP4 grid; `e = target - stored` is the part of the
// step the grid could not hold, at the point P. That error goes into the MOMENTUM, so the next steps apply it and no
// residual tensor exists anywhere. Nothing is saved and nothing is replayed: the error is carried by the same wide sum
// the momentum already holds, which is why its cost is one add and not another memory.
//
// THE BOUND IS A GUARD AND NOT A FEATURE. `spec 5.10` clips e at 64 payload levels of the block the weight now sits in.
// A real step is far under that, so the bound does not shape the answer; it stops a runaway from turning into a NaN-like
// explosion in the momentum. The fixture never clips, so the bench drives the clip directly.
//
//     bnd = 64 * payload_level_at(ws_new, P)        N = 4 + (ws & 3), sh = (ws >> 2) + 68 - 31 - 2 - P - 1
//     e    = clip(err, -bnd, bnd)                   counted
//     live = (vm != 0) and (e != 0)
//     sq, se = v_pow_half(vm, ve, +1)                the DIRECT root, not the reciprocal
//     sn   = max(bit_length(e) - 24, 0)             e keeps 24 bits, like a float mantissa
//     en   = shr_rn(e, sn)
//     p2   = shr_rn(en sq, 24) * at                 at is the Adam step size, negative
//     e2   = (P - 68) + sn + se + 4
//     S2, ec2 = wide_sum([(S, ec), (p2, e2)])       the same rule `m_ema` uses: the unit sits 60 bits under the top
//
// NINE CLOCKS: seven for the half power inside, one for the staged product, one for the wide sum. The bench measures
// it and prints the count; the first version of this comment said ten and the number was eight.

module inject
  import fpg4_pkg::*;
#(
    parameter int unsigned N    = 16,
    parameter int unsigned VW   = 40,
    parameter int unsigned EW   = 11,
    parameter int unsigned SW   = 64,
    parameter int unsigned PW   = 7,        // the point P
    parameter int unsigned WW   = 8,        // a scale code: six exponent bits and two mantissa bits
    parameter int unsigned AW   = 48,       // the Adam step size, signed
    parameter int unsigned OFF  = 68,
    parameter int unsigned BIAS = 31,
    parameter int unsigned MB   = 2,
    parameter int unsigned LEVELS = 64
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  blk_en,
    input  logic [PW-1:0]         P,
    input  logic signed [AW-1:0]  at,
    input  logic [WW-1:0]         ws[N],       // the NEW scale code of the block this weight sits in
    input  logic signed [EW-1:0]  ec,
    input  logic signed [SW-1:0]  S[N],
    input  logic signed [SW-1:0]  err[N],
    input  logic        [VW-1:0]  vm[N],
    input  logic signed [EW-1:0]  ve[N],

    output logic signed [SW-1:0]  S2[N],
    output logic signed [EW-1:0]  ec2,
    output logic [4:0]            clip_n,      // errors the guard moved, this block
    output logic                  valid
);

    localparam int unsigned LAT = 7;
    localparam logic signed [EW-1:0] NEG = -11'sd512;   // the exponent of a zero term, below every real one

    // ---------------------------------------------------------------- stage nought: the guard, the cut, the count
    logic signed [SW-1:0] e_c[N], en_c[N];
    logic signed [EW-1:0] e2_c[N];
    logic                 live_c[N];
    logic        [4:0]    nclip;

    always_comb begin
        nclip = 5'd0;
        for (int i = 0; i < N; i++) begin
            logic signed [63:0] pl, bnd;
            // ONE PAYLOAD LEVEL. N is the scale's mantissa plus its base, and the shift carries the format's offset,
            // bias and mantissa width and the point. The `- 1` is the reference's.
            // THE SHIFT IS SIGNED AND NINE BITS. `ws >> MB + 68 - 31 - 2 - P - 1` goes NEGATIVE for a small scale at a
            // high point: the first version evaluated it in unsigned eight bit arithmetic, where minus twenty eight
            // becomes two hundred and twenty eight, and the bound became a two hundred octave left shift. A signed
            // expression with a signed constant for every term is the only shape that cannot do that.
            pl  = shift_rn64(64'(32'(MB) + 32'(ws[i] & ((1 << MB) - 1))),
                             9'(ws[i] >> MB) + 9'sd68 - 9'sd31 - 9'sd2 - 9'(P) - 9'sd1);
            bnd = pl * 64'(LEVELS);
            e_c[i] = (err[i] > bnd) ? bnd : ((err[i] < -bnd) ? -bnd : err[i]);
            if (e_c[i] != err[i]) nclip = nclip + 5'd1;
            live_c[i] = (vm[i] != '0) && (e_c[i] != '0);
            en_c[i]   = shift_rn64(e_c[i], -9'(bl64(e_c[i]) > 7'd24 ? 7'(bl64(e_c[i]) - 7'd24) : 7'd0));
            e2_c[i]   = EW'(P) - 11'(OFF) + EW'((bl64(e_c[i]) > 7'd24) ? 7'(bl64(e_c[i]) - 7'd24) : 7'd0) + EW'(4);
        end
    end

    // ---------------------------------------------------------------- the pipeline
    logic signed [SW-1:0] en_d[LAT][N], e_d[LAT][N];
    logic signed [EW-1:0] e2_d[LAT][N], ec_d[LAT];
    logic                 live_d[LAT][N];
    logic signed [AW-1:0] at_d[LAT];
    logic                 v_d[LAT];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < LAT; k++) v_d[k] <= 1'b0;
        end else begin
            v_d[0] <= blk_en;
            for (int k = 1; k < LAT; k++) v_d[k] <= v_d[k-1];
        end
    end

    always_ff @(posedge clk) begin
        if (blk_en) begin
            ec_d[0] <= ec;
            at_d[0] <= at;
            for (int i = 0; i < N; i++) begin
                en_d[0][i]   <= en_c[i];
                e_d[0][i]    <= e_c[i];
                e2_d[0][i]   <= e2_c[i];
                live_d[0][i] <= live_c[i];
            end
        end
        for (int k = 1; k < LAT; k++) begin
            ec_d[k] <= ec_d[k-1];
            at_d[k] <= at_d[k-1];
            for (int i = 0; i < N; i++) begin
                en_d[k][i]   <= en_d[k-1][i];
                e_d[k][i]    <= e_d[k-1][i];
                e2_d[k][i]   <= e2_d[k-1][i];
                live_d[k][i] <= live_d[k-1][i];
            end
        end
    end

    // ---------------------------------------------------------------- the direct half power
    logic        [30:0]   sq[N];
    logic signed [EW-1:0] se[N];
    logic                 vph_valid;

    v_pow_half #(.N(N), .VW(VW), .EW(EW)) u_vph (
        .clk(clk), .clr(clr), .vec_en(blk_en), .sign(1'b1),
        .vm(vm), .ve(ve), .mant(sq), .re(se), .valid(vph_valid));

    // ---------------------------------------------------------------- stage seven: the staged product
    logic signed [SW-1:0] p2_c[N];
    logic signed [EW-1:0] e2p_c[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            // A PRODUCT IS AS WIDE AS THE SUM OF ITS FACTORS: 25 bits of `en`, 30 of `sq`, then 30 by 29 of `at`.
            // `at` IS NEGATIVE AND MUST STAY SIGNED. Casting it with `64'(at)` turns minus 493233268 into 2^64 minus
            // that, and the product then truncates to a value near 2^63 instead of near 2^29: the injected term swamped
            // the momentum and its exponent, and the block's answer was the wide sum shifted by the wrong octave.
            p2_c[i]  = shift_rn64((en_d[LAT-1][i] * 64'(sq[i])), -9'sd24) * at_d[LAT-1];
            e2p_c[i] = e2_d[LAT-1][i] + se[i];
        end
    end

    logic signed [SW-1:0] p2_q[N];
    logic signed [EW-1:0] e2p_q[N], ec_q;
    logic                 live_q[N];

    // ONE MORE CLOCK THAN THE STAGE BEFORE IT, WHICH IS FAULT 129's RULE AND I REPEATED IT HERE. The wide sum is
    // COMBINATIONAL on `p2_q`, `e2p_q` and `ec_q`, and those latch on the clock the half power's strobe is high: a final
    // stage gated on that same strobe reads the PREVIOUS block's product. The exponent and the sum then disagree in the
    // same clock, which is what the trace showed: `ec2` read 1 while `ec2_c` beside it read -87.
    logic vph_valid_d;

    always_ff @(posedge clk) begin
        if (clr) vph_valid_d <= 1'b0;
        else     vph_valid_d <= vph_valid;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            clip_n <= '0;
        end else if (vph_valid) begin
            clip_n <= nclip;
            ec_q   <= ec_d[LAT-1];
            for (int i = 0; i < N; i++) begin
                p2_q[i]   <= live_d[LAT-1][i] ? p2_c[i] : '0;
                e2p_q[i]  <= e2p_c[i];
                live_q[i] <= live_d[LAT-1][i];
            end
        end
    end

    // ---------------------------------------------------------------- the wide sum, `m_ema`'s own rule
    logic signed [EW-1:0] top[N], top_b;
    logic signed [EW-1:0] ec2_c;

    always_comb begin
        for (int i = 0; i < N; i++) begin
            logic signed [EW-1:0] t1, t2;
            t1   = (S[i] == '0) ? NEG : (ec_q + EW'(bl64(S[i])));
            t2   = (p2_q[i] == '0) ? NEG : (e2p_q[i] + EW'(bl64(p2_q[i])));
            top[i] = (t1 > t2) ? t1 : t2;
        end
        top_b = top[0];
        for (int i = 1; i < N; i++) if (top[i] > top_b) top_b = top[i];
        ec2_c = (top_b > NEG) ? (top_b - EW'(60)) : EW'(0);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            ec2 <= '0;
            for (int i = 0; i < N; i++) S2[i] <= '0;
        end else begin
            valid <= vph_valid_d;
            if (vph_valid_d) begin
                ec2 <= ec2_c;
                for (int i = 0; i < N; i++) begin
                    S2[i] <= ((S[i] == '0) ? 64'sd0 : shift_rn64(S[i], 9'(ec_q - ec2_c)))
                           + ((p2_q[i] == '0) ? 64'sd0 : shift_rn64(p2_q[i], 9'(e2p_q[i] - ec2_c)));
                end
            end
        end
    end

endmodule
