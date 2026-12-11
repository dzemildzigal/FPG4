`timescale 1ns/1ps

// adam_delta: the Adam step itself, `CT_t m / sqrt(v)`, one block of sixteen rows at a time.
//
// THE DERIVATION, in the reference's own words, because three runs walked past a version of this that overflowed:
//
//     m    = S  2^ec        S is the wide block sum from `m_ema`, ec its unit exponent
//     r    = rm 2^re        rm is Q30 from `v_pow_half`
//     CT   = ct 2^-40       ct is Q40 from the step clock
//     step = m r CT = S rm ct 2^(ec + re - 40)
//
// THE PRODUCT IS STAGED OR IT OVERFLOWS. m keeps THIRTY TWO bits, r keeps SIX, CT keeps TWENTY, and no product passes
// 2^38. The cuts are paired with their exponents, because a cut whose exponent does not move with it changes the value:
//
//     k1 = max(bit_length(S) - 32, 0)     mn2 = shr_rn(S, k1)        <= 2^32
//     k2 = 24                             rm2 = shr_rn(rm, 24)       six bits
//     k3 = 20                             ct2 = ct >> 20             eighteen bits
//     comb = mn2 rm2 ct2                                             <= 2^56
//     e2   = ec + k1 + re + k2 - 40 + k3 = ec + k1 + re + 4
//
// THE WINDOW ON `e2` IS MINUS 96 TO PLUS 80, AND IT IS A COUNTER, NOT AN EXCEPTION. A step of 2^-97 is 2^-59 of one
// unit of the store, so it cannot move a weight: the clause is a counter because this project's rule is that a silent
// clip is a lie and a clip with a counter is not silent. The fixture's own `eb` runs -57 to -25, so nothing clips here.
//
// THE BLOCK EXPONENT `eb` IS THE LARGEST `e2` OF THE SIXTEEN ROWS, and every row is then shifted DOWN onto it. That is
// the opposite direction from `m_ema`, where the unit sits sixty bits UNDER the top. Here the answer must fit sixty one
// bits, so the largest row keeps its own exponent and the others lose bits instead.
//
// `hot` IS THE `eps` CLAMP. r = 1/sqrt(v) is never allowed above 2^24, which stands for the epsilon in the denominator.
// The test is on the EXPONENT of v, not on r: `(-ve - 39) >> 1 >= E_MAX`, and the thirty nine is the floor of log2(vm),
// because a stored mantissa lies in [2^39, 2^40). The reference records that leaving the thirty nine out made the clamp
// fire on every element. The fixture never fires it, so the bench drives it directly.
//
// NINE CLOCKS: seven for the `v_pow_half` inside, one to stage `comb` and `e2`, one to take the block's exponent and
// shift down onto it.

module adam_delta
  import fpg4_pkg::*;
#(
    parameter int unsigned N    = 16,
    parameter int unsigned VW   = 40,
    parameter int unsigned EW   = 11,
    parameter int unsigned SW   = 64,
    parameter int unsigned EMAX = 24        // the exponent clamp that stands for eps
)(
    input  logic                    clk,
    input  logic                    clr,

    input  logic                    blk_en,
    input  logic signed [EW-1:0]    ec,          // the unit exponent of the wide sum S
    input  logic        [39:0]      ct,          // the step clock's scalar, Q40
    input  logic        [VW-1:0]    vm[N],       // the stored mantissa of v, unsigned
    input  logic signed [EW-1:0]    ve[N],
    input  logic signed [SW-1:0]    S[N],        // the wide sum from m_ema

    // NINE CLOCKS LATER
    output logic signed [SW-1:0]    Sd[N],
    output logic signed [EW-1:0]    eb,
    output logic [4:0]              hot_n,       // how many rows hit the eps clamp, this block
    output logic [5:0]              clip_n,      // how many rows hit the e2 window, this block
    output logic                    valid
);

    localparam int unsigned LAT = 7;             // `v_pow_half`'s own pipeline
    localparam logic signed [EW-1:0] E2_MIN = -11'sd96;
    localparam logic signed [EW-1:0] E2_MAX =  11'sd80;

    // ---------------------------------------------------------------- stage nought: the three cuts and the clamp
    logic                 live[N], hot[N];
    logic [5:0]           k1[N];
    logic signed [SW-1:0] mn2[N];
    logic [5:0]           n_hot;

    always_comb begin
        n_hot = 6'd0;
        for (int i = 0; i < N; i++) begin
            live[i] = (S[i] != '0) && (vm[i] != '0);
            k1[i]   = (bl64(S[i]) > 7'd32) ? 6'(bl64(S[i]) - 7'd32) : 6'd0;
            // A RIGHT SHIFT IS A NEGATIVE AMOUNT to `shift_rn64`, which rounds a half away from zero, as `shr_rn` does.
            mn2[i]  = shift_rn64(S[i], -9'(k1[i]));
            // THE EPS CLAMP TESTS THE EXPONENT OF v, WITH THE THIRTY NINE OF THE MANTISSA'S RANGE INSIDE IT.
            hot[i]  = live[i] && ((((-ve[i]) - EW'(39)) >>> 1) >= EW'(EMAX));
            if (hot[i]) n_hot = n_hot + 6'd1;
        end
    end

    // ---------------------------------------------------------------- the pipeline registers
    logic signed [SW-1:0] mn2_d[LAT][N];
    logic [5:0]           k1_d[LAT][N];
    logic                 live_d[LAT][N], hot_d[LAT][N];
    logic signed [EW-1:0] ec_d[LAT];
    logic [39:0]          ct_d[LAT];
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
            ct_d[0] <= ct;
            for (int i = 0; i < N; i++) begin
                mn2_d[0][i]  <= mn2[i];
                k1_d[0][i]   <= k1[i];
                live_d[0][i] <= live[i];
                hot_d[0][i]  <= hot[i];
            end
        end
        for (int k = 1; k < LAT; k++) begin
            ec_d[k] <= ec_d[k-1];
            ct_d[k] <= ct_d[k-1];
            for (int i = 0; i < N; i++) begin
                mn2_d[k][i]  <= mn2_d[k-1][i];
                k1_d[k][i]   <= k1_d[k-1][i];
                live_d[k][i] <= live_d[k-1][i];
                hot_d[k][i]  <= hot_d[k-1][i];
            end
        end
    end

    // ---------------------------------------------------------------- the half power of v, inside this block
    logic        [30:0]   rm[N];
    logic signed [EW-1:0] re_v[N];
    logic                 vph_valid;
    logic signed [EW-1:0] ve_d[LAT][N];

    always_ff @(posedge clk) begin
        if (blk_en) for (int i = 0; i < N; i++) ve_d[0][i] <= ve[i];
        for (int k = 1; k < LAT; k++)
            for (int i = 0; i < N; i++) ve_d[k][i] <= ve_d[k-1][i];
    end

    v_pow_half #(.N(N), .VW(VW), .EW(EW)) u_vph (
        .clk(clk), .clr(clr), .vec_en(blk_en), .sign(1'b0),
        .vm(vm), .ve(ve), .mant(rm), .re(re_v), .valid(vph_valid));

    // ---------------------------------------------------------------- stage seven: the staged product
    logic signed [SW-1:0] comb_c[N];
    logic signed [EW-1:0] e2_c[N];
    logic signed [EW-1:0] re_use[N];
    logic [4:0]           comb_hot_n;
    logic [5:0]           comb_clip_n;

    always_comb begin
        comb_hot_n  = 5'd0;
        comb_clip_n = 6'd0;
        for (int i = 0; i < N; i++) begin
            // THE EPS CLAMP REPLACES r BY THE TOP OF ITS RANGE and moves the exponent to match.
            re_use[i] = hot_d[LAT-1][i] ? (EW'(EMAX) - EW'(30)) : re_v[i];
            e2_c[i]   = ec_d[LAT-1] + EW'(k1_d[LAT-1][i]) + re_use[i] + EW'(4);
            // A PRODUCT IS AS WIDE AS THE SUM OF ITS FACTORS (fault 99): 33 by 6 by 18 gives 57.
            comb_c[i] = mn2_d[LAT-1][i] * 64'(shift_rn64(64'(hot_d[LAT-1][i] ? 31'h40000000 : rm[i]), -9'sd24))
                      * 64'(32'(ct_d[LAT-1]) >> 20);
            if (hot_d[LAT-1][i])  comb_hot_n  = comb_hot_n + 5'd1;
            if (live_d[LAT-1][i] && ((e2_c[i] < E2_MIN) || (e2_c[i] > E2_MAX))) comb_clip_n = comb_clip_n + 6'd1;
        end
    end

    logic signed [SW-1:0] comb_q[N];
    logic signed [EW-1:0] e2_q[N];
    logic                 live_q[N];
    logic [4:0]           hot_q;
    logic [5:0]           clip_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            hot_n  <= '0;
            clip_n <= '0;
        end else if (vph_valid) begin
            // ONE ADDITION OF A COMBINATIONALLY SUMMED COUNT (fault 121): a `+1` in the loop above would count sixteen
            // clamps as one.
            hot_n  <= comb_hot_n;
            clip_n <= comb_clip_n;
            for (int i = 0; i < N; i++) begin
                comb_q[i] <= comb_c[i];
                e2_q[i]   <= (e2_c[i] < E2_MIN) ? E2_MIN : ((e2_c[i] > E2_MAX) ? E2_MAX : e2_c[i]);
                live_q[i] <= live_d[LAT-1][i];
            end
        end
    end

    // ---------------------------------------------------------------- stage eight: the block's exponent, and down
    logic signed [EW-1:0] eb_c;
    always_comb begin
        eb_c = e2_q[0];
        for (int i = 1; i < N; i++) if (e2_q[i] > eb_c) eb_c = e2_q[i];
    end

    // ONE MORE CLOCK THAN THE STAGE BEFORE IT. `eb_c` is COMBINATIONAL ON `e2_q`, and `e2_q` latches on the clock
    // `vph_valid` is high: a final stage gated on that same clock reads the PREVIOUS block's `e2` and is one block
    // behind. The answer went out looking right and dated wrong, which is why every value appeared seven blocks late.
    logic vph_valid_d;

    always_ff @(posedge clk) begin
        if (clr) vph_valid_d <= 1'b0;
        else     vph_valid_d <= vph_valid;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) Sd[i] <= '0;
            eb    <= '0;
            valid <= 1'b0;
        end else begin
            valid <= vph_valid_d;
            if (vph_valid_d) begin
                eb <= eb_c;
                for (int i = 0; i < N; i++) begin
                    // DOWN ONTO THE BLOCK'S LARGEST EXPONENT, so `eb - e2` is never negative and the shift is always to
                    // the right, which `shift_rn64` takes as a NEGATIVE amount.
                    Sd[i] <= live_q[i] ? shift_rn64(comb_q[i], -9'(eb_c - e2_q[i])) : '0;
                end
            end
        end
    end

endmodule
