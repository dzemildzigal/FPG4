`timescale 1ns/1ps

// m_ema: the first moment, `m = b1 m + (1 - b1) g`, one block of sixteen rows at a time.
//
// WHY THIS IS NOT ONE MULTIPLY AND ONE ADD. `m` is stored as a signed sixteen bit MANTISSA with ONE BLOCK EXPONENT PER
// SIXTEEN ROWS AND COLUMN, and `g` is an integer at its own point with its own real exponent. The two are added as a
// WIDE BLOCK SUM: the block's unit exponent `ec` is placed sixty bits under the largest term of the block, every term
// is shifted onto that unit, and the sum is kept wide. That is `fixp_train.wide_sum`, and this file is that function.
//
// THE THREE STEPS OF `wide_sum`, in its own order:
//
//   1  for every term, the exponent of its top bit:  tv = e + bit_length(v),  or NEG when the term is zero
//   2  the block's top is the largest of those, and  ec = top - 60   (and ec = 0 when every term is zero)
//   3  every term is shifted onto ec with `shift_rn`, a rounding right shift or a plain left shift, and added
//
// THE TWO SHIFT AMOUNTS ARE SCALARS, NOT VECTORS. `e1 = me - 16` is one value per block, because `me` is one exponent
// per block and column, and `e2 = eg - 16` is one value for the whole call. So the sixteen rows of a block share two
// shift amounts, and only the values differ.
//
// WHY NOTHING CAN OVERFLOW, AND WHY THAT IS A MEASURED FACT AND NOT A HOPE. `ec` sits sixty bits under the block's
// largest term, so every aligned term is below 2^60 in magnitude and the sum of two of them below 2^62. The fixture
// `rtl/tb/vec_m_ema.txt` measures the widest sum at SIXTY ONE bits over all 55,184 elements of the six real calls, so
// the sixty four bit container has three bits of headroom and the bench compares every value against the reference.
//
// THE EXPONENT IS SIGNED AND IT MUST BE. The recording measures `me` from minus forty eight to nought, `eg` from minus
// eight to minus thirty, and `ec` down to minus sixty nine. An unsigned exponent field would wrap at the first layer.

module m_ema
  import fpg4_pkg::*;
#(
    parameter int unsigned N  = 16,      // rows in a block, the tile store's own block
    // THE WIDEST STORED MANTISSA IN THE MODEL IS FORTY BITS, NOT SIXTEEN. `fixp_train` stores a weight's `m` at
    // `cfg["m_bits"]`, which is sixteen in the shipped configuration, but it stores a BIAS's at FORTY
    // (`bfp_round(Sb, ecb, 40)`, because a bias is not a blocked tensor and has no payload grid). A port built for
    // sixteen truncated every bias mantissa, which is the fault the bench found at call one.
    parameter int unsigned MW = 40,      // the stored mantissa's width, signed
    parameter int unsigned GW = 48,      // the gradient's width, signed
    parameter int unsigned EW = 11,      // the exponent's width, signed: it holds minus 512, the zero mark
    parameter int unsigned SW = 64       // the wide sum's width, signed
)(
    input  logic                    clk,
    input  logic                    clr,

    // ONE BLOCK: sixteen rows of one column, and the three scalars of the wide sum
    input  logic                    blk_en,
    input  logic signed [EW-1:0]    me,          // the block exponent of the stored m
    input  logic signed [EW-1:0]    g_exp,       // the real exponent of the gradient: its point minus OFFSET
    input  logic signed [MW-1:0]    m_vec[N],
    input  logic signed [GW-1:0]    g_vec[N],

    // THE WIDE SUM AND ITS UNIT EXPONENT, one clock after `blk_en`
    output logic signed [SW-1:0]    sum_vec[N],
    output logic signed [EW-1:0]    ec,
    output logic                    valid
);

    // `fixp_train`'s constants, unchanged: b1 and one minus b1 in units of 2^-16.
    // B1_Q DOES NOT FIT A SIGNED SIXTEEN BIT LITERAL: 58982 is past 32767. It needs seventeen bits, and the product it
    // forms with a sixteen bit mantissa therefore needs thirty three (fault 99: a product is as wide as its factors).
    localparam logic signed [16:0] B1_Q  = 17'sd58982;
    localparam logic signed [15:0] B1C_Q = 16'sd6554;

    // THE EXPONENT OF A ZERO TERM, below every real one. `fixp_train` uses minus 2^40 in a 64 bit integer, which is the
    // smallest exponent this design can meet; here the exponent field is ten bits and the same idea is minus 512, so a
    // zero term never wins the block maximum and still loses every comparison it enters.
    localparam logic signed [EW-1:0] NEG_E = -11'sd512;

    // A PRODUCT IS AS WIDE AS THE SUM OF ITS FACTORS (fault 99). Sixteen bits by sixteen gives thirty two, and thirteen
    // by forty eight gives sixty one.
    logic [6:0]               bl1[N], bl2[N];          // bit_length of each term: its top set bit's position
    logic signed [EW-1:0]     tv1[N], tv2[N];          // the exponent of each term's top bit

    // ---------------------------------------------------------------- step one: the products and their top bits
    // EVERYTHING OF THIS STEP IS REGISTERED, so the caller holds the block for ONE clock and not two. That matters: a
    // caller that has to hold a block for two clocks is a caller that can be given the next block one clock too early,
    // and the shift would then be applied to the wrong exponent.
    logic signed [MW+17-1:0]  t1_q[N];
    logic signed [16+GW-1:0]  t2_q[N];
    logic signed [EW-1:0]     e1_q, e2_q;
    logic                     s1_v_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            s1_v_q <= 1'b0;
        end else begin
            s1_v_q <= blk_en;
        end
    end

    always_ff @(posedge clk) begin
        if (blk_en) begin
            e1_q <= me - EW'(16);
            e2_q <= g_exp - EW'(16);
            for (int i = 0; i < N; i++) begin
                // THE WIDTH OF EACH PRODUCT COMES FROM THE REGISTER IT IS ASSIGNED TO, and NOT from a cast written as
                // `MW+17'(x)`. THAT IS NOT A CAST: SystemVerilog reads `17` as the cast's size, so the expression became
                // `MW + 17'(x)`, an ADDITION, and every product came out as the constant plus the block's width. It is
                // silent, it is plausible, and the only reason it was caught is that a block of zeros produced
                // fifty-eight thousand.
                t1_q[i] <= m_vec[i] * B1_Q;
                t2_q[i] <= B1C_Q * g_vec[i];
            end
        end
    end

    always_comb begin
        for (int i = 0; i < N; i++) begin
            // bit_length of a signed integer is the position of its top set bit in MAGNITUDE, one based. A zero term has
            // none, so it is given NEG and it can never be the block's top.
            bl1[i] = bl_of(t1_q[i]);
            bl2[i] = bl_of(t2_q[i]);
            tv1[i] = (t1_q[i] == '0) ? NEG_E : (e1_q + EW'(bl1[i]));
            tv2[i] = (t2_q[i] == '0) ? NEG_E : (e2_q + EW'(bl2[i]));
        end
    end

    // ---------------------------------------------------------------- step two: the block's top, and its unit
    logic signed [EW-1:0] top_c;
    logic signed [EW-1:0] ec_c;
    always_comb begin
        top_c = NEG_E;
        for (int i = 0; i < N; i++) begin
            if (tv1[i] > top_c) top_c = tv1[i];
            if (tv2[i] > top_c) top_c = tv2[i];
        end
        ec_c = (top_c == NEG_E) ? '0 : (top_c - EW'(60));
    end

    // ---------------------------------------------------------------- step three: align onto the unit and add
    logic signed [EW-1:0] s1, s2;
    always_comb begin
        // THE CLIP IS THE REFERENCE'S: minus sixty three to plus sixty two. `shift_rn64` then clips the right shift to
        // sixty two, which is what `shr_rn` does, so an amount of minus sixty three behaves as minus sixty two.
        s1 = (e1_q - ec_c > EW'(62)) ? EW'(62) : ((e1_q - ec_c < -EW'(63)) ? -EW'(63) : (e1_q - ec_c));
        s2 = (e2_q - ec_c > EW'(62)) ? EW'(62) : ((e2_q - ec_c < -EW'(63)) ? -EW'(63) : (e2_q - ec_c));
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) sum_vec[i] <= '0;
            ec   <= '0;
            valid <= 1'b0;
        end else begin
            valid <= s1_v_q;
            if (s1_v_q) begin
                ec <= ec_c;
                for (int i = 0; i < N; i++) begin
                    // A ZERO TERM CONTRIBUTES NOUGHT, not a shifted zero: identical here, but written out because the
                    // reference writes it out and a reader should not have to prove them equal.
                    sum_vec[i] <= (t1_q[i] == '0 ? 64'sd0 : shift_rn64(64'(t1_q[i]), s1))
                                + (t2_q[i] == '0 ? 64'sd0 : shift_rn64(64'(t2_q[i]), s2));
                end
            end
        end
    end


    // ---------------------------------------------------------------- bit_length, as a priority encoder
    // The position of the highest set bit of the magnitude, one based: a value of one gives one, and nought gives nought.
    function automatic logic [6:0] bl_of(input logic signed [63:0] v);
        logic [63:0] a;
        a = (v < 0) ? -v : v;
        bl_of = 7'd0;
        for (int k = 63; k >= 0; k--) if (a[k] && bl_of == 7'd0) bl_of = 7'(k + 1);
    endfunction

endmodule
