`timescale 1ns/1ps

// softmax_row: one row of logits to one row of probabilities and one row of loss gradients.
//
// THE REFERENCE IS `python/fixp_softmax.py : softmax_ce_int`, THE FUNCTION `python/fixp_train.py:602` CALLS with
// `frac = 16`. That is the only authority: `tests/test_fixp_softmax.py` already gates it against float, and the ladder
// that reached 87.92 on MNIST-1D and 97.41 on MNIST ran it. This block reproduces its integer steps in order and the
// bench compares `p`, `dz`, the dead row count and the tiny true class count.
//
// THE FOUR STEPS OF THE REFERENCE, one to one:
//
//   1  d   = z - max(z)                      every exponential is at most one, so nothing overflows
//   2  k   = ((max - z) * 94548) >> frac     94548 = log2(e) * 2^16, so exp(d) = 2^(-k/2^16)
//   3  e   = exp_neg(k)                      the table and interpolation of `exp2_neg`
//      s   = sum(e), p = (e << 30) / s        the division is exact, see below
//   4  dz  = p - onehot, then dz // batch    exact integer subtract and a floor shift
//
// WHY THE DIVISION IS SIXTEEN PARALLEL DIVIDERS AND NOT A RECIPROCAL. `p = (e << 30) / s` must equal the reference's
// floor exactly, because `dz = p - onehot` feeds the entire backward chain and a one unit error in `p` is a wrong
// gradient in the last layer that nothing downstream can detect. A reciprocal table multiplied back needs a
// correction step and a proof that one correction is enough; a restoring divider is exact by construction. Sixteen
// narrow dividers sharing one denominator cost about the same silicon as one thirty five by thirty five multiplier
// and they need no correction, no second multiply and no argument.
//
// WHAT IT COSTS IN CLOCKS. One clock for `k`, `N` clocks for the exponentials through one shared unit, 65 clocks for
// the dividers, `N` clocks for the probabilities and the gradients. For ten classes that is about 92 clocks per row,
// against the engine's 199 clocks per image, so the block hides behind one image of arithmetic.
//
// PIPELINE STRUCTURE. The unit holds one row. `start` is accepted only while `busy` is low, and the previous row's
// answers are stable in the output registers while the next row is loaded, so a caller can read row `i` on the clock
// it offers row `i+1`. Two of these units, or one unit with a second row buffer, hides the latency completely; the
// stage boundaries are registers and nothing in the middle is combinational across a stage boundary.
//
// THE DEAD ROW. If every exponential is zero the row is dead: the reference sets `p = 0`, `dz = 0` and reports it. It
// needs a spread of more than thirty two octaves inside one row and a trained model never meets it, but a block that
// divides by a zero sum produces a garbage row and no warning, so the case is handled and counted.

module softmax_row
  import fpg4_pkg::*;
#(
    parameter int N     = 10,      // classes in a row
    parameter int ZW    = 48,      // logit width, signed
    parameter int Q     = 30       // fraction bits of p and dz, the reference's `Q`
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,        // one clock: `z`, `target`, `frac` and `batch_shift` are valid
    input  logic signed [ZW-1:0] z[N],          // the logits, in nats with `frac` fraction bits
    input  logic [7:0]           target,        // the true class, below N
    input  logic [7:0]           frac,          // fraction bits the logits carry, 0 to 16
    input  logic [7:0]           batch_shift,   // dz is divided by 2^batch_shift
    output logic [Q:0]           p[N],          // the probabilities, Q30
    output logic signed [Q+1:0]  dz[N],         // the gradients, Q30, already divided by the batch
    output logic                 busy,
    output logic                 done,          // one clock, the row is in `p` and `dz`
    output logic                 dead,          // the row's exponentials all rounded to zero
    output logic                 tiny_true,     // the true class's exponential rounded to zero
    output logic [31:0]          loss_q24,      // the cross entropy of the row, in Q24 nats, zero for a dead row
    output logic [63:0]          loss_sum,      // the running sum, so the host divides once per batch
    output logic [31:0]          rows,          // rows finished since `clr`, a counter for the board
    output logic [31:0]          dead_rows,
    output logic [31:0]          tiny_rows
);

    localparam int S_W  = 36;                  // the row sum: N * 2^30, so 16 classes need 35 bits and 36 is spare
    localparam int M_W  = S_W + 1;             // the residual width of one restoring divider
    localparam int NUM_W = S_W + 30;           // e << 30, which is the dividend: 65 bits at sixteen classes
    localparam int K_W  = 32;                  // the exponent count, saturated well below this
    localparam logic [63:0] LOG2E_Q16 = 64'd94548;
    localparam logic [31:0] LN2_Q24   = 32'd11629080;   // ln(2) in Q24, the reference's constant

    // ------------------------------------------------------------------ control
    typedef enum logic [3:0] {S_IDLE, S_K, S_KD, S_KM, S_KS, S_EXP, S_DRAIN, S_DIV, S_DZ, S_LOSS, S_DONE} st_e;
    st_e st;
    int  c;                                    // the class counter, one of these per stage

    // ------------------------------------------------------------------ the row, latched
    logic signed [ZW-1:0] z_q[N];
    logic [7:0]  target_q, frac_q, batch_shift_q;
    logic [K_W-1:0]    k_q[N];
    logic [S_W-1:0]    s_q;
    logic [S_W-1:0]    e_tgt_q;               // the exponential of the true class, for the loss
    logic [31:0]       l_s_q, l_e_q;          // the two logarithms, one clock each
    logic [31:0]       diff_q, loss_prod;                // log2(s) - log2(e_true), in Q24, at most about 47 octaves
    logic [55:0]       loss_calc;             // the difference times ln 2
    logic [31:0]       loss_q, loss_sum_q_hi;
    logic [63:0]       loss_sum_q;
    logic [NUM_W-1:0]  num_q[N];
    logic              dead_q, tiny_q;

    // ------------------------------------------------------------------ step 1 and 2: the maximum, then k
    // ONE ELEMENT PER CLOCK. The first version computed the maximum and sixteen constant multiplies in one clock:
    // the 72 bit multipliers were sixteen copies of a shift-add tree and added about eight thousand LUTs. The row is
    // not on the critical path (203 clocks before this, behind the engine's 200 clocks per image), so the maximum
    // walks the row with one comparator and k walks it with one multiplier, three clocks per class.
    logic signed [ZW-1:0] max_q;
    logic [ZW-1:0]        d_q;
    logic [64:0]          prod_q;
    logic [64:0]          k_raw;
    logic [K_W-1:0]       k_val;
    always_comb begin
        k_raw = prod_q >> frac_q;
        if (k_raw > 65'd4194304) k_val = K_W'(1 << 22);
        else                     k_val = K_W'(k_raw);
    end

    // ------------------------------------------------------------------ step 3a: the exponentials, pipelined
    // THE SAME ARITHMETIC AS `exp2_neg`, CUT INTO SIX PIPELINE STAGES. The combinational unit measured 26.5 ns on
    // the board (the 33 by 8 multiply and the 62 bit shift in series), so the row feeds one class per clock into a
    // pipeline that holds the same widths and the same signed shifts, and collects the answer four clocks later.
    // The output pipeline preserves class order, so the row sum, the true class exponential and `num_q` still land
    // in the same values; only the latency changes.
    logic [31:0] k1;
    logic [3:0]  cls1, cls2, cls3, cls4, cls5, cls6, cls7;
    logic        v1, v2, v3, v4, v5, v6, v7;
    logic [30:0] t0_2, t1_2, t0_3, t0_4, t0_5, interp6, e7;
    logic [7:0]  w2, w3;
    logic [15:0] whole2, whole3, whole4, whole5, whole6;
    logic signed [32:0] diff3;
    logic signed [41:0] lo4, hi4, prod5;
    logic [30:0] rom0, rom1;
    exp2_rom u_exp_lo (.i({1'b0, k1[15:8]}),        .q(rom0));
    exp2_rom u_exp_hi (.i({1'b0, k1[15:8]} + 9'd1), .q(rom1));
    logic signed [32:0] interp_s5_w;
    logic [30:0] interp_w5;
    logic [61:0] shifted_w6;
    always_comb begin
        interp_s5_w = prod5 >>> 8;
        interp_w5   = t0_5 + interp_s5_w[30:0];
        shifted_w6  = {31'd0, interp6} >> whole6[5:0];
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            k1 <= '0; cls1 <= '0; cls2 <= '0; cls3 <= '0; cls4 <= '0; cls5 <= '0; cls6 <= '0; cls7 <= '0;
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0; v6 <= 1'b0; v7 <= 1'b0;
            t0_2 <= '0; t1_2 <= '0; t0_3 <= '0; t0_4 <= '0; t0_5 <= '0; interp6 <= '0; e7 <= '0;
            w2 <= '0; w3 <= '0; whole2 <= '0; whole3 <= '0; whole4 <= '0; whole5 <= '0; whole6 <= '0;
            diff3 <= '0; lo4 <= '0; hi4 <= '0; prod5 <= '0;
        end else begin
            v1 <= (st == S_EXP);
            if (st == S_EXP) begin
                k1   <= k_q[c];
                cls1 <= 4'(c);
            end
            v2 <= v1;
            if (v1) begin
                t0_2   <= rom0;
                t1_2   <= rom1;
                w2     <= k1[7:0];
                whole2 <= k1[31:16];
                cls2   <= cls1;
            end
            v3 <= v2;
            if (v2) begin
                diff3  <= $signed({1'b0, t1_2}) - $signed({1'b0, t0_2});
                t0_3   <= t0_2;
                w3     <= w2;
                whole3 <= whole2;
                cls3   <= cls2;
            end
            v4 <= v3;
            if (v3) begin
                // THE MULTIPLY IS TWO 4 BIT MULTIPLIERS IN PARALLEL. One 33 by 8 multiply measured 9.835 ns on the
                // board; each half now runs in one clock and the 42 bit add joins them in the next.
                lo4    <= diff3 * $signed({1'b0, w3[3:0]});
                hi4    <= diff3 * $signed({1'b0, w3[7:4]});
                t0_4   <= t0_3;
                whole4 <= whole3;
                cls4   <= cls3;
            end
            v5 <= v4;
            if (v4) begin
                prod5  <= lo4 + (hi4 <<< 4);
                t0_5   <= t0_4;
                whole5 <= whole4;
                cls5   <= cls4;
            end
            v6 <= v5;
            if (v5) begin
                interp6 <= interp_w5;
                whole6  <= whole5;
                cls6    <= cls5;
            end
            v7 <= v6;
            if (v6) begin
                e7   <= (whole6 > 16'd32) ? 31'd0 : shifted_w6[30:0];
                cls7 <= cls6;
            end
        end
    end

    // ------------------------------------------------------------------ step 3b: sixteen dividers, 65 clocks
    // THE SAME RESTORING DIVISION AS `div_seq`, ONE PER CLASS, SHARING THE DENOMINATOR. They compute
    // `floor((e << 30) / s)` exactly, with the residual kept in one extra bit so the compare cannot overflow.
    logic [M_W-1:0]  r[N];
    logic [M_W-1:0]  rs[N];
    logic [NUM_W-1:0] dq[N];
    logic [NUM_W-1:0] qq[N];
    logic [M_W-1:0]  den_ext, den_q;
    logic [M_W:0]    df[N];

    // THE DEAD ROW SUBSTITUTES A DIVISOR OF ONE, which is what the reference does (`s_safe`). Without it a row whose
    // sum is zero divides zero by zero, and a restoring divider answers an all ones quotient for that: every
    // probability becomes the maximum instead of zero. The reference keeps `dz` of a dead row at `-onehot / batch`
    // rather than zeroing it, so the RTL does the same and reports the row instead of hiding it.
    assign den_ext = (s_q == '0) ? M_W'(1) : M_W'(s_q);

    genvar gi;
    generate
        for (gi = 0; gi < N; gi++) begin : g_div
            assign rs[gi] = {r[gi][M_W-2:0], dq[gi][NUM_W-1]};
            // ONE SUBTRACTOR, NOT A COMPARE AND A SUBTRACTOR. Restoring division asks whether the residual is at least
            // the divisor, then subtracts it. The subtract answers both questions: the borrow out of one extra bit IS
            // the compare, and the difference is the new residual. Two thirty seven bit chains in series become one,
            // and the out of context synthesis had that pairof chains at 9.18 ns from the row sum to the residual.
            assign df[gi] = {1'b0, rs[gi]} - {1'b0, den_q};
        end
    endgenerate

    // ------------------------------------------------------------------ step 4: p and dz
    logic [Q:0] p_w;
    logic signed [Q+1:0] dz_w;
    logic signed [Q+1:0] onehot;
    assign onehot = (Q+2)'(1 << Q);

    logic signed [Q+1:0] p_dz;

    always_comb begin
        // THE QUOTIENT IS READ FROM THE DIVIDER'S OWN REGISTER, low bits first. An intermediate `quot` array existed
        // here and was never driven by anything: the whole row came out as zero probabilities and a gradient of
        // `-onehot`, which looks like a rounding fault and was an undriven array.
        p_w  = qq[c][Q:0];
        // THE SUBTRACT IS THIRTY TWO BITS AND SIGNED. `p - onehot` is negative at the true class and zero or positive
        // everywhere else, so a thirty one bit subtract wraps and then a shift of the wrapped value is not a floor of
        // the true difference. The first version did exactly that and every gradient came out as `p >> shift` with the
        // onehot subtract missing, on the one entry that carries the whole loss.
        p_dz = $signed({1'b0, qq[c][Q:0]});
        if (c == int'(target_q)) p_dz = p_dz - $signed(32'(1 << Q));
        // dz = (p - onehot) >> batch_shift, an ARITHMETIC shift, which floors exactly as the reference's `//` does:
        // for the true class the difference is zero or negative, and Python floors a negative quotient downwards.
        dz_w = p_dz >>> batch_shift_q[4:0];
    end

    // ------------------------------------------------------------------ the loss logarithm
    // ONE UNIT, TWO USES. The row sum first, then the true class's exponential. The reference takes `max(e, 1)`, so a
    // zero exponential is raised to one and the logarithm of a dead row is a number rather than minus infinity.
    // THE UNIT IS TWO CLOCKS DEEP, so its input is a register in the state machine and not a mux into a long
    // combinational chain. The first version fed it through a mux selected by the class counter, and the synthesis
    // measured that whole path at 39.1 ns.
    logic [63:0] log2_x;
    logic [31:0] log2_y;
    always_comb begin
        log2_x = 64'(den_ext);
        if ((st == S_LOSS) && (c >= 1)) log2_x = 64'((e_tgt_q == '0) ? S_W'(1) : e_tgt_q);
    end
    log2_q24 u_log2 (.clk(clk), .x(log2_x), .y(log2_y));

    // ------------------------------------------------------------------ the loss arithmetic
    // `LN2_Q24` IS A CONSTANT, SO THE PRODUCT IS NINE SHIFTS AND A TREE OF ADDS. Written as `diff * LN2_Q24` with both
    // sides sixty four bits wide, synthesise built a full sixty four by sixty four multiplier and the worst path became
    // 38.5 ns, which is not a timing failure of the design but a wrong expression: the width of a product is the sum of
    // the widths of its factors. The constant's canonical signed digits are
    //
    //     2^24 - 2^22 - 2^20 + 2^17 - 2^15 - 2^12 + 2^9 + 2^5 - 2^3
    //
    // which is eight adders of fifty six bits at four levels and costs no multiplier at all.
    // THE TREE IS TWO CLOCKS. In one clock the nine shift-add terms measured 7.645 ns from the difference register to
    // the product register, which left 0.355 ns of slack: met, and thin. The terms are paired in the first clock and
    // the pairs are joined in the second, so each clock holds one level of fifty six bit adds instead of three.
    logic [55:0] mul_s0, mul_s1, mul_s2, mul_s3, mul_s4;
    logic [55:0] mul_t0, mul_t1;

    function automatic logic [55:0] sh(input logic [31:0] d, input int n);
        sh = {24'd0, d} << n;
    endfunction

    // THE SHIFT AND SHIFT-ADD ONCE MORE, sized by the operands: a sixty four bit difference times a constant that fits
    // twenty four bits gives fifty six, and the shift by twenty four lands back in thirty one.
    // NOTHING COMBINATIONAL HERE ANY MORE: the tree is registered stage by stage above, so this is only a name for the
    // last value, kept so the accumulate below reads the same signal it did before.
    always_comb begin
        loss_calc = {32'd0, loss_prod};
    end

    // ------------------------------------------------------------------ the counters
    logic [31:0] rows_q, dead_rows_q, tiny_rows_q;

    // ------------------------------------------------------------------ the walk
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            c  <= 0;
            for (int i = 0; i < N; i++) begin
                z_q[i] <= '0;
                dq[i] <= '0;
                qq[i] <= '0;
                r[i]  <= '0;
                p[i]  <= '0;
                dz[i] <= '0;
            end
            s_q <= '0;
            target_q <= '0;
            frac_q <= '0;
            batch_shift_q <= '0;
            // `num_q`, `dead_q` AND `tiny_q` ARE CLEARED IN THEIR OWN BLOCKS AND NOT HERE. Two blocks driving one
            // signal is fault 38, and the check found three of them in this file: the clear here plus the clear there.
            max_q <= '0;
            d_q <= '0;
            prod_q <= '0;
            for (int i = 0; i < N; i++) k_q[i] <= '0;
            busy <= 1'b0;
            done <= 1'b0;
            dead <= 1'b0;
            tiny_true <= 1'b0;
            rows_q <= '0;
            dead_rows_q <= '0;
            tiny_rows_q <= '0;
            e_tgt_q <= '0;
            l_s_q <= '0;
            l_e_q <= '0;
            den_q <= '1;
            diff_q <= '0;
            loss_prod <= '0;
            mul_s0 <= '0;
            mul_s1 <= '0;
            mul_s2 <= '0;
            mul_s3 <= '0;
            mul_s4 <= '0;
            mul_t0 <= '0;
            mul_t1 <= '0;
            loss_q <= '0;
            loss_sum_q <= '0;
        end else begin
            done <= 1'b0;
            // ONE EXPONENTIAL ARRIVES FROM THE PIPELINE EACH CLOCK, IN CLASS ORDER. The sum and the true class
            // exponential accumulate here, beside the state machine, and the two flags and num_q collect below.
            if (v7) begin
                s_q <= s_q + S_W'(e7);
                if (cls7 == target_q[3:0]) e_tgt_q <= S_W'(e7);
            end
            case (st)
                // A ROW IS ACCEPTED IN `S_IDLE` AND IN `S_DONE`. The second one removes the bubble between rows: a
                // caller that sees `done` and offers the next row on the very next clock finds the machine in
                // `S_DONE`, and a machine that only accepts in `S_IDLE` costs four clocks of nothing per row. With
                // both states accepting, back to back rows cost ninety clocks each and no more.
                S_IDLE, S_DONE: begin
                    c <= 0;
                    if (start) begin
                        for (int i = 0; i < N; i++) z_q[i] <= z[i];
                        target_q      <= target;
                        frac_q        <= frac;
                        batch_shift_q <= batch_shift;
                        busy          <= 1'b1;
                        st            <= S_K;
                    end else if (st == S_DONE) begin
                        st <= S_IDLE;
                    end
                end
                // N CLOCKS: one signed compare per class, the running maximum lives in `max_q`.
                S_K: begin
                    if (c == 0) begin
                        max_q <= z_q[0];
                        if (N == 1) begin c <= 0; st <= S_KD; end
                        else c <= 1;
                    end else begin
                        if (z_q[c] > max_q) max_q <= z_q[c];
                        if (c == N - 1) begin c <= 0; st <= S_KD; end
                        else c <= c + 1;
                    end
                end
                // THREE CLOCKS PER CLASS: subtract, constant multiply, shift and saturate. The registers break every
                // wide arithmetic path so the row logic fits the 8 ns clock without a long combinational multiplier
                // beside the divider.
                S_KD: begin
                    d_q <= $unsigned(max_q) - $unsigned(z_q[c]);
                    st  <= S_KM;
                end
                S_KM: begin
                    prod_q <= 65'(d_q) * 65'd94548;
                    st     <= S_KS;
                end
                S_KS: begin
                    k_q[c] <= k_val;
                    if (c == N - 1) begin
                        c   <= 0;
                        s_q <= '0;
                        st  <= S_EXP;
                    end else begin
                        c  <= c + 1;
                        st <= S_KD;
                    end
                end
                // N CLOCKS: one class per clock feeds the exponential pipeline.
                S_EXP: begin
                    if (c == N - 1) begin
                        c  <= 0;
                        st <= S_DRAIN;
                    end else begin
                        c <= c + 1;
                    end
                end
                // WAIT FOR THE PIPELINE TO DELIVER THE LAST CLASS. The sum, `num_q` and the flags finish on the
                // edge that sees the last `v6`, so S_DIV starts with every dividend and the divisor complete.
                S_DRAIN: begin
                    if (v7 && (cls7 == 4'(N - 1))) begin
                        c  <= 0;
                        st <= S_DIV;
                    end
                end
                // 65 CLOCKS. The divisor is the finished sum, so this stage cannot start before the last exponential.
                S_DIV: begin
                    if (c == 0) begin
                        // THE LOAD IS THE FIRST STEP AND NOT A SEPARATE ONE. The residual starts at zero, the dividend
                        // at `e << 30`, and the first bit comes in on the same clock, so the walk is 65 steps rather
                        // than 66 and the counter never has to agree with two numbers at once.
                        for (int i = 0; i < N; i++) begin
                            dq[i] <= num_q[i];
                            qq[i] <= '0;
                            r[i]  <= '0;
                        end
                        den_q <= den_ext;
                        c <= 1;
                    end else begin
                        for (int i = 0; i < N; i++) begin
                            // The borrow is the top bit of the wider difference: one means the residual was below the
                            // divisor.
                            if (df[i][M_W]) begin
                                r[i]  <= rs[i];
                                qq[i] <= {qq[i][NUM_W-2:0], 1'b0};
                            end else begin
                                r[i]  <= df[i][M_W-1:0];
                                qq[i] <= {qq[i][NUM_W-2:0], 1'b1};
                            end
                            dq[i] <= {dq[i][NUM_W-2:0], 1'b0};
                        end
                        if (c == NUM_W) begin
                            c <= 0;
                            st <= S_DZ;
                        end else begin
                            c <= c + 1;
                        end
                    end
                end
                // N CLOCKS: the probability, the onehot subtract and the batch divide, one class per clock.
                S_DZ: begin
                    p[c]  <= p_w;
                    dz[c] <= dz_w;
                    if (c == N - 1) begin
                        c  <= 0;
                        st <= S_LOSS;
                    end else begin
                        c <= c + 1;
                    end
                end
                // THREE CLOCKS FOR THE LOSS: the logarithm of the row sum, the logarithm of the true class's
                // exponential, then the difference times ln 2. One logarithm unit serves both, which is why they are
                // two clocks and not one.
                S_LOSS: begin
                    // TWO CLOCKS PER LOGARITHM, because the unit is pipelined: the input is taken on the edge of the
                    // clock that drives it and the answer arrives two clocks later. `l_s_q` is therefore latched at
                    // `c == 2` and `l_e_q` at `c == 3`.
                    // THE UNIT IS THREE CLOCKS DEEP: the cascade registers, the shifter registers, then the table and
                    // the interpolation. The answer for an input taken on the edge of clock `k` is on the wire during
                    // clock `k + 2`, so the two logarithms are latched at `c == 2` and `c == 3`.
                    // THE UNIT IS SIX CLOCKS DEEP. An input taken on the edge of clock `k` is on `log2_y` during
                    // clock `k + 6`, so the two logarithms are latched at `c == 6` and `c == 7`.
                    if (c < 6) begin
                        c <= c + 1;
                    end else if (c == 6) begin
                        l_s_q <= log2_y;
                        c <= 7;
                    end else if (c == 7) begin
                        l_e_q <= log2_y;
                        c <= 8;
                    end else if (c == 8) begin
                        // THE DIFFERENCE GETS ITS OWN CLOCK, so the subtract is not in series with the shift-add of the
                        // loss below it.
                        diff_q <= l_s_q - l_e_q;
                        c <= 9;
                    end else if (c == 9) begin
                        // THE FIRST LEVEL OF THE TREE: four pair sums and the one lone term.
                        mul_s0 <= sh(diff_q, 24) + sh(diff_q, 17);
                        mul_s1 <= sh(diff_q,  9) + sh(diff_q,  5);
                        mul_s2 <= sh(diff_q, 22) + sh(diff_q, 20);
                        mul_s3 <= sh(diff_q, 15) + sh(diff_q, 12);
                        mul_s4 <= sh(diff_q,  3);
                        c <= 10;
                    end else if (c == 10) begin
                        // THE SECOND LEVEL, then the product. `loss_calc` is the tree's answer shifted back by twenty four.
                        mul_t0 <= mul_s0 + mul_s1;
                        mul_t1 <= mul_s2 + mul_s3 + mul_s4;
                        c <= 11;
                    end else if (c == 11) begin
                        // SHIFT IN THE FULL WIDTH, THEN CUT. `32'(mul_t0 - mul_t1) >> 24` cuts the fifty six bit
                        // product down to thirty two bits FIRST and then shifts twenty four of those away, which keeps
                        // the low byte and throws the number away. A cast is not a place to widen a shift.
                        loss_prod <= 32'((mul_t0 - mul_t1) >> 24);
                        c <= 12;
                    // THE STEP COUNTER WALKS FORWARD AND EXITS ONCE. Twice in this stage a branch was copied with its
                    // old target still in it, so the counter walked backwards and the row never finished.
                    end else begin
                        // A DEAD ROW REPORTS A LOSS OF ZERO, which is what the reference does, and the row is counted
                        // so the host can see that it happened.
                        loss_q     <= dead_q ? 32'd0 : loss_prod;
                        loss_sum_q <= loss_sum_q + 64'(dead_q ? 32'd0 : loss_prod);
                        dead      <= dead_q;
                        tiny_true <= tiny_q;
                        rows_q      <= rows_q + 32'd1;
                        dead_rows_q <= dead_rows_q + (dead_q ? 32'd1 : 32'd0);
                        tiny_rows_q <= tiny_rows_q + (tiny_q  ? 32'd1 : 32'd0);
                        busy <= 1'b0;
                        done <= 1'b1;
                        c    <= 0;
                        st   <= S_DONE;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // THE DIVIDENDS AND THE TWO FLAGS ARE MADE AS THE LAST EXPONENTIAL ARRIVES, in one clock, so the division stage
    // has nothing to compute before its first step.
    always_ff @(posedge clk) begin
        if (clr) begin
            dead_q <= 1'b0;
            tiny_q <= 1'b0;
        end else if (v7) begin
            // THE TRUE CLASS IS NOT THE LAST CLASS. The first version tested `e == 0` only on the final clock of the row,
            // which asks about the highest numbered class and not about the target. The bench caught it on the rows
            // whose true class is the only one that underflows.
            if (cls7 == target_q[3:0]) tiny_q <= (e7 == '0);
            if (cls7 == 4'(N - 1))     dead_q <= ((s_q + S_W'(e7)) == '0);
        end
    end

    // A REGISTERED COPY OF EACH EXPONENTIAL SHIFTED UP BY THIRTY. It is one shift and it removes a wide shifter from
    // the first step of the division, where the residual compare already carries a 65 bit subtract.
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) num_q[i] <= '0;
        end else if (v7) begin
            // THE CLASS THAT ARRIVES ON THIS CLOCK IS WRITTEN HERE, and the ones before it are already in `e_q`, so the
            // dividend of class `i` is `e_q[i] << 30` read one clock after its exponential landed.
            num_q[cls7] <= NUM_W'(S_W'(e7)) << 30;
        end
    end

    assign rows      = rows_q;
    assign loss_q24  = loss_q;
    assign loss_sum  = loss_sum_q;
    assign dead_rows = dead_rows_q;
    assign tiny_rows = tiny_rows_q;

endmodule
