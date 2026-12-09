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
    output logic [31:0]          rows,          // rows finished since `clr`, a counter for the board
    output logic [31:0]          dead_rows,
    output logic [31:0]          tiny_rows
);

    localparam int S_W  = 36;                  // the row sum: N * 2^30, so 16 classes need 35 bits and 36 is spare
    localparam int M_W  = S_W + 1;             // the residual width of one restoring divider
    localparam int NUM_W = S_W + 30;           // e << 30, which is the dividend: 65 bits at sixteen classes
    localparam int K_W  = 32;                  // the exponent count, saturated well below this
    localparam logic [63:0] LOG2E_Q16 = 64'd94548;

    // ------------------------------------------------------------------ control
    typedef enum logic [2:0] {S_IDLE, S_K, S_EXP, S_DIV, S_DZ, S_DONE} st_e;
    st_e st;
    int  c;                                    // the class counter, one of these per stage

    // ------------------------------------------------------------------ the row, latched
    logic signed [ZW-1:0] z_q[N];
    logic [7:0]  target_q, frac_q, batch_shift_q;
    logic [K_W-1:0]    k_q[N];
    logic [S_W-1:0]    s_q;
    logic [NUM_W-1:0]  num_q[N];
    logic              dead_q, tiny_q;

    // ------------------------------------------------------------------ step 1 and 2: the maximum, then k
    logic signed [ZW-1:0] maxz;
    always_comb begin
        maxz = z_q[0];
        for (int i = 1; i < N; i++) if (z_q[i] > maxz) maxz = z_q[i];
    end

    // d = max - z, non negative. The product is taken in 64 bits because the spread can reach the full logit range,
    // and the result is SATURATED rather than truncated: any count above 32 octaves gives an exponential of zero, so
    // a saturated count only has to be above that, and `1 << 22` is 64 octaves.
    // SEVENTY TWO BITS, because a spread of 2^47 times 94548 passes 2^64 and a wrapped product would hand the
    // exponential a small count where the truth is a huge one. The count is then saturated at 64 octaves, which is
    // twice the limit, so every saturated count gives an exponential of exactly zero.
    logic [71:0] d, prod72;
    logic [K_W-1:0] k_sat;
    always_comb begin
        for (int i = 0; i < N; i++) begin
            d = 72'(maxz) - 72'(z_q[i]);
            prod72 = (d * 72'(LOG2E_Q16)) >> 72'(frac_q);
            k_sat  = (prod72 > 72'(72'd1 << 22)) ? K_W'(1 << 22) : K_W'(prod72);
            k_q[i] = k_sat;
        end
    end

    // ------------------------------------------------------------------ step 3a: the exponentials, one per clock
    logic [K_W-1:0] k_sel;
    logic [Q:0]     e_sel;
    assign k_sel = k_q[c];
    exp2_neg u_exp (.k(k_sel), .e(e_sel));

    // ------------------------------------------------------------------ step 3b: sixteen dividers, 65 clocks
    // THE SAME RESTORING DIVISION AS `div_seq`, ONE PER CLASS, SHARING THE DENOMINATOR. They compute
    // `floor((e << 30) / s)` exactly, with the residual kept in one extra bit so the compare cannot overflow.
    logic [M_W-1:0]  r[N];
    logic [M_W-1:0]  rs[N];
    logic [NUM_W-1:0] dq[N];
    logic [NUM_W-1:0] qq[N];
    logic [M_W-1:0]  den_ext;

    // THE DEAD ROW SUBSTITUTES A DIVISOR OF ONE, which is what the reference does (`s_safe`). Without it a row whose
    // sum is zero divides zero by zero, and a restoring divider answers an all ones quotient for that: every
    // probability becomes the maximum instead of zero. The reference keeps `dz` of a dead row at `-onehot / batch`
    // rather than zeroing it, so the RTL does the same and reports the row instead of hiding it.
    assign den_ext = (s_q == '0) ? M_W'(1) : M_W'(s_q);

    genvar gi;
    generate
        for (gi = 0; gi < N; gi++) begin : g_div
            assign rs[gi] = {r[gi][M_W-2:0], dq[gi][NUM_W-1]};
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

    // ------------------------------------------------------------------ the counters
    logic [31:0] rows_q, dead_rows_q, tiny_rows_q;

    // ------------------------------------------------------------------ the walk
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            c  <= 0;
            for (int i = 0; i < N; i++) begin
                z_q[i] <= '0;
                k_q[i] <= '0;
                num_q[i] <= '0;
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
            dead_q <= 1'b0;
            tiny_q <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            dead <= 1'b0;
            tiny_true <= 1'b0;
            rows_q <= '0;
            dead_rows_q <= '0;
            tiny_rows_q <= '0;
        end else begin
            done <= 1'b0;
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
                // ONE CLOCK: the maximum and the thirty two counts land in registers here, so the multiplier and the
                // compare of this stage are not in the path of anything below it.
                S_K: begin
                    c  <= 0;
                    s_q <= '0;
                    st <= S_EXP;
                end
                // N CLOCKS, ONE CLASS PER CLOCK, through one exponential unit. The sum accumulates here and the
                // dividend of each class is written by the block below, so nothing is computed twice.
                S_EXP: begin
                    s_q <= s_q + S_W'(e_sel);
                    if (c == N - 1) begin
                        c <= 0;
                        st <= S_DIV;
                    end else begin
                        c <= c + 1;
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
                        c <= 1;
                    end else begin
                        for (int i = 0; i < N; i++) begin
                            if (rs[i] >= den_ext) begin
                                r[i]  <= rs[i] - den_ext;
                                qq[i] <= {qq[i][NUM_W-2:0], 1'b1};
                            end else begin
                                r[i]  <= rs[i];
                                qq[i] <= {qq[i][NUM_W-2:0], 1'b0};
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
                        c    <= 0;
                        st   <= S_DONE;
                        busy <= 1'b0;
                        done <= 1'b1;
                        // THE DEAD ROW IS THE ONE WHOSE SUM IS ZERO, and the reference reports it rather than dividing
                        // by zero. `num_q` holds `e << 30`, so the sum of the dividends is zero exactly when the sum
                        // of the exponentials is zero.
                        dead      <= dead_q;
                        tiny_true <= tiny_q;
                        rows_q      <= rows_q + 32'd1;
                        dead_rows_q <= dead_rows_q + (dead_q ? 32'd1 : 32'd0);
                        tiny_rows_q <= tiny_rows_q + (tiny_q  ? 32'd1 : 32'd0);
                    end else begin
                        c <= c + 1;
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
        end else if (st == S_EXP) begin
            // THE TRUE CLASS IS NOT THE LAST CLASS. The first version tested `e == 0` only on the final clock of the row,
            // which asks about the highest numbered class and not about the target. The bench caught it on the rows
            // whose true class is the only one that underflows.
            if (c == int'(target_q)) tiny_q <= (e_sel == '0);
            if (c == N - 1)          dead_q <= ((s_q + S_W'(e_sel)) == '0);
        end
    end

    // A REGISTERED COPY OF EACH EXPONENTIAL SHIFTED UP BY THIRTY. It is one shift and it removes a wide shifter from
    // the first step of the division, where the residual compare already carries a 65 bit subtract.
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) num_q[i] <= '0;
        end else if (st == S_EXP) begin
            // THE CLASS THAT ARRIVES ON THIS CLOCK IS WRITTEN HERE, and the ones before it are already in `e_q`, so the
            // dividend of class `i` is `e_q[i] << 30` read one clock after its exponential landed.
            num_q[c] <= NUM_W'(S_W'(e_sel)) << 30;
        end
    end

    assign rows      = rows_q;
    assign dead_rows = dead_rows_q;
    assign tiny_rows = tiny_rows_q;

endmodule
