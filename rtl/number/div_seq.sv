`timescale 1ns/1ps

// div_seq: an exact integer division, one quotient bit per clock. The reciprocal of softmax, bit for bit.
//
// WHY A REAL DIVISION AND NOT A RECIPROCAL TABLE. Softmax needs `p = (e << 30) / s` and the training record compares
// every bit of `p`, because `dz = p - onehot` feeds the whole backward chain. A reciprocal computed as
// `floor(2^60 / s)` and then multiplied gives the wrong floor on the values where `e * 2^30 / s` sits just below an
// integer, and no argument says how often that happens. A divider is exact by construction, so the bench proves the
// block instead of proving an approximation's error bound.
//
// WHY THE CLOCKS ARE FREE. One row per image, sixty one clocks per row, and the engine spends about two hundred
// clocks on an image. The division hides behind the next image's arithmetic, so the choice costs nothing that anyone
// can measure, and it buys exactness. A faster reciprocal that needs a correction step is a second thing to prove
// and a second thing to be wrong, on the one value that everything downstream depends on.
//
// HOW IT WORKS. Restoring division: the remainder `r` shifts left by one and takes the top bit of what is left of the
// dividend; if `r` is at least the divisor, subtract and set a quotient bit. `r` is one bit wider than the divisor so
// the comparison cannot overflow. `N` steps, one per dividend bit.
//
// THE WIDTHS ARE THE CALLER'S, AND THE DIVIDEND WIDTH COMES FROM THE LARGEST OPERAND AND NOT FROM THE QUOTIENT.
// The default is the softmax's: `e` is at most the row sum, so it is at most `10 * 2^30`, and `e << 30` therefore
// reaches `10 * 2^60`, which is SIXTY FOUR bits. The divisor is 34 bits because the row sum is at most `10 * 2^30`.
// The quotient fits 31 bits, and the upper bits of `q` are zero, which the gate checks rather than assumes.
//
// The first version of this module declared the dividend as 61 bits, reasoning from the quotient's size. Every vector
// whose numerator passed 2^61 lost its top bits without a warning, and the block answered a smaller number's
// quotient. That is fault 78 of `docs/rtl-plan.md`.

module div_seq #(
    parameter int N = 64,          // dividend width, from the largest numerator and not from the quotient
    parameter int M = 34           // divisor width
)(
    input  logic          clk,
    input  logic          start,   // one clock: load `num` and `den` and run
    input  logic [N-1:0]  num,
    input  logic [M-1:0]  den,
    output logic [N-1:0]  q,       // floor(num / den), upper bits zero when the quotient is narrow
    output logic [M-1:0]  rem,     // num mod den
    output logic          busy,
    output logic          done      // one clock, one after the last step
);

    logic [M:0]   r;               // the remainder, one bit wider than the divisor
    logic [M:0]   rs;              // the shifted-in candidate
    logic [N-1:0] dq;              // what is left of the dividend
    logic [N-1:0] qq;
    int           i;

    assign rs = {r[M-1:0], dq[N-1]};

    always_ff @(posedge clk) begin
        if (start) begin
            r    <= '0;
            dq   <= num;
            qq   <= '0;
            i    <= 0;
            busy <= 1'b1;
            done <= 1'b0;
        end else if (busy) begin
            if (rs >= {1'b0, den}) begin
                r  <= rs - {1'b0, den};
                qq <= {qq[N-2:0], 1'b1};
            end else begin
                r  <= rs;
                qq <= {qq[N-2:0], 1'b0};
            end
            dq <= {dq[N-2:0], 1'b0};
            i  <= i + 1;
            // THE LAST STEP IS THE ONE THAT RETIRES THE JOB. Nineteen steps and Twenty steps both look plausible if
            // the counter is compared one place out, and the difference is a quotient short by one bit, so the bench
            // checks the step count as well as the answer.
            if (i == N - 1) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end else begin
            done <= 1'b0;
        end
    end

    assign q   = qq;
    assign rem = r[M-1:0];

endmodule
