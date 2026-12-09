`timescale 1ns/1ps

// log2_q24: `log2(x)` of a positive integer, in Q24. The last piece of the softmax, used only for the reported loss.
//
// WHAT IT IS, in the reference's own steps (`python/fixp_softmax.py : log2_q24`):
//
//     b = the position of the top bit of x            a cascade that halves the width six times
//     m = x scaled to [2^24, 2^25)                    a shift by (24 - b), left or right
//     idx = (m >> 16) - 256, w = (m >> 8) & 0xFF      the table index and the weight inside one step
//     log2(x) = (b << 24) + LOG2[idx] + ((LOG2[idx+1] - LOG2[idx]) * w >> 8)
//
// THE TABLE INCREASES, so the difference is positive and the interpolation runs UPWARDS. The exponential table in
// `exp2_rom` decreases and its difference is signed and negative. Two tables, two directions, and a block that shared
// one interpolator between them would be wrong in exactly one of them.
//
// SIX STAGES, AND EVERY ONE OF THEM CAME FROM A MEASUREMENT. The first version was combinational from `x` to `y` and
// the out of context synthesis reported 39.1 ns. Each stage below removed a measured fault of the one before it:
//
//   1  the cascade     | was built from sixty four bit comparators: 26 carry chains in one path
//   2  the shifter     | shared a clock with the cascade: 7.5 ns over the requirement
//   3  the table read  | fed the interpolation straight out of the block memory: 13.4 ns with 13 carry chains
//   4  the difference  | shared a clock with the multiply
//   5  the multiply    | twenty five by eight in one clock did not fit; here it is two halves of four bits
//   6  the answer      | the two thirty two bit adds, alone in the last clock
//
// A LOGARITHM THAT DOES NOT FIT A CLOCK DOES NOT NEED TO. The loss is a reported number: it never enters `dz` and no
// gradient waits for it. Six clocks of latency for two logarithms cost eleven clocks in a row of ninety nine, against
// an engine that spends a hundred and ninety nine clocks on an image.

module log2_q24 (
    input  logic        clk,
    input  logic [63:0] x,       // strictly positive
    output logic [31:0] y        // log2(x) in Q24, six clocks after `x`
);

    // ------------------------------------------------------------------ stage one: the top bit
    // THE CASCADE HALVES THE WIDTH INSTEAD OF COMPARING THE WHOLE WORD. The reference writes `v >= (1 << shift)` and
    // `v >>= shift`, which for a power of two is the same question as "is any bit at or above `shift` set". Written
    // as the comparison, Vivado builds a sixty four bit subtractor for each of the six steps.
    logic        g32, g16, g8, g4, g2, g1;
    logic [31:0] w1;
    logic [15:0] w2;
    logic [7:0]  w3v;
    logic [3:0]  w4v;
    logic [1:0]  w5v;
    logic [5:0]  b;

    assign g32 = |x[63:32];
    assign w1  = g32 ? x[63:32] : x[31:0];
    assign g16 = |w1[31:16];
    assign w2  = g16 ? w1[31:16] : w1[15:0];
    assign g8  = |w2[15:8];
    assign w3v = g8 ? w2[15:8] : w2[7:0];
    assign g4  = |w3v[7:4];
    assign w4v = g4 ? w3v[7:4] : w3v[3:0];
    assign g2  = |w4v[3:2];
    assign w5v = g2 ? w4v[3:2] : w4v[1:0];
    assign g1  = w5v[1];

    assign b = {5'd0, g32} * 6'd32
             + {5'd0, g16} * 6'd16
             + {5'd0, g8}  * 6'd8
             + {5'd0, g4}  * 6'd4
             + {5'd0, g2}  * 6'd2
             + {5'd0, g1};

    logic [63:0] x_q;
    logic [5:0]  b_q;
    always_ff @(posedge clk) begin
        x_q <= x;
        b_q <= b;
    end

    // ------------------------------------------------------------------ stage two: the mantissa
    logic [63:0] m;
    always_comb begin
        if (b_q >= 6'd24) m = x_q >> (b_q - 6'd24);
        else              m = x_q << (6'd24 - b_q);
    end

    // THE INDEX IS THE FRACTION BITS AND NOT THE MANTISSA'S TOP BITS. `m` sits in `[2^24, 2^25)`, so `m[24]` is
    // always one and the reference's `idx = (m >> 16) - 256` is exactly `m[23:16]`.
    logic [8:0] idx_r, idx1_r;
    logic [7:0] w_r;
    logic [5:0] b_r;
    always_ff @(posedge clk) begin
        idx_r  <= {1'b0, m[23:16]};
        idx1_r <= {1'b0, m[23:16]} + 9'd1;
        w_r    <= m[15:8];
        b_r    <= b_q;
    end

    // ------------------------------------------------------------------ stage three: the table read
    logic [24:0] t0, t1;
    log2_rom u_lo (.i(idx_r),  .q(t0));
    log2_rom u_hi (.i(idx1_r), .q(t1));

    logic [25:0] diff_r;
    logic [24:0] t0_r;
    logic [7:0]  w_r2;
    logic [5:0]  b_r2;
    always_ff @(posedge clk) begin
        diff_r <= {1'b0, t1} - {1'b0, t0};
        t0_r   <= t0;
        w_r2   <= w_r;
        b_r2   <= b_r;
    end

    // ------------------------------------------------------------------ stage four: the multiply, in halves
    // TWENTY FIVE BY EIGHT IN ONE CLOCK WAS 11.272 ns ON ITS OWN, with eleven carry chains in the path. Two four bit
    // halves are about half the depth each and they run in parallel, so this stage is one four bit multiply.
    logic [30:0] p_lo, p_hi;
    logic [24:0] t0_r2;
    logic [5:0]  b_r3;
    always_ff @(posedge clk) begin
        p_lo   <= diff_r * w_r2[3:0];
        p_hi   <= diff_r * w_r2[7:4];
        t0_r2  <= t0_r;
        b_r3   <= b_r2;
    end

    // ------------------------------------------------------------------ stage five: join the halves
    logic [34:0] prod_r;
    logic [24:0] t0_r3;
    logic [5:0]  b_r4;
    always_ff @(posedge clk) begin
        prod_r <= {4'd0, p_lo} + ({4'd0, p_hi} << 4);
        t0_r3  <= t0_r2;
        b_r4   <= b_r3;
    end

    // ------------------------------------------------------------------ stage six: the answer
    always_ff @(posedge clk) begin
        y <= (32'(b_r4) << 24) + 32'({7'd0, t0_r3}) + 32'(prod_r >> 8);
    end

endmodule
