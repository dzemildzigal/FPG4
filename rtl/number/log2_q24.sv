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
//   2  coarse shift    | the variable mantissa shift was split into a multiple-of-four stage
//   3  fine shift/idx  | a 0..3 shift feeds the table index and interpolation weight
//   4  the table read  | fed the interpolation straight out of the block memory: 13.4 ns with 13 carry chains
//   5  the multiply    | twenty five by eight in one clock did not fit; here it is two halves of four bits
//   6  join and answer | the product join and the two thirty two bit adds share the last clock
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

    // ------------------------------------------------------------------ stage two: the mantissa, split in two
    // The variable shift was the worst path (7.101 ns): b_q fed a six-bit barrel shift and the
    // ROM address. This version splits the shift into a multiple-of-four stage and a 0..3
    // stage, and merges the product join with the final answer so the latency stays six clocks.
    logic        left_c;
    logic [5:0]  mag_c;
    logic [63:0] x_mid_c;
    always_comb begin
        if (b_q >= 6'd24) begin
            left_c = 1'b0;
            mag_c  = b_q - 6'd24;
        end else begin
            left_c = 1'b1;
            mag_c  = 6'd24 - b_q;
        end
        x_mid_c = x_q;
        if (left_c) begin
            if (mag_c[5]) x_mid_c = x_mid_c << 32;
            if (mag_c[4]) x_mid_c = x_mid_c << 16;
            if (mag_c[3]) x_mid_c = x_mid_c << 8;
            if (mag_c[2]) x_mid_c = x_mid_c << 4;
        end else begin
            if (mag_c[5]) x_mid_c = x_mid_c >> 32;
            if (mag_c[4]) x_mid_c = x_mid_c >> 16;
            if (mag_c[3]) x_mid_c = x_mid_c >> 8;
            if (mag_c[2]) x_mid_c = x_mid_c >> 4;
        end
    end

    logic [63:0] x_mid_q;
    logic [1:0]  lo_q;
    logic        left_q;
    logic [5:0]  b_mid_q;
    always_ff @(posedge clk) begin
        x_mid_q <= x_mid_c;
        lo_q    <= mag_c[1:0];
        left_q  <= left_c;
        b_mid_q <= b_q;
    end

    logic [63:0] m;
    always_comb begin
        m = x_mid_q;
        if (left_q) begin
            if (lo_q[1]) m = m << 2;
            if (lo_q[0]) m = m << 1;
        end else begin
            if (lo_q[1]) m = m >> 2;
            if (lo_q[0]) m = m >> 1;
        end
    end

    // THE INDEX IS THE FRACTION BITS AND NOT THE MANTISSA'S TOP BITS. `m` sits in `[2^24, 2^25)`, so `m[24]` is
    // always one and the reference's `idx = (m >> 16) - 256` is exactly `m[23:16]`.
    logic [7:0] idx_r, w_r;
    logic [5:0] b_r;
    always_ff @(posedge clk) begin
        idx_r <= m[23:16];
        w_r   <= m[15:8];
        b_r   <= b_mid_q;
    end

    // ------------------------------------------------------------------ stage three: the table read
    logic [41:0] pair_w;
    logic [16:0] diff_w;
    logic [24:0] t0_w;
    log2_pair_rom u_pair (.i(idx_r), .q(pair_w));
    assign diff_w = pair_w[41:25];
    assign t0_w   = pair_w[24:0];

    // The pair ROM already holds the 17-bit increment, so the table stage has no subtract.
    logic [16:0] diff_r;
    logic [24:0] t0_r;
    logic [7:0]  w_r2;
    logic [5:0]  b_r2;
    always_ff @(posedge clk) begin
        diff_r <= diff_w;
        t0_r   <= t0_w;
        w_r2   <= w_r;
        b_r2   <= b_r;
    end

    // ------------------------------------------------------------------ stage four: the multiply, in halves
    // TWENTY FIVE BY EIGHT IN ONE CLOCK WAS 11.272 ns ON ITS OWN, with eleven carry chains in the path. Two four bit
    // halves are about half the depth each and they run in parallel, so this stage is one four bit multiply.
    logic [20:0] p_lo, p_hi;
    logic [31:0] base_r;
    always_ff @(posedge clk) begin
        p_lo   <= diff_r * w_r2[3:0];
        p_hi   <= diff_r * w_r2[7:4];
        base_r <= (32'(b_r2) << 24) + 32'({7'd0, t0_r});
    end

    // ------------------------------------------------------------------ stage six: join the halves and answer
    // The joined product is (p_lo + (p_hi << 4)) >> 8. Split out the low byte carry and add
    // the three remaining operands with one carry-save level and one 32-bit adder, so the
    // path has one carry chain and not two.
    logic [4:0]  lo4_sum;
    logic        lo_carry;
    logic [31:0] csa_x, csa_y, csa_z, csa_s, csa_c, y_next;
    always_comb begin
        lo4_sum = {1'b0, p_lo[7:4]} + {1'b0, p_hi[3:0]};
        lo_carry = lo4_sum[4];
        csa_x = base_r;
        csa_y = {19'd0, p_lo[20:8]};
        csa_z = {15'd0, p_hi[20:4]};
        csa_s = csa_x ^ csa_y ^ csa_z;
        csa_c = (csa_x & csa_y) | (csa_x & csa_z) | (csa_y & csa_z);
        y_next = csa_s + {csa_c[30:0], lo_carry};
    end

    always_ff @(posedge clk) begin
        y <= y_next;
    end

endmodule
