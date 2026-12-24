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
// EIGHT STAGES, AND EVERY ONE OF THEM CAME FROM A MEASUREMENT. The first version was combinational from `x` to `y` and
// the out of context synthesis reported 39.1 ns. Each stage below removed a measured fault of the one before it:
//
//   1  the cascade     | was built from sixty four bit comparators: 26 carry chains in one path
//   2  coarse shift    | the variable mantissa shift was split into a multiple-of-four stage
//   3  fine shift/idx  | a 0..3 shift feeds the table index and interpolation weight (two stages)
//   4  the table read  | fed the interpolation straight out of the block memory: 13.4 ns with 13 carry chains
//   5  partial product | each 17 by 4 multiply is split into two 17 by 2 multiplies
//   6  combine halves  | the two 17 by 2 products join into the 21 bit p_lo and p_hi values
//   7  join and answer | the product join and the two thirty two bit adds share the last clock
//
// A LOGARITHM THAT DOES NOT FIT A CLOCK DOES NOT NEED TO. The loss is a reported number: it never enters `dz` and no
// gradient waits for it. Eight clocks of latency for two logarithms cost fourteen clocks in the loss stage.

module log2_q24 #(
    parameter bit PIPE12 = 1'b0
)(
    input  logic        clk,
    input  logic [63:0] x,       // strictly positive
    output logic [31:0] y        // log2(x) in Q24, eight clocks after `x` (twelve when PIPE12)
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

    assign b = {g32, g16, g8, g4, g2, g1};

    logic [5:0]  b_q;
    logic [63:0] x_s2;
    generate
        if (!PIPE12) begin : g_s1_8
            logic [63:0] x_q;
            always_ff @(posedge clk) begin
                x_q <= x;
                b_q <= b;
            end
            assign x_s2 = x_q;
        end else begin : g_s1_12
            logic [63:0] x_q1, x_q2, x_q3, x_q4, x_q5;
            logic [31:0] w1_q;
            logic [15:0] w2_q;
            logic [7:0]  w3_q;
            logic [3:0]  w4_q;
            logic g32_q1, g16_q1, g8_q1, g4_q1;
            logic g32_q2, g16_q2, g8_q2;
            logic g32_q3, g16_q3;
            logic g32_q4;
            logic [15:0] w2_c;
            logic [7:0]  w3_c;
            logic [3:0]  w4_c;
            logic [1:0]  w5_c;
            logic g16_c, g8_c, g4_c, g2_c, g1_c;
            assign g16_c = |w1_q[31:16];
            assign w2_c  = g16_c ? w1_q[31:16] : w1_q[15:0];
            assign g8_c  = |w2_q[15:8];
            assign w3_c  = g8_c ? w2_q[15:8] : w2_q[7:0];
            assign g4_c  = |w3_q[7:4];
            assign w4_c  = g4_c ? w3_q[7:4] : w3_q[3:0];
            assign g2_c  = |w4_q[3:2];
            assign w5_c  = g2_c ? w4_q[3:2] : w4_q[1:0];
            assign g1_c  = w5_c[1];
            always_ff @(posedge clk) begin
                x_q1   <= x;
                w1_q   <= w1;
                g32_q1 <= g32;
            end
            always_ff @(posedge clk) begin
                x_q2   <= x_q1;
                w2_q   <= w2_c;
                g16_q1 <= g16_c;
                g32_q2 <= g32_q1;
            end
            always_ff @(posedge clk) begin
                x_q3   <= x_q2;
                w3_q   <= w3_c;
                g8_q1  <= g8_c;
                g16_q2 <= g16_q1;
                g32_q3 <= g32_q2;
            end
            always_ff @(posedge clk) begin
                x_q4   <= x_q3;
                w4_q   <= w4_c;
                g4_q1  <= g4_c;
                g8_q2  <= g8_q1;
                g16_q3 <= g16_q2;
                g32_q4 <= g32_q3;
            end
            always_ff @(posedge clk) begin
                x_q5 <= x_q4;
                b_q  <= {g32_q4, g16_q3, g8_q2, g4_q1, g2_c, g1_c};
            end
            assign x_s2 = x_q5;
        end
    endgenerate

    // ------------------------------------------------------------------ stage two: the mantissa, split in two
    // The variable shift was the worst path (7.101 ns): b_q fed a six-bit barrel shift and the
    // ROM address. This version splits the shift into a multiple-of-four stage and a 0..3
    // stage; the multiply uses two pipeline stages, so the default latency is eight clocks.
    logic        left_c;
    logic [5:0]  mag_c;
    logic [63:0] x_mid_c;
    logic [63:0] xl_lo, xr_lo, xl_hi, xr_hi;
    always_comb begin
        if (b_q >= 6'd24) begin
            left_c = 1'b0;
            mag_c  = b_q - 6'd24;
        end else begin
            left_c = 1'b1;
            mag_c  = 6'd24 - b_q;
        end
        case (mag_c[3:2])
            2'd0:    xl_lo = x_s2;
            2'd1:    xl_lo = x_s2 << 4;
            2'd2:    xl_lo = x_s2 << 8;
            default: xl_lo = x_s2 << 12;
        endcase
        case (mag_c[3:2])
            2'd0:    xr_lo = x_s2;
            2'd1:    xr_lo = x_s2 >> 4;
            2'd2:    xr_lo = x_s2 >> 8;
            default: xr_lo = x_s2 >> 12;
        endcase
        case (mag_c[5:4])
            2'd0:    xl_hi = xl_lo;
            2'd1:    xl_hi = xl_lo << 16;
            2'd2:    xl_hi = xl_lo << 32;
            default: xl_hi = xl_lo << 48;
        endcase
        case (mag_c[5:4])
            2'd0:    xr_hi = xr_lo;
            2'd1:    xr_hi = xr_lo >> 16;
            2'd2:    xr_hi = xr_lo >> 32;
            default: xr_hi = xr_lo >> 48;
        endcase
        x_mid_c = left_c ? xl_hi : xr_hi;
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

    // Stage three now takes two clocks: first the 0/2 shift, then the 0/1
    // shift and direction select. Only the eighteen-bit window that feeds
    // the index and weight is registered; the full sixty-four-bit mantissa
    // is never rebuilt.
    logic [17:0] mid_c, mid_q;
    always_comb begin
        if (!left_q) begin
            mid_c = lo_q[1] ? x_mid_q[26:9] : x_mid_q[24:7];
        end else begin
            mid_c = lo_q[1] ? x_mid_q[22:5] : x_mid_q[24:7];
        end
    end
    logic       left_q2;
    logic       lo0_q2;
    logic [5:0] b_mid_q2;
    always_ff @(posedge clk) begin
        mid_q    <= mid_c;
        left_q2  <= left_q;
        lo0_q2   <= lo_q[0];
        b_mid_q2 <= b_mid_q;
    end
    logic [15:0] mfin_c;
    always_comb begin
        for (int k = 8; k < 24; k++) begin
            if (!lo0_q2)      mfin_c[k-8] = mid_q[k-7];
            else if (left_q2) mfin_c[k-8] = mid_q[k-8];
            else              mfin_c[k-8] = mid_q[k-6];
        end
    end
    // THE INDEX IS THE FRACTION BITS AND NOT THE MANTISSA'S TOP BITS. `m` sits in `[2^24, 2^25)`, so `m[24]` is
    // always one and the reference's `idx = (m >> 16) - 256` is exactly `m[23:16]`.
    // The block ROM samples the index in the same clock that captures the interpolation weight.
    logic [7:0]  w_a;
    logic [5:0]  b_a;
    always_ff @(posedge clk) begin
        w_a <= mfin_c[7:0];
        b_a <= b_mid_q2;
    end

    // ------------------------------------------------------------------ stage four: the table read
    logic [41:0] pair_w;
    log2_pair_rom_sync u_pair (.clk(clk), .i(mfin_c[15:8]), .q(pair_w));

    // The pair ROM already holds the 17-bit increment, so the table stage has no subtract.
    // One fabric register follows the block ROM to shorten the path into the multiplier.
    logic [16:0] diff_r;
    logic [24:0] t0_r;
    logic [7:0]  w_r;
    logic [5:0]  b_r;
    always_ff @(posedge clk) begin
        diff_r <= pair_w[41:25];
        t0_r   <= pair_w[24:0];
        w_r    <= w_a;
        b_r    <= b_a;
    end

    // ------------------------------------------------------------------ stage five: partial products
    // TWENTY FIVE BY EIGHT IN ONE CLOCK WAS 11.272 ns ON ITS OWN. Two four bit halves reduced that stage to
    // 4.300 ns at the 8.000 ns probe, and the 17 by 4 multiply still missed 4.000 ns by 0.300 ns. Each 17 by 4
    // multiply now runs as two 17 by 2 partial products; the next stage joins the two partial products.
    logic [18:0] pl_lo, pl_hi, ph_lo, ph_hi;
    logic [31:0] base_r;
    always_ff @(posedge clk) begin
        pl_lo  <= diff_r * w_r[1:0];
        pl_hi  <= diff_r * w_r[3:2];
        ph_lo  <= diff_r * w_r[5:4];
        ph_hi  <= diff_r * w_r[7:6];
        base_r <= (32'(b_r) << 24) + 32'({7'd0, t0_r});
    end

    // ------------------------------------------------------------------ stage six: join each pair
    logic [20:0] p_lo, p_hi;
    logic [31:0] base_r2;
    always_ff @(posedge clk) begin
        p_lo    <= {2'b0, pl_lo} + {2'b0, pl_hi, 2'b0};
        p_hi    <= {2'b0, ph_lo} + {2'b0, ph_hi, 2'b0};
        base_r2 <= base_r;
    end

    // ------------------------------------------------------------------ stage seven: join the halves and answer
    // The joined product is (p_lo + (p_hi << 4)) >> 8. Split out the low byte carry and add
    // the three remaining operands with one carry-save level and one 32-bit adder, so the
    // path has one carry chain and not two.
    logic [4:0]  lo4_sum;
    logic        lo_carry;
    logic [31:0] csa_x, csa_y, csa_z, csa_s, csa_c, y_next;
    always_comb begin
        lo4_sum = {1'b0, p_lo[7:4]} + {1'b0, p_hi[3:0]};
        lo_carry = lo4_sum[4];
        csa_x = base_r2;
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
