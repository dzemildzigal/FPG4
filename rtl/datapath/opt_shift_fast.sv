`timescale 1ns/1ps
// opt_shift_fast: pipelined 64-bit shift matching fpg4_pkg.shift_rn64 and rhe_shift64.
// Stage A0 captures the input and zero flags; A1 forms the magnitude and selects the base;
// A2 shifts by the high shift bits (multiples of 8); stage B shifts by the low three bits and
// decides the rounding bit. Stage C forms the 64-bit conditional increment in two 32-bit halves;
// stage D selects the upper half and applies the left-shift bit reversal.
// Left shifts run in the bit-reversed domain so one right barrel serves both directions.
// The result and done become valid six clocks after the start pulse; q stays until the next shift.
module opt_shift_fast (
    input  logic               clk,
    input  logic               clr,
    input  logic               start,
    input  logic [1:0]         mode,
    input  logic signed [63:0] v,
    input  logic signed [8:0]  s,
    output logic signed [63:0] q,
    output logic               busy,
    output logic               done
);

    function automatic logic [63:0] bitrev64(input logic [63:0] x);
        for (int i = 0; i < 64; i++) bitrev64[i] = x[63 - i];
    endfunction

    function automatic logic [63:0] abs64_z(input logic signed [63:0] x, input logic [7:0] z);
        logic [63:0] n;
        logic [7:0] m [0:7];
        logic [7:0] c;
        n = ~$unsigned(x);
        c[0] = x[63];
        c[1] = x[63] & z[0];
        c[2] = x[63] & z[0] & z[1];
        c[3] = x[63] & z[0] & z[1] & z[2];
        c[4] = x[63] & z[0] & z[1] & z[2] & z[3];
        c[5] = x[63] & z[0] & z[1] & z[2] & z[3] & z[4];
        c[6] = (x[63] & z[0] & z[1] & z[2]) & (z[3] & z[4] & z[5]);
        c[7] = ((x[63] & z[0] & z[1]) & (z[2] & z[3])) & (z[4] & z[5] & z[6]);
        m[0] = n[7:0]   + {7'd0, c[0]};
        m[1] = n[15:8]  + {7'd0, c[1]};
        m[2] = n[23:16] + {7'd0, c[2]};
        m[3] = n[31:24] + {7'd0, c[3]};
        m[4] = n[39:32] + {7'd0, c[4]};
        m[5] = n[47:40] + {7'd0, c[5]};
        m[6] = n[55:48] + {7'd0, c[6]};
        m[7] = n[63:56] + {7'd0, c[7]};
        abs64_z = x[63] ? {m[7], m[6], m[5], m[4], m[3], m[2], m[1], m[0]} : $unsigned(x);
    endfunction

    function automatic logic [63:0] rsh_fill(input logic [63:0] x, input logic fill,
                                             input int unsigned sh);
        logic [63:0] hi_mask;
        hi_mask = ~(64'hFFFF_FFFF_FFFF_FFFF >> sh);
        rsh_fill = (x >> sh) | (fill ? hi_mask : 64'd0);
    endfunction

    function automatic logic [63:0] por64(input logic [63:0] x);
        logic [63:0] r;
        r[0] = x[0];
        for (int i = 1; i < 64; i++) r[i] = r[i - 1] | x[i];
        por64 = r;
    endfunction

    // ---------------------------------------------------------------- stage A0 (input capture and zero flags)
    logic        left_a, fill_a, sign_a;
    logic [6:0]  n_a;
    logic [2:0]  hi_a, lo_a;
    logic [7:0]  z_a, byte_or_a, low7_a;

    always_comb begin
        sign_a = v[63];
        for (int k = 0; k < 8; k++) begin
            z_a[k]       = (v[k*8 +: 8] == 8'd0);
            byte_or_a[k] = (v[k*8 +: 8] != 8'd0);
            low7_a[k]    = |v[k*8 +: 7];
        end
        left_a = 1'b0;
        fill_a = 1'b0;
        n_a    = 7'd0;
        case (mode)
            2'd0: begin
                if (s >= 9'sd0) begin
                    left_a = 1'b1;
                    n_a    = (s > 9'sd62) ? 7'd62 : 7'(s);
                end else begin
                    logic [8:0] negs;
                    negs   = 9'd0 - s;
                    n_a    = (s == -9'sd63) ? 7'd62 : ((negs > 9'd63) ? 7'd62 : 7'(negs));
                end
            end
            2'd1: begin
                n_a    = (s[6:0] > 7'd62) ? 7'd62 : s[6:0];
                fill_a = v[63];
            end
            default: begin
                n_a    = 7'(s[5:0]);
            end
        endcase
        hi_a = n_a[5:3];
        lo_a = n_a[2:0];
    end

    logic [63:0] a0_v_q;
    logic [1:0]  a0_mode;
    logic        a0_left, a0_fill, a0_sign;
    logic [2:0]  a0_hi, a0_lo;
    logic [7:0]  a0_z, a0_byte_or, a0_low7;
    logic        a0_vld;

    always_ff @(posedge clk) begin
        if (clr) begin
            a0_vld <= 1'b0;
            a0_v_q <= 64'd0;
            a0_mode <= 2'd0; a0_left <= 1'b0; a0_fill <= 1'b0; a0_sign <= 1'b0;
            a0_hi <= 3'd0; a0_lo <= 3'd0; a0_z <= 8'd0;
            a0_byte_or <= 8'd0; a0_low7 <= 8'd0;
        end else begin
            a0_vld <= start;
            a0_v_q <= v;
            a0_mode <= mode;
            a0_left <= left_a;
            a0_fill <= fill_a;
            a0_sign <= sign_a;
            a0_hi <= hi_a;
            a0_lo <= lo_a;
            a0_z <= z_a;
            a0_byte_or <= byte_or_a;
            a0_low7 <= low7_a;
        end
    end

    // ---------------------------------------------------------------- stage A1 (magnitude and base selection)
    logic [63:0] mag1, work1, rev1;
    logic        last1, last_v1, sticky_hi1, sticky_lower_hi1, fill1;
    logic [1:0]  a1_mode;
    logic        a1_left, a1_fill, a1_sign;
    logic [2:0]  a1_hi, a1_lo;
    logic        a1_last_hi, a1_sticky_hi, a1_sticky_lower_hi;
    logic        a1_vld;
    logic [63:0] a1_work, a1_mag;

    always_comb begin
        mag1 = abs64_z(a0_v_q, a0_z);
        rev1 = bitrev64($unsigned(a0_v_q));
        case (a0_hi)
            3'd0: begin last_v1 = 1'b0; sticky_hi1 = 1'b0; sticky_lower_hi1 = 1'b0; end
            3'd1: begin last_v1 = a0_v_q[7];
                        sticky_hi1 = a0_byte_or[0];
                        sticky_lower_hi1 = a0_low7[0]; end
            3'd2: begin last_v1 = a0_v_q[15];
                        sticky_hi1 = a0_byte_or[0] | a0_byte_or[1];
                        sticky_lower_hi1 = a0_byte_or[0] | a0_low7[1]; end
            3'd3: begin last_v1 = a0_v_q[23];
                        sticky_hi1 = |a0_byte_or[2:0];
                        sticky_lower_hi1 = (|a0_byte_or[1:0]) | a0_low7[2]; end
            3'd4: begin last_v1 = a0_v_q[31];
                        sticky_hi1 = |a0_byte_or[3:0];
                        sticky_lower_hi1 = (|a0_byte_or[2:0]) | a0_low7[3]; end
            3'd5: begin last_v1 = a0_v_q[39];
                        sticky_hi1 = |a0_byte_or[4:0];
                        sticky_lower_hi1 = (|a0_byte_or[3:0]) | a0_low7[4]; end
            3'd6: begin last_v1 = a0_v_q[47];
                        sticky_hi1 = |a0_byte_or[5:0];
                        sticky_lower_hi1 = (|a0_byte_or[4:0]) | a0_low7[5]; end
            default: begin last_v1 = a0_v_q[55];
                        sticky_hi1 = |a0_byte_or[6:0];
                        sticky_lower_hi1 = (|a0_byte_or[5:0]) | a0_low7[6]; end
        endcase
        if (a0_mode == 2'd0) begin
            work1 = a0_left ? rev1 : mag1;
            case (a0_hi)
                3'd0: last1 = 1'b0;
                3'd1: last1 = mag1[7];
                3'd2: last1 = mag1[15];
                3'd3: last1 = mag1[23];
                3'd4: last1 = mag1[31];
                3'd5: last1 = mag1[39];
                3'd6: last1 = mag1[47];
                default: last1 = mag1[55];
            endcase
        end else begin
            work1 = $unsigned(a0_v_q);
            last1 = last_v1;
        end
        fill1 = (a0_mode == 2'd1) ? a0_sign : 1'b0;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            a1_vld <= 1'b0;
            a1_work <= 64'd0;
            a1_mode <= 2'd0; a1_left <= 1'b0; a1_fill <= 1'b0; a1_sign <= 1'b0;
            a1_hi <= 3'd0; a1_lo <= 3'd0;
            a1_last_hi <= 1'b0; a1_sticky_hi <= 1'b0; a1_sticky_lower_hi <= 1'b0;
            a1_mag <= 64'd0;
        end else begin
            a1_vld <= a0_vld;
            a1_work <= work1;
            a1_mode <= a0_mode;
            a1_left <= a0_left;
            a1_fill <= fill1;
            a1_sign <= a0_sign;
            a1_hi <= a0_hi;
            a1_lo <= a0_lo;
            a1_mag <= mag1;
            a1_sticky_hi <= sticky_hi1;
            a1_sticky_lower_hi <= sticky_lower_hi1;
        end
    end

    // ---------------------------------------------------------------- stage A2 (high shift)
    logic [63:0] b0a, b1a, b2a, a_d;
    logic        last_a2;
    always_comb begin
        b0a = a1_work;
        b1a = a1_hi[2] ? rsh_fill(b0a, a1_fill, 32) : b0a;
        b2a = a1_hi[1] ? rsh_fill(b1a, a1_fill, 16) : b1a;
        a_d = a1_hi[0] ? rsh_fill(b2a, a1_fill, 8)  : b2a;
        if (a1_mode == 2'd0) begin
            case (a1_hi)
                3'd0: last_a2 = 1'b0;
                3'd1: last_a2 = a1_mag[7];
                3'd2: last_a2 = a1_mag[15];
                3'd3: last_a2 = a1_mag[23];
                3'd4: last_a2 = a1_mag[31];
                3'd5: last_a2 = a1_mag[39];
                3'd6: last_a2 = a1_mag[47];
                default: last_a2 = a1_mag[55];
            endcase
        end else begin
            case (a1_hi)
                3'd0: last_a2 = 1'b0;
                3'd1: last_a2 = a1_work[7];
                3'd2: last_a2 = a1_work[15];
                3'd3: last_a2 = a1_work[23];
                3'd4: last_a2 = a1_work[31];
                3'd5: last_a2 = a1_work[39];
                3'd6: last_a2 = a1_work[47];
                default: last_a2 = a1_work[55];
            endcase
        end
    end

    // ---------------------------------------------------------------- stage A registers
    logic [63:0] a_q;
    logic [1:0]  mode_q;
    logic        left_q, sign_q, fill_q;
    logic [2:0]  lo_q;
    logic        last_hi_q, sticky_hi_q, sticky_lower_hi_q;
    logic        vld_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            vld_q <= 1'b0;
            a_q <= 64'd0;
            mode_q <= 2'd0; left_q <= 1'b0; sign_q <= 1'b0; fill_q <= 1'b0; lo_q <= 3'd0;
            last_hi_q <= 1'b0; sticky_hi_q <= 1'b0; sticky_lower_hi_q <= 1'b0;
        end else begin
            vld_q <= a1_vld;
            if (a1_vld) begin
                a_q <= a_d;
                mode_q <= a1_mode;
                left_q <= a1_left;
                sign_q <= a1_sign;
                fill_q <= a1_fill;
                lo_q <= a1_lo;
                last_hi_q <= last_a2;
                sticky_hi_q <= a1_sticky_hi;
                sticky_lower_hi_q <= a1_sticky_lower_hi;
            end
        end
    end

    // ---------------------------------------------------------------- stage B (low shift and round bit)
    logic [63:0] d0, d1, d2, b3;
    logic [5:0]  pa;
    logic        last_lo, sticky_lo, last_sel, sticky_sel, up_b, fill_b;
    always_comb begin
        fill_b = (mode_q == 2'd1) ? sign_q : 1'b0;
        d0 = a_q;
        d1 = lo_q[2] ? rsh_fill(d0, fill_b, 4) : d0;
        d2 = lo_q[1] ? rsh_fill(d1, fill_b, 2) : d1;
        b3 = lo_q[0] ? rsh_fill(d2, fill_b, 1) : d2;

        pa[0] = a_q[0];
        for (int i = 1; i < 6; i++) pa[i] = pa[i - 1] | a_q[i];
        last_lo = 1'b0;
        sticky_lo = 1'b0;
        case (lo_q)
            3'd0: begin last_lo = 1'b0;    sticky_lo = 1'b0; end
            3'd1: begin last_lo = a_q[0];  sticky_lo = 1'b0; end
            3'd2: begin last_lo = a_q[1];  sticky_lo = a_q[0]; end
            3'd3: begin last_lo = a_q[2];  sticky_lo = pa[1]; end
            3'd4: begin last_lo = a_q[3];  sticky_lo = pa[2]; end
            3'd5: begin last_lo = a_q[4];  sticky_lo = pa[3]; end
            3'd6: begin last_lo = a_q[5];  sticky_lo = pa[4]; end
            default: begin last_lo = a_q[6]; sticky_lo = pa[5]; end
        endcase
        if (lo_q == 3'd0) begin
            last_sel   = last_hi_q;
            sticky_sel = sticky_lower_hi_q;
        end else begin
            last_sel   = last_lo;
            sticky_sel = sticky_hi_q | sticky_lo;
        end
        up_b = last_sel && (sticky_sel || b3[0]);
    end

    logic [63:0] b3_q;
    logic [1:0]  mode_q2;
    logic        left_q2, sign_q2, last_sel_q2, up_q2, vld_b_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            b3_q       <= 64'd0;
            mode_q2    <= 2'd0;
            left_q2    <= 1'b0;
            sign_q2    <= 1'b0;
            last_sel_q2 <= 1'b0;
            up_q2      <= 1'b0;
            vld_b_q    <= 1'b0;
        end else begin
            vld_b_q <= vld_q;
            if (vld_q) begin
                b3_q        <= b3;
                mode_q2     <= mode_q;
                left_q2     <= left_q;
                sign_q2     <= sign_q;
                last_sel_q2 <= last_sel;
                up_q2       <= up_b;
            end
        end
    end

    // ---------------------------------------------------------------- stage C (two 32-bit adds in parallel)
    // The final result is base + inc, where inc is zero or one. The low 32 bits add inc; the high
    // 32 bits add one in parallel and keep both candidates. Carry out of the low half is an AND of
    // the low bits with inc, so the two halves do not form a 64-bit carry chain.
    logic [63:0] base_c;
    logic        inc_c;
    logic [31:0] lo_c, hi0_c, hi1_c;
    logic        carry_c, left_out_c;
    always_comb begin
        base_c = ((mode_q2 == 2'd0) && !left_q2 && sign_q2) ? ~b3_q : b3_q;
        if (mode_q2 == 2'd0)
            inc_c = left_q2 ? 1'b0 : (sign_q2 ^ last_sel_q2);
        else if (mode_q2 == 2'd1)
            inc_c = up_q2;
        else
            inc_c = 1'b0;
        lo_c      = base_c[31:0] + {31'd0, inc_c};
        carry_c   = inc_c && (&base_c[31:0]);
        hi0_c     = base_c[63:32];
        hi1_c     = base_c[63:32] + 32'd1;
        left_out_c = (mode_q2 == 2'd0) && left_q2;
    end

    logic [31:0] lo_q2, hi0_q2, hi1_q2;
    logic        carry_q2, left_out_q2, vld_c_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            lo_q2       <= 32'd0;
            hi0_q2      <= 32'd0;
            hi1_q2      <= 32'd0;
            carry_q2    <= 1'b0;
            left_out_q2 <= 1'b0;
            vld_c_q     <= 1'b0;
        end else begin
            vld_c_q <= vld_b_q;
            if (vld_b_q) begin
                lo_q2       <= lo_c;
                hi0_q2      <= hi0_c;
                hi1_q2      <= hi1_c;
                carry_q2    <= carry_c;
                left_out_q2 <= left_out_c;
            end
        end
    end

    // ---------------------------------------------------------------- stage D (final select and answer)
    logic [63:0] q_d;
    logic        vld_d_q;
    always_comb begin
        if (left_out_q2) q_d = bitrev64({hi0_q2, lo_q2});
        else             q_d = {carry_q2 ? hi1_q2 : hi0_q2, lo_q2};
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            q       <= 64'sd0;
            vld_d_q <= 1'b0;
        end else begin
            vld_d_q <= vld_c_q;
            if (vld_c_q) q <= $signed(q_d);
        end
    end

    assign busy = vld_d_q;
    assign done = vld_d_q;

endmodule
