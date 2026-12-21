`timescale 1ns/1ps
// opt_shift_fast: two-stage 64-bit shift matching fpg4_pkg.shift_rn64 and rhe_shift64.
// Stage A shifts by the high shift bits (multiples of 8); stage B shifts by the low three bits.
// Left shifts run in the bit-reversed domain so one right barrel serves both directions.
// The result and done become valid two clocks after the start pulse; q stays until the next shift.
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

    function automatic logic [63:0] abs64(input logic signed [63:0] x);
        abs64 = x[63] ? (~$unsigned(x) + 64'd1) : $unsigned(x);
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

    // ---------------------------------------------------------------- stage A (input side)
    logic [63:0] mag_v, por_v, work_a, a_d;
    logic        left_a, fill_a, sign_a;
    logic [6:0]  n_a;
    logic [2:0]  hi_a, lo_a;
    logic        last_hi_a, sticky_hi_a, sticky_lower_hi_a, last_mag_hi_a;
    logic [63:0] b0a, b1a, b2a;
    always_comb begin
        sign_a = v[63];
        mag_v  = abs64(v);
        por_v  = por64($unsigned(v));
        left_a = 1'b0;
        fill_a = 1'b0;
        work_a = $unsigned(v);
        n_a    = 7'd0;
        case (mode)
            2'd0: begin
                if (s >= 9'sd0) begin
                    left_a = 1'b1;
                    work_a = bitrev64($unsigned(v));
                    n_a    = (s > 9'sd62) ? 7'd62 : 7'(s);
                end else begin
                    logic [8:0] negs;
                    negs   = 9'd0 - s;
                    n_a    = (s == -9'sd63) ? 7'd62 : ((negs > 9'd63) ? 7'd62 : 7'(negs));
                    work_a = mag_v;
                end
            end
            2'd1: begin
                n_a    = (s[6:0] > 7'd62) ? 7'd62 : s[6:0];
                work_a = $unsigned(v);
                fill_a = v[63];
            end
            default: begin
                n_a    = 7'(s[5:0]);
                work_a = $unsigned(v);
            end
        endcase
        hi_a = n_a[5:3];
        lo_a = n_a[2:0];
        b0a = work_a;
        b1a = hi_a[2] ? rsh_fill(b0a, fill_a, 32) : b0a;
        b2a = hi_a[1] ? rsh_fill(b1a, fill_a, 16) : b1a;
        a_d = hi_a[0] ? rsh_fill(b2a, fill_a, 8)  : b2a;

        // last bit and stickies for the round-half-to-even mode (source bits)
        case (hi_a)
            3'd0: begin last_hi_a = 1'b0;       sticky_hi_a = 1'b0;    sticky_lower_hi_a = 1'b0; end
            3'd1: begin last_hi_a = v[7];       sticky_hi_a = por_v[7];  sticky_lower_hi_a = por_v[6]; end
            3'd2: begin last_hi_a = v[15];      sticky_hi_a = por_v[15]; sticky_lower_hi_a = por_v[14]; end
            3'd3: begin last_hi_a = v[23];      sticky_hi_a = por_v[23]; sticky_lower_hi_a = por_v[22]; end
            3'd4: begin last_hi_a = v[31];      sticky_hi_a = por_v[31]; sticky_lower_hi_a = por_v[30]; end
            3'd5: begin last_hi_a = v[39];      sticky_hi_a = por_v[39]; sticky_lower_hi_a = por_v[38]; end
            3'd6: begin last_hi_a = v[47];      sticky_hi_a = por_v[47]; sticky_lower_hi_a = por_v[46]; end
            default: begin last_hi_a = v[55];   sticky_hi_a = por_v[55]; sticky_lower_hi_a = por_v[54]; end
        endcase
        case (hi_a)
            3'd0: last_mag_hi_a = 1'b0;
            3'd1: last_mag_hi_a = mag_v[7];
            3'd2: last_mag_hi_a = mag_v[15];
            3'd3: last_mag_hi_a = mag_v[23];
            3'd4: last_mag_hi_a = mag_v[31];
            3'd5: last_mag_hi_a = mag_v[39];
            3'd6: last_mag_hi_a = mag_v[47];
            default: last_mag_hi_a = mag_v[55];
        endcase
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
            if (vld_q) vld_q <= 1'b0;
            if (start) begin
                a_q <= a_d;
                mode_q <= mode;
                left_q <= left_a;
                sign_q <= sign_a;
                fill_q <= fill_a;
                lo_q <= lo_a;
                last_hi_q <= (mode == 2'd0) ? last_mag_hi_a : last_hi_a;
                sticky_hi_q <= sticky_hi_a;
                sticky_lower_hi_q <= sticky_lower_hi_a;
                vld_q <= 1'b1;
            end
        end
    end

    assign busy = vld_q;
    assign done = vld_q;

    // ---------------------------------------------------------------- stage B (output side)
    logic [63:0] d0, d1, d2, b3, q_d, sum_b;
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

        sum_b = b3 + ((mode_q == 2'd0) ? {63'd0, last_sel} : 64'd0);
        case (mode_q)
            2'd0: begin
                if (left_q) q_d = $signed(bitrev64(b3));
                else        q_d = sign_q ? -$signed(sum_b) : $signed(sum_b);
            end
            2'd1: q_d = $signed(b3) + (up_b ? 64'sd1 : 64'sd0);
            default: q_d = $signed(b3);
        endcase
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            q <= 64'sd0;
        end else if (vld_q) begin
            q <= $signed(q_d);
        end
    end

endmodule
