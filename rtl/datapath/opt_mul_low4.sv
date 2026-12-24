`timescale 1ns/1ps

// opt_mul_low4: low 64 bits of a signed 64x64 product with four 16x16 LUT multipliers.
//
// The low 64 bits of a two's-complement signed product are identical to the low 64 bits of an
// unsigned product, so the datapath uses the magnitude and sign, splits each magnitude into four
// 16-bit limbs, and computes only the limb pairs whose shift stays below 64 bits. Unused high
// limbs and one-limb operands collapse to one group, so the common narrow products run at one
// product per clock. Wider products take two or three groups on the same four multipliers.
//
// Stage 0 captures absolute operands, limb counts, sign and tag. Stage P selects the limb pairs
// for the current group. Stage M0 registers 4x4 partial products; M1 joins them into 8x8
// products. Stage A joins the 16x16 limb products. Stage B aligns, sums, applies the sign and
// returns the low 64 bits with the tag.

module opt_mul_low4 (
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     req_valid,
    output logic                     req_ready,
    input  logic signed [63:0]       req_a,
    input  logic signed [63:0]       req_b,
    input  logic [3:0]               req_tag,
    input  logic [31:0]              req_md,
    output logic                     rsp_valid,
    output logic signed [63:0]       rsp_p,
    output logic [3:0]               rsp_tag,
    output logic [31:0]              rsp_md
);

    function automatic logic [63:0] abs64(input logic signed [63:0] x);
        logic [63:0] n;
        logic [7:0] z, c, m [0:7];
        n = ~$unsigned(x);
        for (int k = 0; k < 8; k++) z[k] = (x[k*8 +: 8] == 8'd0);
        c[0] = x[63];
        c[1] = x[63] & z[0];
        c[2] = x[63] & z[0] & z[1];
        c[3] = x[63] & z[0] & z[1] & z[2];
        c[4] = x[63] & z[0] & z[1] & z[2] & z[3];
        c[5] = x[63] & z[0] & z[1] & z[2] & z[3] & z[4];
        c[6] = (x[63] & z[0] & z[1] & z[2]) & (z[3] & z[4] & z[5]);
        c[7] = ((x[63] & z[0] & z[1]) & (z[2] & z[3])) & (z[4] & z[5] & z[6]);
        for (int k = 0; k < 8; k++) m[k] = n[k*8 +: 8] + {7'd0, c[k]};
        abs64 = x[63] ? {m[7], m[6], m[5], m[4], m[3], m[2], m[1], m[0]} : $unsigned(x);
    endfunction

    function automatic logic [31:0] pp4(input logic [7:0] x, input logic [7:0] y);
        logic [7:0] ll, lh, hl, hh;
        ll = 8'(x[3:0]) * 8'(y[3:0]);
        lh = 8'(x[3:0]) * 8'(y[7:4]);
        hl = 8'(x[7:4]) * 8'(y[3:0]);
        hh = 8'(x[7:4]) * 8'(y[7:4]);
        pp4 = {hh, hl, lh, ll};
    endfunction

    function automatic logic [15:0] ppjoin(input logic [31:0] v);
        logic [7:0] ll, lh, hl, hh;
        logic [8:0] mid;
        ll = v[7:0]; lh = v[15:8]; hl = v[23:16]; hh = v[31:24];
        mid = {1'b0, lh} + {1'b0, hl};
        ppjoin = {8'd0, ll} + ({7'd0, mid} << 4) + ({8'd0, hh} << 8);
    endfunction

    function automatic logic [2:0] nlimbs(input logic [63:0] x);
        if (|x[63:48])      nlimbs = 3'd4;
        else if (|x[47:32]) nlimbs = 3'd3;
        else if (|x[31:16]) nlimbs = 3'd2;
        else if (|x[15:0])  nlimbs = 3'd1;
        else                nlimbs = 3'd0;
    endfunction

    function automatic logic signed_fits16(input logic [63:0] x);
        signed_fits16 = (x[63:16] == 48'd0) ||
                        ((x[63:16] == 48'hFFFF_FFFF_FFFF) && (x[15:0] != 16'd0));
    endfunction

    function automatic logic [2:0] signed_limbs(input logic [63:0] x);
        logic f16, f32, f48;
        f16 = (x[63:16] == 48'd0) ||
              ((x[63:16] == 48'hFFFF_FFFF_FFFF) && (x[15:0] != 16'd0));
        f32 = (x[63:32] == 32'd0) ||
              ((x[63:32] == 32'hFFFF_FFFF) && (x[31:0] != 32'd0));
        f48 = (x[63:48] == 16'd0) ||
              ((x[63:48] == 16'hFFFF) && (x[47:0] != 48'd0));
        if (x == 64'd0)    signed_limbs = 3'd0;
        else if (f16)      signed_limbs = 3'd1;
        else if (f32)      signed_limbs = 3'd2;
        else if (f48)      signed_limbs = 3'd3;
        else               signed_limbs = 3'd4;
    endfunction

    function automatic logic [3:0] flags64(input logic [63:0] x);
        logic f16, f32, f48, z;
        f16 = (x[63:16] == 48'd0) ||
              ((x[63:16] == 48'hFFFF_FFFF_FFFF) && (x[15:0] != 16'd0));
        f32 = (x[63:32] == 32'd0) ||
              ((x[63:32] == 32'hFFFF_FFFF) && (x[31:0] != 32'd0));
        f48 = (x[63:48] == 16'd0) ||
              ((x[63:48] == 16'hFFFF) && (x[47:0] != 48'd0));
        z = (x == 64'd0);
        flags64 = {z, f48, f32, f16};
    endfunction

    function automatic logic [2:0] limbs_from_flags(input logic f16, f32, f48, z);
        if (z)        limbs_from_flags = 3'd0;
        else if (f16) limbs_from_flags = 3'd1;
        else if (f32) limbs_from_flags = 3'd2;
        else if (f48) limbs_from_flags = 3'd3;
        else          limbs_from_flags = 3'd4;
    endfunction

    function automatic logic [15:0] limb(input logic [63:0] x, input logic [1:0] k);
        case (k)
            2'd0: limb = x[15:0];
            2'd1: limb = x[31:16];
            2'd2: limb = x[47:32];
            default: limb = x[63:48];
        endcase
    endfunction

    // Four {i,j} pair slots in a 16-bit schedule word, slot k at bits [4k+3:4k].
    function automatic logic [15:0] pair_sched(input logic [1:0] mode, input logic [1:0] grp);
        logic [15:0] s;
        s = 16'hFFFF;
        if (mode == 2'd0) begin
            // one-limb right operand: (0,0),(1,0),(2,0),(3,0)
            s[3:0]   = {2'd0, 2'd0};
            s[7:4]   = {2'd1, 2'd0};
            s[11:8]  = {2'd2, 2'd0};
            s[15:12] = {2'd3, 2'd0};
        end else if (mode == 2'd1) begin
            // one-limb left operand: (0,0),(0,1),(0,2),(0,3)
            s[3:0]   = {2'd0, 2'd0};
            s[7:4]   = {2'd0, 2'd1};
            s[11:8]  = {2'd0, 2'd2};
            s[15:12] = {2'd0, 2'd3};
        end else begin
            case (grp)
                2'd0: begin
                    s[3:0]   = {2'd0, 2'd0};
                    s[7:4]   = {2'd0, 2'd1};
                    s[11:8]  = {2'd1, 2'd0};
                    s[15:12] = {2'd1, 2'd1};
                end
                2'd1: begin
                    s[3:0]   = {2'd2, 2'd0};
                    s[7:4]   = {2'd2, 2'd1};
                    s[11:8]  = {2'd3, 2'd0};
                    s[15:12] = {2'd0, 2'd2};
                end
                default: begin
                    s[3:0]   = {2'd1, 2'd2};
                    s[7:4]   = {2'd0, 2'd3};
                    s[11:8]  = {2'd3, 2'd3};
                    s[15:12] = {2'd3, 2'd3};
                end
            endcase
        end
        pair_sched = s;
    endfunction

    function automatic logic pair_ok(input logic [1:0] pi, input logic [1:0] pj,
                                     input logic [2:0] la, input logic [2:0] lb);
        pair_ok = ({1'b0, pi} < {1'b0, la}) && ({1'b0, pj} < {1'b0, lb}) &&
                  (({1'b0, pi} + {1'b0, pj}) < 3'd4);
    endfunction

    function automatic logic group_has(input logic [1:0] grp,
                                       input logic [2:0] la, input logic [2:0] lb);
        logic [15:0] s;
        logic [1:0] pi, pj;
        logic any;
        s = pair_sched(2'd2, grp);
        any = 1'b0;
        for (int k = 0; k < 4; k++) begin
            pi = s[k*4+2 +: 2];
            pj = s[k*4 +: 2];
            if (pair_ok(pi, pj, la, lb)) any = 1'b1;
        end
        group_has = any;
    endfunction

    // ---------------------------------------------------------------- request skid buffer
    // q0 is the head request; q1 absorbs one request while the scheduler stalls.
    // req_ready is a function of q1_v only, so the ready path stops at a flip-flop.
    logic                     q0_v, q1_v;
    logic signed [63:0]       q0_a, q0_b, q1_a, q1_b;
    logic [3:0]               q0_tag, q1_tag;
    logic [31:0]              q0_md, q1_md;
    logic                     in_fire;

    assign req_ready = !q1_v;
    assign in_fire   = req_valid && req_ready;

    // ---------------------------------------------------------------- input decode
    logic [3:0]  in_flags_a, in_flags_b;
    logic [31:0] pre_lo_a, pre_hi_a, pre_lo_b, pre_hi_b;
    logic        pre_loz_a, pre_loz_b, pre_neg_a, pre_neg_b;

    always_comb begin
        in_flags_a = flags64(q0_a);
        in_flags_b = flags64(q0_b);
        pre_neg_a  = q0_a[63];
        pre_neg_b  = q0_b[63];
        pre_loz_a  = (q0_a[31:0] == 32'd0);
        pre_loz_b  = (q0_b[31:0] == 32'd0);
        pre_lo_a   = q0_a[63] ? (32'(~q0_a[31:0]) + 32'd1) : q0_a[31:0];
        pre_lo_b   = q0_b[63] ? (32'(~q0_b[31:0]) + 32'd1) : q0_b[31:0];
        pre_hi_a   = q0_a[63:32];
        pre_hi_b   = q0_b[63:32];
    end

    // Pre-decode register: low magnitude half, raw high half, low zero and sign per operand,
    // plus the 4 flag bits per operand.
    logic                     p_v;
    logic [31:0]              p_lo_a, p_hi_a, p_lo_b, p_hi_b;
    logic                     p_loz_a, p_loz_b, p_neg_a, p_neg_b;
    logic                     p_f16_a, p_f32_a, p_f48_a, p_z_a;
    logic                     p_f16_b, p_f32_b, p_f48_b, p_z_b;
    logic                     pre_sign;
    logic [3:0]               pre_tag;
    logic [31:0]              pre_md;

    // Decode: limb counts and mode from the registered flags.
    logic [2:0]  d_la_c, d_lb_c;
    logic [1:0]  d_mode_c;
    logic        d_one_a, d_one_b;
    logic [63:0] d_abs_a_c, d_abs_b_c;

    always_comb begin
        d_la_c   = limbs_from_flags(p_f16_a, p_f32_a, p_f48_a, p_z_a);
        d_lb_c   = limbs_from_flags(p_f16_b, p_f32_b, p_f48_b, p_z_b);
        d_one_a  = p_f16_a;
        d_one_b  = p_f16_b;
        if (d_one_b)      d_mode_c = 2'd0;
        else if (d_one_a) d_mode_c = 2'd1;
        else              d_mode_c = 2'd2;
        d_abs_a_c = {(p_neg_a ? (32'(~p_hi_a) + {31'd0, p_loz_a}) : p_hi_a), p_lo_a};
        d_abs_b_c = {(p_neg_b ? (32'(~p_hi_b) + {31'd0, p_loz_b}) : p_hi_b), p_lo_b};
    end

    // Second decode stage: limb counts and mode are registered before the group scheduler.
    logic                     d_v;
    logic [63:0]              d_abs_a, d_abs_b;
    logic [2:0]               d_la, d_lb;
    logic [1:0]               d_mode;
    logic                     d_sign;
    logic [3:0]               d_tag;
    logic [31:0]              d_md;
    logic                     d_g1, d_g2;
    logic                     s0_take, d_ready, p_ready, p_take;

    always_comb begin
        d_g1 = (d_mode == 2'd2) && group_has(2'd1, d_la, d_lb);
        d_g2 = (d_mode == 2'd2) && group_has(2'd2, d_la, d_lb);
    end

    // ---------------------------------------------------------------- stage 0
    logic        s0_vld, s0_busy, s0_first, s0_last, s0_sign, s0_has1, s0_has2;
    logic [1:0]  s0_mode, s0_grp;
    logic [2:0]  s0_la, s0_lb;
    logic [63:0] s0_abs_a, s0_abs_b;
    logic [3:0]  s0_tag;
    logic [31:0] s0_md;

    assign s0_take = d_v && !s0_busy;
    assign d_ready = !d_v || s0_take;
    assign p_take  = p_v && d_ready;
    assign p_ready = !p_v || d_ready;

    always_ff @(posedge clk) begin
        if (clr) begin
            q0_v <= 1'b0; q0_a <= 64'sd0; q0_b <= 64'sd0; q0_tag <= 4'd0; q0_md <= 32'd0;
            q1_v <= 1'b0; q1_a <= 64'sd0; q1_b <= 64'sd0; q1_tag <= 4'd0; q1_md <= 32'd0;
        end else if (p_ready) begin
            if (q1_v) begin
                q0_v <= 1'b1; q0_a <= q1_a; q0_b <= q1_b; q0_tag <= q1_tag; q0_md <= q1_md;
                q1_v <= 1'b0;
            end else if (in_fire) begin
                q0_v <= 1'b1; q0_a <= req_a; q0_b <= req_b; q0_tag <= req_tag; q0_md <= req_md;
            end else begin
                q0_v <= 1'b0;
            end
        end else if (in_fire) begin
            if (q0_v) begin
                q1_v <= 1'b1; q1_a <= req_a; q1_b <= req_b; q1_tag <= req_tag; q1_md <= req_md;
            end else begin
                q0_v <= 1'b1; q0_a <= req_a; q0_b <= req_b; q0_tag <= req_tag; q0_md <= req_md;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            p_v <= 1'b0;
            p_lo_a <= 32'd0; p_hi_a <= 32'd0; p_lo_b <= 32'd0; p_hi_b <= 32'd0;
            p_loz_a <= 1'b0; p_loz_b <= 1'b0; p_neg_a <= 1'b0; p_neg_b <= 1'b0;
            p_f16_a <= 1'b0; p_f32_a <= 1'b0; p_f48_a <= 1'b0; p_z_a <= 1'b0;
            p_f16_b <= 1'b0; p_f32_b <= 1'b0; p_f48_b <= 1'b0; p_z_b <= 1'b0;
            pre_sign <= 1'b0;
            pre_tag <= 4'd0;
            pre_md <= 32'd0;
        end else if (p_ready) begin
            p_v     <= q0_v;
            p_lo_a  <= pre_lo_a; p_hi_a <= pre_hi_a; p_lo_b <= pre_lo_b; p_hi_b <= pre_hi_b;
            p_loz_a <= pre_loz_a; p_loz_b <= pre_loz_b; p_neg_a <= pre_neg_a; p_neg_b <= pre_neg_b;
            {p_z_a, p_f48_a, p_f32_a, p_f16_a} <= in_flags_a;
            {p_z_b, p_f48_b, p_f32_b, p_f16_b} <= in_flags_b;
            pre_sign  <= q0_a[63] ^ q0_b[63];
            pre_tag   <= q0_tag;
            pre_md    <= q0_md;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            d_v <= 1'b0;
            d_abs_a <= 64'd0;
            d_abs_b <= 64'd0;
            d_la <= 3'd0;
            d_lb <= 3'd0;
            d_mode <= 2'd0;
            d_sign <= 1'b0;
            d_tag <= 4'd0;
            d_md <= 32'd0;
        end else if (d_ready) begin
            d_v     <= p_v;
            d_abs_a <= d_abs_a_c;
            d_abs_b <= d_abs_b_c;
            d_la    <= d_la_c;
            d_lb    <= d_lb_c;
            d_mode  <= d_mode_c;
            d_sign  <= pre_sign;
            d_tag   <= pre_tag;
            d_md    <= pre_md;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            s0_vld <= 1'b0;
            s0_busy <= 1'b0;
            s0_first <= 1'b0;
            s0_last <= 1'b0;
            s0_sign <= 1'b0;
            s0_has1 <= 1'b0;
            s0_has2 <= 1'b0;
            s0_mode <= 2'd0;
            s0_grp <= 2'd0;
            s0_la <= 3'd0;
            s0_lb <= 3'd0;
            s0_abs_a <= 64'd0;
            s0_abs_b <= 64'd0;
            s0_tag <= 4'd0;
            s0_md <= 32'd0;
        end else if (!s0_busy) begin
            s0_vld   <= d_v;
            s0_abs_a <= d_abs_a;
            s0_abs_b <= d_abs_b;
            s0_la    <= d_la;
            s0_lb    <= d_lb;
            s0_mode  <= d_mode;
            s0_sign  <= d_sign;
            s0_tag   <= d_tag;
            s0_md    <= d_md;
            if (d_v) begin
                s0_grp   <= 2'd0;
                s0_first <= 1'b1;
                s0_last  <= !(d_g1 || d_g2);
                s0_has1  <= d_g1;
                s0_has2  <= d_g2;
                s0_busy  <= d_g1 || d_g2;
            end
        end else begin
            // The current group is consumed by stage A at this edge; load the next one.
            s0_vld   <= 1'b1;
            s0_first <= 1'b0;
            if ((s0_grp == 2'd0) && s0_has1) begin
                s0_grp  <= 2'd1;
                s0_last <= !s0_has2;
                s0_busy <= s0_has2;
            end else if (((s0_grp == 2'd0) && !s0_has1 && s0_has2) ||
                         ((s0_grp == 2'd1) && s0_has2)) begin
                s0_grp  <= 2'd2;
                s0_last <= 1'b1;
                s0_busy <= 1'b0;
            end else begin
                s0_last <= 1'b1;
                s0_busy <= 1'b0;
            end
        end
    end

    // ---------------------------------------------------------------- stage P: limb pair select
    logic [15:0] sched_p;
    logic [15:0] p_opa_c [4], p_opb_c [4];
    logic [1:0]  p_sh_c [4];
    logic [15:0] p_opa [4], p_opb [4];
    logic [1:0]  p_sh [4];
    logic        p_vld, p_first, p_last, p_sign;
    logic [3:0]  p_tag;
    logic [31:0] p_md;

    always_comb begin
        logic [1:0] pi, pj;
        logic ok;
        sched_p = pair_sched(s0_mode, s0_grp);
        for (int k = 0; k < 4; k++) begin
            pi = sched_p[k*4+2 +: 2];
            pj = sched_p[k*4 +: 2];
            ok = s0_vld && (({1'b0, pi} + {1'b0, pj}) < 3'd4);
            p_opa_c[k] = ok ? limb(s0_abs_a, pi) : 16'd0;
            p_opb_c[k] = ok ? limb(s0_abs_b, pj) : 16'd0;
            p_sh_c[k]  = ok ? 2'(pi + pj) : 2'd0;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            p_vld <= 1'b0;
            p_first <= 1'b0;
            p_last <= 1'b0;
            p_sign <= 1'b0;
            p_tag <= 4'd0;
            p_md <= 32'd0;
            for (int k = 0; k < 4; k++) begin
                p_opa[k] <= 16'd0;
                p_opb[k] <= 16'd0;
                p_sh[k] <= 2'd0;
            end
        end else begin
            p_vld   <= s0_vld;
            p_first <= s0_first;
            p_last  <= s0_last;
            p_sign  <= s0_sign;
            p_tag   <= s0_tag;
            p_md    <= s0_md;
            for (int k = 0; k < 4; k++) begin
                p_opa[k] <= p_opa_c[k];
                p_opb[k] <= p_opb_c[k];
                p_sh[k]  <= p_sh_c[k];
            end
        end
    end

    // ---------------------------------------------------------------- stage M0: 4x4 partial products
    // Each 8x8 partial product of a 16x16 limb product splits into four 4x4 pieces.
    // Stage M0 registers the pieces; stage M1 joins them into the 8x8 product.
    logic        m0_vld, m0_first, m0_last, m0_sign;
    logic [3:0]  m0_tag;
    logic [31:0] m0_md;
    logic [127:0] m0_pp [4];
    logic [1:0]  m0_sh [4];
    logic [127:0] m0_pp_c [4];

    always_comb begin
        for (int k = 0; k < 4; k++) begin
            logic [7:0] a0, a1, b0, b1;
            a0 = p_opa[k][7:0];  a1 = p_opa[k][15:8];
            b0 = p_opb[k][7:0];  b1 = p_opb[k][15:8];
            m0_pp_c[k][31:0]   = pp4(a0, b0);
            m0_pp_c[k][63:32]  = pp4(a1, b0);
            m0_pp_c[k][95:64]  = pp4(a0, b1);
            m0_pp_c[k][127:96] = pp4(a1, b1);
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            m0_vld <= 1'b0;
            m0_first <= 1'b0;
            m0_last <= 1'b0;
            m0_sign <= 1'b0;
            m0_tag <= 4'd0;
            m0_md <= 32'd0;
            for (int k = 0; k < 4; k++) begin
                m0_pp[k] <= 128'd0;
                m0_sh[k] <= 2'd0;
            end
        end else begin
            m0_vld   <= p_vld;
            m0_first <= p_first;
            m0_last  <= p_last;
            m0_sign  <= p_sign;
            m0_tag   <= p_tag;
            m0_md    <= p_md;
            for (int k = 0; k < 4; k++) begin
                m0_pp[k] <= m0_pp_c[k];
                m0_sh[k] <= p_sh[k];
            end
        end
    end

    // ---------------------------------------------------------------- stage M1: join 4x4 pieces into 8x8 products
    logic        m1_vld, m1_first, m1_last, m1_sign;
    logic [3:0]  m1_tag;
    logic [31:0] m1_md;
    logic [15:0] m1_p0 [4], m1_p1 [4], m1_p2 [4], m1_p3 [4];
    logic [1:0]  m1_sh [4];

    always_ff @(posedge clk) begin
        if (clr) begin
            m1_vld <= 1'b0;
            m1_first <= 1'b0;
            m1_last <= 1'b0;
            m1_sign <= 1'b0;
            m1_tag <= 4'd0;
            m1_md <= 32'd0;
            for (int k = 0; k < 4; k++) begin
                m1_p0[k] <= 16'd0; m1_p1[k] <= 16'd0;
                m1_p2[k] <= 16'd0; m1_p3[k] <= 16'd0;
                m1_sh[k] <= 2'd0;
            end
        end else begin
            m1_vld   <= m0_vld;
            m1_first <= m0_first;
            m1_last  <= m0_last;
            m1_sign  <= m0_sign;
            m1_tag   <= m0_tag;
            m1_md    <= m0_md;
            for (int k = 0; k < 4; k++) begin
                m1_p0[k] <= ppjoin(m0_pp[k][31:0]);
                m1_p1[k] <= ppjoin(m0_pp[k][63:32]);
                m1_p2[k] <= ppjoin(m0_pp[k][95:64]);
                m1_p3[k] <= ppjoin(m0_pp[k][127:96]);
                m1_sh[k] <= m0_sh[k];
            end
        end
    end

    // ---------------------------------------------------------------- stage A: join the 8x8 partials
    logic        a_vld, a_first, a_last, a_sign;
    logic [3:0]  a_tag;
    logic [31:0] a_md;
    logic [31:0] a_p [4];
    logic [1:0]  a_sh [4];

    logic [31:0] m_t01 [4], m_t23 [4], m_sum [4];
    always_comb begin
        for (int k = 0; k < 4; k++) begin
            m_t01[k] = 32'(m1_p0[k]) + (32'(m1_p1[k]) << 8);
            m_t23[k] = (32'(m1_p2[k]) << 8) + (32'(m1_p3[k]) << 16);
            m_sum[k] = m_t01[k] + m_t23[k];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            a_vld <= 1'b0;
            a_first <= 1'b0;
            a_last <= 1'b0;
            a_sign <= 1'b0;
            a_tag <= 4'd0;
            a_md <= 32'd0;
            for (int k = 0; k < 4; k++) begin
                a_p[k] <= 32'd0;
                a_sh[k] <= 2'd0;
            end
        end else begin
            a_vld   <= m1_vld;
            a_first <= m1_first;
            a_last  <= m1_last;
            a_sign  <= m1_sign;
            a_tag   <= m1_tag;
            a_md    <= m1_md;
            for (int k = 0; k < 4; k++) begin
                a_p[k]  <= m_sum[k];
                a_sh[k] <= m1_sh[k];
            end
        end
    end

    // ---------------------------------------------------------------- stage AT: align (registered terms)
    logic [63:0] term_c [4], at_term [4];
    logic        at_vld, at_first, at_last, at_sign;
    logic [3:0]  at_tag;
    logic [31:0] at_md;

    always_comb begin
        for (int k = 0; k < 4; k++) begin
            term_c[k] = 64'(a_p[k]) << (16 * a_sh[k]);
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            at_vld <= 1'b0;
            at_first <= 1'b0;
            at_last <= 1'b0;
            at_sign <= 1'b0;
            at_tag <= 4'd0;
            at_md <= 32'd0;
            for (int k = 0; k < 4; k++) at_term[k] <= 64'd0;
        end else begin
            at_vld   <= a_vld;
            at_first <= a_first;
            at_last  <= a_last;
            at_sign  <= a_sign;
            at_tag   <= a_tag;
            at_md    <= a_md;
            for (int k = 0; k < 4; k++) at_term[k] <= term_c[k];
        end
    end

    // ---------------------------------------------------------------- stage B1: pair sums
    logic [63:0] sum01_c, sum23_c;
    logic        b1_vld, b1_first, b1_last, b1_sign;
    logic [3:0]  b1_tag;
    logic [31:0] b1_md;
    logic [63:0] b1_sum01, b1_sum23;

    always_comb begin
        sum01_c = at_term[0] + at_term[1];
        sum23_c = at_term[2] + at_term[3];
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            b1_vld <= 1'b0;
            b1_first <= 1'b0;
            b1_last <= 1'b0;
            b1_sign <= 1'b0;
            b1_tag <= 4'd0;
            b1_md <= 32'd0;
            b1_sum01 <= 64'd0;
            b1_sum23 <= 64'd0;
        end else begin
            b1_vld   <= at_vld;
            b1_first <= at_first;
            b1_last  <= at_last;
            b1_sign  <= at_sign;
            b1_tag   <= at_tag;
            b1_md    <= at_md;
            b1_sum01 <= sum01_c;
            b1_sum23 <= sum23_c;
        end
    end

    // ---------------------------------------------------------------- stage G: join pair sums
    logic [63:0] gsum_c, g_sum;
    logic        g_vld, g_first, g_last, g_sign;
    logic [3:0]  g_tag;
    logic [31:0] g_md;

    always_comb begin
        gsum_c = b1_sum01 + b1_sum23;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            g_vld <= 1'b0;
            g_first <= 1'b0;
            g_last <= 1'b0;
            g_sign <= 1'b0;
            g_tag <= 4'd0;
            g_md <= 32'd0;
            g_sum <= 64'd0;
        end else begin
            g_vld   <= b1_vld;
            g_first <= b1_first;
            g_last  <= b1_last;
            g_sign  <= b1_sign;
            g_tag   <= b1_tag;
            g_md    <= b1_md;
            g_sum   <= gsum_c;
        end
    end

    // ---------------------------------------------------------------- stage B2: accumulate
    logic [63:0] acc_next;
    logic [63:0] acc_q;
    logic        b2_vld, b2_last, b2_sign;
    logic [3:0]  b2_tag;
    logic [31:0] b2_md;
    logic [63:0] b2_acc;

    always_comb begin
        acc_next = (g_first ? 64'd0 : acc_q) + g_sum;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            acc_q <= 64'd0;
            b2_vld <= 1'b0;
            b2_last <= 1'b0;
            b2_sign <= 1'b0;
            b2_tag <= 4'd0;
            b2_md <= 32'd0;
            b2_acc <= 64'd0;
        end else begin
            b2_vld <= g_vld;
            if (g_vld) begin
                acc_q  <= acc_next;
                b2_acc <= acc_next;
                b2_last <= g_last;
                b2_sign <= g_sign;
                b2_tag  <= g_tag;
                b2_md   <= g_md;
            end
        end
    end

    // ---------------------------------------------------------------- stage B3: sign and response
    always_ff @(posedge clk) begin
        if (clr) begin
            rsp_valid <= 1'b0;
            rsp_p <= 64'sd0;
            rsp_tag <= 4'd0;
            rsp_md <= 32'd0;
        end else begin
            rsp_valid <= 1'b0;
            if (b2_vld && b2_last) begin
                rsp_valid <= 1'b1;
                rsp_p <= b2_sign ? -$signed(b2_acc) : $signed(b2_acc);
                rsp_tag <= b2_tag;
                rsp_md <= b2_md;
            end
        end
    end

endmodule
