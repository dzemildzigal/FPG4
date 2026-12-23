`timescale 1ns/1ps

// opt_mul_low4: low 64 bits of a signed 64x64 product with four 16x16 LUT multipliers.
//
// The low 64 bits of a two's-complement signed product are identical to the low 64 bits of an
// unsigned product, so the datapath uses the magnitude and sign, splits each magnitude into four
// 16-bit limbs, and computes only the limb pairs whose shift stays below 64 bits. Unused high
// limbs and one-limb operands collapse to one group, so the common narrow products run at one
// product per clock. Wider products take two or three groups on the same four multipliers.
//
// Stage 0 captures absolute operands, limb counts, sign and tag. Stage A selects the limb pairs
// for the current group and computes four 32-bit products. Stage B aligns, sums, applies the
// sign and returns the low 64 bits with the tag.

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
        logic [15:0] m0, m1, m2, m3;
        logic c1, c2, c3;
        n  = ~$unsigned(x);
        m0 = n[15:0] + 16'd1;
        c1 = (x[15:0] == 16'd0);
        m1 = n[31:16] + {15'd0, c1};
        c2 = (x[31:0] == 32'd0);
        m2 = n[47:32] + {15'd0, c2};
        c3 = (x[47:0] == 48'd0);
        m3 = n[63:48] + {15'd0, c3};
        abs64 = x[63] ? {m3, m2, m1, m0} : $unsigned(x);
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

    // ---------------------------------------------------------------- request register
    logic                     q_v;
    logic signed [63:0]       q_a, q_b;
    logic [3:0]               q_tag;
    logic [31:0]              q_md;

    // ---------------------------------------------------------------- input decode
    logic [63:0] in_abs_a, in_abs_b;
    logic [2:0]  in_la, in_lb;
    logic [1:0]  in_mode;
    logic        in_sign, in_g1, in_g2;
    logic        in_one_a, in_one_b;

    always_comb begin
        in_abs_a = abs64(q_a);
        in_abs_b = abs64(q_b);
        in_la    = signed_limbs(q_a);
        in_lb    = signed_limbs(q_b);
        in_sign  = q_a[63] ^ q_b[63];
        in_one_a = signed_fits16(q_a);
        in_one_b = signed_fits16(q_b);
        if (in_one_b)      in_mode = 2'd0;
        else if (in_one_a) in_mode = 2'd1;
        else               in_mode = 2'd2;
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
    logic                     s0_take, d_ready, q_take;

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
    assign q_take  = q_v && d_ready;
    assign req_ready = !q_v || q_take;

    always_ff @(posedge clk) begin
        if (clr) begin
            q_v <= 1'b0;
            q_a <= 64'sd0;
            q_b <= 64'sd0;
            q_tag <= 4'd0;
            q_md <= 32'd0;
        end else if (req_ready) begin
            q_v <= req_valid;
            if (req_valid) begin
                q_a   <= req_a;
                q_b   <= req_b;
                q_tag <= req_tag;
                q_md  <= req_md;
            end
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
            d_v <= q_v;
            if (q_v) begin
                d_abs_a <= in_abs_a;
                d_abs_b <= in_abs_b;
                d_la    <= in_la;
                d_lb    <= in_lb;
                d_mode  <= in_mode;
                d_sign  <= in_sign;
                d_tag   <= q_tag;
                d_md    <= q_md;
            end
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
            if (d_v) begin
                s0_vld   <= 1'b1;
                s0_abs_a <= d_abs_a;
                s0_abs_b <= d_abs_b;
                s0_la    <= d_la;
                s0_lb    <= d_lb;
                s0_mode  <= d_mode;
                s0_sign  <= d_sign;
                s0_tag   <= d_tag;
                s0_md    <= d_md;
                s0_grp   <= 2'd0;
                s0_first <= 1'b1;
                s0_last  <= !(d_g1 || d_g2);
                s0_has1  <= d_g1;
                s0_has2  <= d_g2;
                s0_busy  <= d_g1 || d_g2;
            end else begin
                s0_vld <= 1'b0;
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
            ok = s0_vld && pair_ok(pi, pj, s0_la, s0_lb);
            p_opa_c[k] = ok ? limb(s0_abs_a, pi) : 16'd0;
            p_opb_c[k] = ok ? limb(s0_abs_b, pj) : 16'd0;
            p_sh_c[k]  = ok ? (pi + pj) : 2'd0;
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
            p_vld <= s0_vld;
            if (s0_vld) begin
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
    end

    // ---------------------------------------------------------------- stage M1: 8x8 partial products
    // Each 16x16 product is four unsigned 8x8 products. The partials are registered before the
    // 32-bit join so one 16x16 multiply does not sit in one clock.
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
            m1_vld <= p_vld;
            if (p_vld) begin
                m1_first <= p_first;
                m1_last  <= p_last;
                m1_sign  <= p_sign;
                m1_tag   <= p_tag;
                m1_md    <= p_md;
                for (int k = 0; k < 4; k++) begin
                    m1_p0[k] <= 16'(p_opa[k][7:0])  * 16'(p_opb[k][7:0]);
                    m1_p1[k] <= 16'(p_opa[k][15:8]) * 16'(p_opb[k][7:0]);
                    m1_p2[k] <= 16'(p_opa[k][7:0])  * 16'(p_opb[k][15:8]);
                    m1_p3[k] <= 16'(p_opa[k][15:8]) * 16'(p_opb[k][15:8]);
                    m1_sh[k] <= p_sh[k];
                end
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
            a_vld <= m1_vld;
            if (m1_vld) begin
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
    end

    // ---------------------------------------------------------------- stage B1: align and pair sums
    logic [63:0] term [4];
    logic [63:0] sum01_c, sum23_c;
    logic        b1_vld, b1_first, b1_last, b1_sign;
    logic [3:0]  b1_tag;
    logic [31:0] b1_md;
    logic [63:0] b1_sum01, b1_sum23;

    always_comb begin
        for (int k = 0; k < 4; k++) begin
            term[k] = 64'(a_p[k]) << (16 * a_sh[k]);
        end
        sum01_c = term[0] + term[1];
        sum23_c = term[2] + term[3];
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
            b1_vld <= a_vld;
            if (a_vld) begin
                b1_first <= a_first;
                b1_last  <= a_last;
                b1_sign  <= a_sign;
                b1_tag   <= a_tag;
                b1_md    <= a_md;
                b1_sum01 <= sum01_c;
                b1_sum23 <= sum23_c;
            end
        end
    end

    // ---------------------------------------------------------------- stage B2: join and accumulate
    logic [63:0] gsum_c, acc_next;
    logic [63:0] acc_q;
    logic        b2_vld, b2_last, b2_sign;
    logic [3:0]  b2_tag;
    logic [31:0] b2_md;
    logic [63:0] b2_acc;

    always_comb begin
        gsum_c   = b1_sum01 + b1_sum23;
        acc_next = (b1_first ? 64'd0 : acc_q) + gsum_c;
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
            b2_vld <= b1_vld;
            if (b1_vld) begin
                acc_q  <= acc_next;
                b2_acc <= acc_next;
                b2_last <= b1_last;
                b2_sign <= b1_sign;
                b2_tag  <= b1_tag;
                b2_md   <= b1_md;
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
