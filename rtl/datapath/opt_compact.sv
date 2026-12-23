`timescale 1ns/1ps

// opt_compact: one block's whole optimizer pass with shared streaming arithmetic.
//
// This reproduces the SHIPPED optimizer chain (m_ema, v_ema, adam_delta, step_at, store_project,
// inject, bfp_round, v_store_r6) for the same 16-element blocks and the same fixture as opt_iter and
// opt_serial. The arithmetic order, widths, rounding, clamps and counters match `optim_loop`.
//
// Structure:
//   * element-wise passes stream one element per clock through one shared unit at a time;
//   * one streaming limb multiplier `opt_mul_low4` computes the wide products;
//   * two streaming shifters (`opt_shift_pipe`) align wide sums and two shifted terms per clock;
//   * one streaming `opt_vpow` produces 1/sqrt(v) and sqrt(v) with one log2_q24 and one exp2_neg;
//   * one `enc_block` performs the store encode;
//   * the per-block reduction values (top exponent, block exponent, maximum magnitude, flmin, clip
//     counts) accumulate in scalar registers as responses arrive.

module opt_compact
  import fpg4_pkg::*;
#(
    parameter int unsigned N     = 16,
    parameter int unsigned MW    = 16,
    parameter int unsigned VW    = 40,
    parameter int unsigned EW    = 11,
    parameter int unsigned GW    = 48,
    parameter int unsigned PW    = 7,
    parameter int unsigned WW    = 8,
    parameter int unsigned AW    = 48,
    parameter int unsigned QUNITS = 2,
    parameter bit          STOCH = 1'b0,
    parameter bit          R6    = 1'b1,
    parameter bit          BIAS  = 1'b0
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  start,
    input  logic [PW-1:0]         P,
    input  logic [PW-1:0]         pg,
    input  logic signed [AW-1:0]  ct,
    input  logic signed [AW-1:0]  at,
    input  logic signed [EW-1:0]  me,
    input  logic signed [MW-1:0]  mm[N],
    input  logic signed [EW-1:0]  ve_i[N],
    input  logic        [VW-1:0]  vm_i[N],
    input  logic signed [GW-1:0]  g[N],
    input  logic [WW-1:0]         ws,
    input  logic [3:0]            wc[N],
    input  logic [16*QUNITS-1:0]  seed_bus,

    output logic signed [MW-1:0]  mm_o[N],
    output logic signed [EW-1:0]  me_o,
    output logic signed [EW-1:0]  ve_o[N],
    output logic        [VW-1:0]  vm_o[N],
    output logic [WW-1:0]         ws_o,
    output logic [3:0]            wc_o[N],
    output logic signed [63:0]    dw_o[N],
    output logic signed [63:0]    err_o[N],
    output logic [4:0]            hot_o,
    output logic [5:0]            clip_o,
    output logic [4:0]            inj_o,
    output logic                  enc_clip_o,
    output logic                  busy,
    output logic                  done
);

    localparam logic signed [EW-1:0] NEG_E  = -11'sd512;
    localparam logic signed [EW-1:0] E2_MIN = -11'sd96;
    localparam logic signed [EW-1:0] E2_MAX =  11'sd80;
    localparam int unsigned MBITS = BIAS ? 40 : 16;
    localparam logic [62:0] SQRT2_Q62 = 63'h5a827999fcef3242;
    localparam logic signed [63:0] V_ONE = 64'sd1099511627776;

    function automatic logic [3:0] mag4(input logic [2:0] c);
        case (c)
            3'd0: mag4 = 4'd0;
            3'd1: mag4 = 4'd1;
            3'd2: mag4 = 4'd2;
            3'd3: mag4 = 4'd3;
            3'd4: mag4 = 4'd4;
            3'd5: mag4 = 4'd6;
            3'd6: mag4 = 4'd8;
            default: mag4 = 4'd12;
        endcase
    endfunction

    function automatic logic signed [47:0] clamp49(input logic signed [48:0] t);
        if (t > 49'sd140737488355327)       clamp49 = 48'sh7fff_ffff_ffff;
        else if (t < -49'sd140737488355328) clamp49 = 48'sh8000_0000_0000;
        else                                clamp49 = t[47:0];
    endfunction

    function automatic logic signed [63:0] sx48(input logic [47:0] v);
        sx48 = {{16{v[47]}}, v};
    endfunction
    function automatic logic signed [63:0] sxGW(input logic signed [GW-1:0] v);
        sxGW = {{(64-GW){v[GW-1]}}, v};
    endfunction
    function automatic logic signed [63:0] sxMW(input logic signed [MW-1:0] v);
        sxMW = {{(64-MW){v[MW-1]}}, v};
    endfunction
    function automatic logic [47:0] mag48w(input logic signed [47:0] v);
        mag48w = v[47] ? (48'(~v) + 48'd1) : 48'(v);
    endfunction
    function automatic logic [63:0] abs64u(input logic signed [63:0] v);
        logic [63:0] n;
        logic [15:0] m0, m1, m2, m3;
        logic c1, c2, c3;
        n  = ~$unsigned(v);
        m0 = n[15:0] + 16'd1;
        c1 = (v[15:0] == 16'd0);
        m1 = n[31:16] + {15'd0, c1};
        c2 = (v[31:0] == 32'd0);
        m2 = n[47:32] + {15'd0, c2};
        c3 = (v[47:0] == 48'd0);
        m3 = n[63:48] + {15'd0, c3};
        abs64u = v[63] ? {m3, m2, m1, m0} : $unsigned(v);
    endfunction

    // Bit length of an unsigned value, and of a signed value after magnitude.
    // V2, V5 and V6 hold non-negative magnitudes by construction, so they call bl64u and
    // skip the 64-bit negate carry chain in the shift-request path.
    function automatic logic [6:0] bl64u(input logic [63:0] a);
        logic g32, g16, g8, g4, g2, g1;
        logic [31:0] w1;
        logic [15:0] w2;
        logic [7:0]  w3;
        logic [3:0]  w4;
        logic [1:0]  w5;
        g32 = |a[63:32]; w1 = g32 ? a[63:32] : a[31:0];
        g16 = |w1[31:16]; w2 = g16 ? w1[31:16] : w1[15:0];
        g8  = |w2[15:8];  w3 = g8  ? w2[15:8]  : w2[7:0];
        g4  = |w3[7:4];   w4 = g4  ? w3[7:4]   : w3[3:0];
        g2  = |w4[3:2];   w5 = g2  ? w4[3:2]   : w4[1:0];
        g1  = w5[1];
        if (a == 64'd0) bl64u = 7'd0;
        else bl64u = 7'd1 + (g32 ? 7'd32 : 7'd0) + (g16 ? 7'd16 : 7'd0)
                           + (g8  ? 7'd8  : 7'd0) + (g4  ? 7'd4  : 7'd0)
                           + (g2  ? 7'd2  : 7'd0) + (g1  ? 7'd1  : 7'd0);
    endfunction
    // Two-stage form of bl64u for the per-element bit-length pre-passes.
    // Stage 1 keeps the upper 16-bit half of the selected half and the two upper group flags.
    function automatic logic [17:0] bl_split(input logic [63:0] a);
        logic n3, n2, n1, n0;
        logic g32, g16;
        logic [15:0] w2;
        n3 = |a[63:48];
        n2 = |a[47:32];
        n1 = |a[31:16];
        n0 = |a[15:0];
        g32 = n3 | n2;
        g16 = g32 ? n3 : n1;
        case ({g32, g16})
            2'b11:   w2 = a[63:48];
            2'b10:   w2 = a[47:32];
            2'b01:   w2 = a[31:16];
            default: w2 = a[15:0];
        endcase
        bl_split = {g32, g16, w2};
    endfunction

    function automatic logic [7:0] bl_finish(input logic [17:0] p);
        logic g32, g16, g8, g4, g2, g1;
        logic [15:0] w2;
        logic [7:0]  w3;
        logic [3:0]  w4;
        logic [1:0]  w5;
        logic zero;
        logic [6:0] bl;
        g32 = p[17];
        g16 = p[16];
        w2  = p[15:0];
        g8  = |w2[15:8]; w3 = g8 ? w2[15:8] : w2[7:0];
        g4  = |w3[7:4];  w4 = g4 ? w3[7:4]  : w3[3:0];
        g2  = |w4[3:2];  w5 = g2 ? w4[3:2]  : w4[1:0];
        g1  = w5[1];
        zero = !g32 && !g16 && (w2 == 16'd0);
        bl = zero ? 7'd0 :
            7'd1 + (g32 ? 7'd32 : 7'd0) + (g16 ? 7'd16 : 7'd0)
                 + (g8  ? 7'd8  : 7'd0) + (g4  ? 7'd4  : 7'd0)
                 + (g2  ? 7'd2  : 7'd0) + (g1  ? 7'd1  : 7'd0);
        bl_finish = {zero, bl};
    endfunction

    // Balanced 64-bit magnitude compare: eight 8-bit chunks in parallel, then a priority tree.
    function automatic logic gt_u64(input logic [63:0] a, input logic [63:0] b);
        logic [7:0] gt, eq;
        logic [3:0] g1, e1;
        logic [1:0] g2, e2;
        for (int i = 0; i < 8; i++) begin
            gt[i] = (a[i*8 +: 8] > b[i*8 +: 8]);
            eq[i] = (a[i*8 +: 8] == b[i*8 +: 8]);
        end
        for (int i = 0; i < 4; i++) begin
            g1[i] = gt[i*2+1] | (eq[i*2+1] & gt[i*2]);
            e1[i] = eq[i*2+1] & eq[i*2];
        end
        for (int i = 0; i < 2; i++) begin
            g2[i] = g1[i*2+1] | (e1[i*2+1] & g1[i*2]);
            e2[i] = e1[i*2+1] & e1[i*2];
        end
        gt_u64 = g2[1] | (e2[1] & g2[0]);
    endfunction

    function automatic logic gt_s64(input logic signed [63:0] a, input logic signed [63:0] b);
        if (a[63] != b[63]) gt_s64 = b[63];
        else gt_s64 = gt_u64({1'b0, a[62:0]}, {1'b0, b[62:0]});
    endfunction

    function automatic logic [6:0] bl64f(input logic signed [63:0] v);
        logic [63:0] a;
        a = v[63] ? (~$unsigned(v) + 64'd1) : $unsigned(v);
        bl64f = bl64u(a);
    endfunction

    function automatic logic signed [EW-1:0] clipv(input logic signed [EW-1:0] d);
        clipv = (d > EW'(62)) ? EW'(62) : ((d < -EW'(63)) ? -EW'(63) : d);
    endfunction

    function automatic logic signed [63:0] sr24f(input logic signed [63:0] v);
        logic signed [63:0] mag;
        mag = (v < 64'sd0) ? -v : v;
        mag = (mag + 64'sd8388608) >>> 24;
        sr24f = (v < 64'sd0) ? -mag : mag;
    endfunction

    function automatic logic signed [33:0] sr24_low34(input logic signed [63:0] v);
        logic [63:0] a;
        logic [33:0] hi;
        a  = abs64u(v);
        hi = a[57:24] + {33'd0, a[23]};
        sr24_low34 = v[63] ? (34'd0 - hi) : hi;
    endfunction

    typedef enum logic [5:0] {
        S_IDLE,
        S_M1, S_M2, S_M3,
        S_V1, S_V1B, S_V1C, S_V2, S_V3, S_V4, S_V5A, S_V5, S_V6A, S_V6,
        S_A1, S_A0B, S_A0C, S_A2, S_A3, S_A4, S_A5, S_A6,
        S_S1, S_ENC_GO, S_ENC_WAIT, S_S2,
        S_I1, S_I1N1, S_I1N2, S_I1N3, S_I1B, S_I1C, S_I1D, S_I2, S_I3, S_I4, S_I5, S_I5T, S_I5TD, S_I6,
        S_B1, S_B1D, S_B1E, S_B2, S_B3,
        S_R0B, S_R0C, S_R0D, S_R1, S_R2,
        S_DONE
    } st_e;
    st_e st;

    // ---------------------------------------------------------------- storage
    logic signed [MW-1:0] mm_w [0:N-1];

    logic        [VW-1:0] vm_w [0:N-1];

    logic signed [EW-1:0] ve_w [0:N-1];

    logic signed [GW-1:0] g_w  [0:N-1];

    logic        [3:0]    wc_w [0:N-1];

    (* ram_style = "distributed" *) logic        [VW-1:0] vm_a [0:N-1];

    (* ram_style = "distributed" *) logic signed [EW-1:0] ve_a [0:N-1];

    logic        [VW-1:0] vm_f [0:N-1];
    logic signed [EW-1:0] ve_f [0:N-1];
    logic        [3:0]    wc_new [0:N-1];

    logic signed [MW-1:0] mm_f [0:N-1];
    logic signed [63:0]   dw_f [0:N-1];
    logic signed [63:0]   err_f[0:N-1];

    (* ram_style = "distributed" *) logic signed [63:0] S_w [0:N-1];

    (* ram_style = "distributed" *) logic signed [63:0] W_w [0:N-1];

    (* ram_style = "distributed" *) logic signed [63:0] E_w [0:N-1];

    (* ram_style = "distributed" *) logic signed [63:0] P_w [0:N-1];

    logic signed [47:0] TGT_w [0:N-1];

    (* ram_style = "distributed" *) logic signed [EW-1:0] e2_w [0:N-1];
    logic [6:0] e1bl_w [0:N-1];
    logic [6:0] wbl_w  [0:N-1];
    logic [6:0] swbl_w [0:N-1];
    logic [6:0] w2bl_w [0:N-1];
    logic [6:0] gbl_w  [0:N-1];
    logic [6:0] r1bl_w [0:N-1];
    logic v5_hi_w [0:N-1];
    logic v5_zero_w [0:N-1];
    logic v5_z1_w [0:N-1];
    logic v5_z2_w [0:N-1];
    logic signed [EW-1:0] v5_ec_w [0:N-1];
    logic signed [8:0] v5_shh_w [0:N-1];
    logic signed [8:0] v5_shl_w [0:N-1];
    logic signed [EW-1:0] v5_tp1_w [0:N-1];
    logic signed [EW-1:0] v5_tp2_w [0:N-1];
    logic signed [EW-1:0] v5_e1v_w [0:N-1];
    logic signed [EW-1:0] v5_e2v_w [0:N-1];
    logic [6:0] v6bl_w [0:N-1];
    logic v6zero_w [0:N-1];
    logic v5b_v;
    logic [4:0] v5b_idx;
    logic v5c_v;
    logic [4:0] v5c_idx;
    logic v5c_hi, v5c_z1, v5c_zr;
    logic signed [EW-1:0] v5c_ec, v5c_e1v, v5c_e2v;
    logic blp_v;
    logic [4:0] blp_idx;
    logic [17:0] blp_p;
    logic blq_v;
    logic [4:0] blq_idx;
    logic [6:0] blq_bl;
    logic bls_v;
    logic [4:0] bls_idx;
    logic [6:0] bls_sn;
    logic v2q_v;
    logic [4:0] v2q_idx;
    logic [6:0] v2q_bl;
    logic [63:0] err_mag_w [0:N-1];

    (* ram_style = "distributed" *) logic                 live_w [0:N-1];


    logic [PW-1:0]        P_r, pg_r;
    logic signed [AW-1:0] ct_r, at_r;
    logic signed [63:0]   ct2_r;
    logic signed [EW-1:0] ws_r, ws_new_r;
    logic signed [EW-1:0] me_r, me_res;
    logic signed [EW-1:0] e1_r, e2e_r, ec_r, ec2_r;
    logic signed [EW-1:0] ebmax_r, topmax_r;
    logic signed [8:0]    s1_sh_r, s2_sh_r;
    logic signed [EW-1:0] flmin_r, cap_r;
    logic [6:0]           s0_r, s1b_r;
    logic                 over_r;
    logic [63:0]          amax64_r;
    logic [47:0]          amax48_r;
    logic signed [63:0]   bnd_r, nbnd_r;
    logic [6:0]           bnd_bl_r;
    logic [63:0]          bnd_abs_r;
    logic [6:0]           a1_k1_w [0:N-1];
    logic signed [8:0]    a1_sh_w [0:N-1];
    logic signed [8:0]    i2_sh_w [0:N-1];
    logic signed [8:0]    a5_sh_w [0:N-1];
    logic [6:0]           v2_sg_w [0:N-1];
    logic signed [EW-1:0] v2_e2v_w [0:N-1];
    logic signed [EW-1:0] i2_e2p_w [0:N-1];
    logic signed [63:0]   i2_evc_w [0:N-1];
    logic                 i2_live_w [0:N-1];
    logic                 i2_clip_w [0:N-1];
    logic                 r1_nz_w [0:N-1];
    logic [6:0]           r1_k_w [0:N-1];
    logic [6:0]           r1_thr_w [0:N-1];
    logic signed [EW-1:0] r1_fl_w [0:N-1];
    logic                 r0d1_v, r0d1_nz;
    logic [4:0]           r0d1_idx;
    logic [6:0]           r0d1_k_w, r0d1_thr_w;
    logic signed [EW-1:0] r0d1_fl_w;
    logic [63:0]          b1_mag_q;
    logic                 b1_v_q;
    logic                 i5p_v, i5p_lv;
    logic [3:0]           i5p_tag;
    logic signed [63:0]   i5p_val;
    logic                 i5t_v;
    logic signed [EW-1:0] i5t_t1, i5t_t2;
    logic                 i2p_v, i2p_gtb, i2p_gtn, i2p_vmnz;
    logic [4:0]           i2p_idx;
    logic signed [63:0]   i2p_e1;
    logic                 ap_v;
    logic [4:0]           ap_idx;
    logic signed [63:0]   ap_val;
    logic                 a3p_v, a3p_live, a3p_clip;
    logic [3:0]           a3p_tag;
    logic signed [EW-1:0] a3p_e2cl;
    logic                 i5a_v, i5a_lv;
    logic [3:0]           i5a_tag;
    logic [63:0]          i5a_mag;
    logic                 i5s_v, i5s_lv;
    logic [3:0]           i5s_tag;
    logic [17:0]          i5s_p;
    logic                 m1p_v, m1p_m2;
    logic signed [63:0]   m1p_val;
    logic                 m1a_v, m1a_m2;
    logic [63:0]          m1a_mag;
    logic                 m1s_v, m1s_m2;
    logic [17:0]          m1s_p;
    logic                 m1b_v, m1b_m2;
    logic [6:0]           m1b_bl;
    logic                 ss_p_v, ss_p_s2, ss_p_sign;
    logic [3:0]           ss_p_tag;
    logic [47:0]          ss_p_val, ss_p_hi;
    logic                 ss_a_v, ss_a_s2;
    logic [3:0]           ss_a_tag;
    logic signed [47:0]   ss_a_dec;
    logic [47:0]          ss_a_hi;
    logic                 ss_b_v, ss_b_s2;
    logic [3:0]           ss_b_tag;
    logic signed [48:0]   ss_b_diff;
    logic                 ss_c_v, ss_c_s2;
    logic [3:0]           ss_c_tag;
    logic signed [47:0]   ss_c_val;
    logic                 ss_d_v, ss_d_s2;
    logic [3:0]           ss_d_tag;
    logic [63:0]          ss_d_mag;
    logic                 ss_busy;
    logic [4:0]           hot_cnt, inj_cnt;
    logic [5:0]           clip_cnt;
    logic                 enc_clip_r;
    logic                 i1_issued;

    logic [4:0] cnt;
    logic [5:0] pend;
    logic [4:0] a4s_cnt;
    logic [3:0] ci;
    assign ci = cnt[3:0];
    assign ss_busy = ss_p_v || ss_a_v || ss_b_v || ss_c_v || ss_d_v;

    logic signed [EW-1:0] pg_s;
    always_comb pg_s = $signed({{(EW-PW){1'b0}}, pg_r});

    // ---------------------------------------------------------------- shared units
    logic                     mul_req_valid, mul_req_ready, mul_issue;
    logic signed [63:0]       mul_req_a, mul_req_b, mul_rsp_p;
    logic [3:0]               mul_req_tag, mul_rsp_tag;
    logic [31:0]              mul_req_md, mul_rsp_md;
    logic                     mul_rsp_valid;

    opt_mul_low4 u_mul (
        .clk(clk), .clr(clr),
        .req_valid(mul_req_valid), .req_ready(mul_req_ready),
        .req_a(mul_req_a), .req_b(mul_req_b), .req_tag(mul_req_tag), .req_md(mul_req_md),
        .rsp_valid(mul_rsp_valid), .rsp_p(mul_rsp_p), .rsp_tag(mul_rsp_tag), .rsp_md(mul_rsp_md));
    assign mul_issue = mul_req_valid && mul_req_ready;

    logic                     sh0_in_valid, sh0_out_valid;
    logic [1:0]               sh0_in_mode;
    logic signed [63:0]       sh0_in_v, sh0_out_q;
    logic signed [8:0]        sh0_in_s;
    logic [3:0]               sh0_in_tag, sh0_out_tag;

    opt_shift_pipe u_sh0 (
        .clk(clk), .clr(clr),
        .in_valid(sh0_in_valid), .in_mode(sh0_in_mode), .in_v(sh0_in_v),
        .in_s(sh0_in_s), .in_tag(sh0_in_tag),
        .out_valid(sh0_out_valid), .out_q(sh0_out_q), .out_tag(sh0_out_tag));

    logic                     sh1_in_valid, sh1_out_valid;
    logic [1:0]               sh1_in_mode;
    logic signed [63:0]       sh1_in_v, sh1_out_q;
    logic signed [8:0]        sh1_in_s;
    logic [3:0]               sh1_in_tag, sh1_out_tag;

    opt_shift_pipe u_sh1 (
        .clk(clk), .clr(clr),
        .in_valid(sh1_in_valid), .in_mode(sh1_in_mode), .in_v(sh1_in_v),
        .in_s(sh1_in_s), .in_tag(sh1_in_tag),
        .out_valid(sh1_out_valid), .out_q(sh1_out_q), .out_tag(sh1_out_tag));

    logic                     vp_in_valid, vp_in_sign, vp_out_valid;
    logic [39:0]              vp_in_vm;
    logic signed [10:0]       vp_in_ve;
    logic [3:0]               vp_in_tag, vp_out_tag;
    logic [30:0]              vp_out_mant;
    logic signed [10:0]       vp_out_re;

    opt_vpow_pipe u_vp (
        .clk(clk), .clr(clr),
        .in_valid(vp_in_valid), .in_sign(vp_in_sign), .in_vm(vp_in_vm), .in_ve(vp_in_ve), .in_tag(vp_in_tag),
        .out_valid(vp_out_valid), .out_mant(vp_out_mant), .out_re(vp_out_re), .out_tag(vp_out_tag));

    logic               enc_start_w, enc_done_w, enc_clip_w, enc_nan_w;
    payload_t           enc_p_w [0:N-1];
    scale_t             enc_scale_w;
    logic signed [ACC_W-1:0] enc_v_w [0:N-1];
    logic               enc_vs_w [0:N-1];
    always_comb begin
        for (int i = 0; i < N; i++) begin
            enc_vs_w[i] = TGT_w[i][47];
            enc_v_w[i]  = TGT_w[i][47] ? $signed(48'(~TGT_w[i] + 48'd1)) : $signed(TGT_w[i]);
        end
    end
    generate if (!BIAS) begin : g_enc
        enc_block #(.FMT(SCALE_UE6M2), .LANES(N), .QUNITS(QUNITS), .STOCH(STOCH)) u_enc (
            .clk(clk), .clr(clr), .seed_bus(seed_bus), .p_exp(9'(P_r)),
            .start(enc_start_w), .up(1'b0), .v(enc_v_w), .vs(enc_vs_w),
            .amax($signed(48'(amax48_r))), .amax_ok(1'b1), .amax_take(),
            .p(enc_p_w), .scale(enc_scale_w), .clip(enc_clip_w), .nan(enc_nan_w),
            .done(enc_done_w), .draw_dbg());
    end else begin : g_noenc
        assign enc_done_w  = 1'b0;
        assign enc_clip_w  = 1'b0;
        assign enc_nan_w   = 1'b0;
        assign enc_scale_w = '0;
        for (genvar gi = 0; gi < N; gi++) assign enc_p_w[gi] = '0;
    end endgenerate
    assign enc_start_w = (!BIAS) && (st == S_ENC_GO);

    // ---------------------------------------------------------------- combinational pass decode
    logic is_mul_st, is_sh_st, is_vp_st, is_sh_dual;
    always_comb begin
        is_mul_st = (st == S_M1) || (st == S_M2) ||
                    (st == S_V1) || (st == S_V3) || (st == S_V4) ||
                    (st == S_A3) || (st == S_A4) ||
                    (st == S_I4) || (st == S_I5);
        is_sh_st  = (st == S_M3) || (st == S_V2) || (st == S_V5) || (st == S_V6) ||
                    (st == S_A1) || (st == S_A5) || (st == S_A6) ||
                    (st == S_S1) || (st == S_S2) ||
                    (st == S_I1) || (st == S_I2) || (st == S_I6) ||
                    (st == S_B2) || (st == S_B3) || (st == S_R1);
        is_sh_dual = (st == S_M3) || (st == S_V5) || (st == S_I6);
        is_vp_st  = (st == S_A2) || (st == S_I3);
    end

    // ---------------------------------------------------------------- combinational intermediates
    logic [63:0] v2_ag;
    logic [6:0]  v2_bl, v2_sg;
    logic signed [EW-1:0] v2_e2v;
    logic signed [EW-1:0] v5_e1v, v5_e2v, v5_ec, v5_eh, v5_el;
    logic signed [63:0] v5_t1, v5_t2, v5_th, v5_tl;
    logic signed [EW-1:0] v5_tp1, v5_tp2, v5_top;
    logic v5_hi, v5_zero, v5_thz, v5_tlz;
    logic [6:0] v6_bls;
    logic v6_zero;

    logic signed [63:0] a1_s, a1_mn2_unused;
    logic [6:0] a1_k1;
    logic a1_live, a1_hot;

    logic signed [63:0] a3_mn2, a3_rm2;
    logic [6:0] a3_k1;
    logic a3_live, a3_hot, a3_clip_inc;
    logic signed [EW-1:0] a3_re, a3_re_use, a3_e2v, a3_e2cl;

    logic signed [63:0] i2_e1, i2_evc;
    logic [6:0] i2_bl, i2_sn;
    logic i2_live, i2_clip_inc;
    logic signed [EW-1:0] i2_e2p;

    logic signed [63:0] r1_vm;
    logic signed [EW-1:0] r1_fl;
    logic r1_nz;
    logic [6:0] r1_bl, r1_k, r1_shthr;

    logic signed [63:0] i4_tmp, i4_en, i4_sq;
    logic signed [63:0] i4_se, i4_e2p, i4_e2p2;
    logic i4_live;
    logic i4p_v, i4s_v, i4t_v;
    logic signed [63:0] i4p_p;
    logic [3:0] i4p_tag, i4s_tag, i4t_tag;
    logic i4p_lv, i4s_lv, i4t_lv;
    logic signed [EW-1:0] i4p_ep, i4p_sep, i4s_ep, i4s_sep, i4t_ep2;
    logic [57:0] i4s_mag;
    logic i4s_sign, i4t_sign;
    logic [33:0] i4t_hi;

    logic signed [63:0] i5_tmp;
    logic signed [EW-1:0] i5_e2p2;
    logic i5_live;

    logic signed [63:0] m1_mm64, m2_g64;
    always_comb m1_mm64 = sxMW(mm_w[ci]);
    always_comb m2_g64  = sxGW(g_w[ci]);

    // V2: abs(g), scale, e2v (magnitude and bit length prepared in V1B/V1C)
    always_comb begin
        v2_ag = err_mag_w[ci];
        v2_bl = gbl_w[ci];
        v2_sg = v2_sg_w[ci];
        v2_e2v = v2_e2v_w[ci];
    end

    // V5: align the two squared/v products under the block top (metadata prepared in V5A)
    always_comb begin
        v5_t1 = E_w[ci];
        v5_t2 = W_w[ci];
        v5_hi = v5_hi_w[ci];
        v5_zero = v5_zero_w[ci];
        v5_ec = v5_ec_w[ci];
        if (v5_hi) begin
            v5_th = v5_t1;
            v5_tl = v5_t2;
        end else begin
            v5_th = v5_t2;
            v5_tl = v5_t1;
        end
        v5_thz = v5_hi ? v5_z1_w[ci] : v5_z2_w[ci];
        v5_tlz = v5_hi ? v5_z2_w[ci] : v5_z1_w[ci];
    end

    // V6: normalize the aligned sum
    always_comb begin
        v6_bls = v6bl_w[ci];
        v6_zero = v6zero_w[ci];
    end

    // A1: meta for the Adam first shift
    always_comb begin
        a1_s = S_w[ci];
        a1_live = (a1_s != 64'sd0) && (vm_a[ci] != '0);
        a1_hot = a1_live && ((((-$signed(ve_a[ci])) - 11'sd39) >>> 1) >= 11'sd24);
        a1_k1 = a1_k1_w[ci];
    end

    // A3: mn2, rm2, e2 clip
    always_comb begin
        logic [33:0] mn2w;
        logic [30:0] rmw;
        logic [6:0]  k1w;
        logic signed [EW-1:0] rew;
        mn2w = W_w[ci][33:0];
        k1w  = W_w[ci][40:34];
        a3_live = W_w[ci][41];
        a3_hot  = W_w[ci][42];
        a3_mn2 = $signed({{30{mn2w[33]}}, mn2w});
        rmw = E_w[ci][30:0];
        rew = $signed(E_w[ci][41:31]);
        a3_re = rew;
        a3_rm2 = a3_hot ? 64'sd64 : sr24f($signed({33'd0, rmw}));
        a3_k1 = k1w;
        a3_re_use = a3_hot ? (11'sd24 - 11'sd30) : rew;
        a3_e2v = ec_r + EW'(a3_k1) + a3_re_use + EW'(4);
        a3_clip_inc = a3_live && ((a3_e2v < E2_MIN) || (a3_e2v > E2_MAX));
        a3_e2cl = (a3_e2v < E2_MIN) ? E2_MIN : ((a3_e2v > E2_MAX) ? E2_MAX : a3_e2v);
    end

    // I2: injection guard and first scale
    // The guard bounds are symmetric, so bit length of the clamped value is the minimum
    // of the unclamped bit length and the bound bit length. This removes the clamp
    // compare carry chain from the shift-amount path; the value path still clamps.
    always_comb begin
        i2_e1 = 64'sd0;
        i2_evc = i2_evc_w[ci];
        i2_clip_inc = i2_clip_w[ci];
        i2_live = i2_live_w[ci];
        i2_bl = 7'd0;
        i2_sn = 7'd0;
        i2_e2p = i2_e2p_w[ci];
    end

    // R1: threshold and flmin candidate (vm bit length prepared in R0B/R0C)
    always_comb begin
        r1_vm = $signed({24'd0, vm_a[ci]});
        r1_nz = r1_nz_w[ci];
        r1_bl = r1bl_w[ci];
        r1_k  = r1_k_w[ci];
        r1_fl = r1_fl_w[ci];
        r1_shthr = r1_thr_w[ci];
    end

    // I4/I5 operand decode and multiplier metadata
    always_comb begin
        i4_en = $signed({{38{W_w[ci][25]}}, W_w[ci][25:0]});
        i4_sq = $signed({33'd0, E_w[ci][30:0]});
        i4_live = W_w[ci][37];
        i4_e2p = $signed(W_w[ci][36:26]);
        i4_se = $signed(E_w[ci][41:31]);
    end
    always_comb begin
        i5_tmp = $signed({{30{E_w[ci][33]}}, E_w[ci][33:0]});
        i5_live = E_w[ci][45];
        i5_e2p2 = $signed(E_w[ci][44:34]);
    end

    // ---------------------------------------------------------------- shift metadata pipeline
    logic [63:0] sh_md_in, sh_md1, sh_md2, sh_md3, sh_md4, sh_md5;

    always_comb begin
        sh_md_in = 64'd0;
        case (st)
            S_M3: begin
                sh_md_in[0] = (W_w[ci] == 64'sd0);
                sh_md_in[1] = (E_w[ci] == 64'sd0);
            end
            S_V5: begin
                sh_md_in[0] = v5_zero;
                sh_md_in[1] = v5_thz;
                sh_md_in[2] = v5_tlz;
            end
            S_V6: begin
                sh_md_in[0]    = v6_zero;
                sh_md_in[7:1]  = v6_bls;
                sh_md_in[18:8] = e2_w[ci][10:0];
            end
            S_A1: begin
                sh_md_in[6:0] = a1_k1;
                sh_md_in[7]   = a1_live;
                sh_md_in[8]   = a1_hot;
            end
            S_A5: begin
                sh_md_in[0] = live_w[ci];
            end
            S_S1: begin
                sh_md_in[0]    = wc_w[ci][3];
                sh_md_in[48:1] = dw_f[ci][47:0];
            end
            S_S2: begin
                sh_md_in[0]    = wc_new[ci][3];
                sh_md_in[48:1] = TGT_w[ci][47:0];
            end
            S_I2: begin
                sh_md_in[10:0] = i2_e2p;
                sh_md_in[11]   = i2_live;
            end
            S_I6: begin
                sh_md_in[0] = (S_w[ci] == 64'sd0);
                sh_md_in[1] = (W_w[ci] == 64'sd0);
            end
            S_R1: begin
                sh_md_in[0]     = r1_nz;
                sh_md_in[11:1]  = r1_fl;
                sh_md_in[51:12] = r1_vm[39:0];
            end
            default: ;
        endcase
    end

    // ---------------------------------------------------------------- operand muxes
    always_comb begin
        mul_req_valid = 1'b0;
        mul_req_a = 64'sd0;
        mul_req_b = 64'sd0;
        mul_req_tag = ci;
        mul_req_md = 32'd0;
        if (is_mul_st && (cnt < N)) begin
            mul_req_valid = 1'b1;
            case (st)
                S_M1: begin mul_req_a = m1_mm64; mul_req_b = 64'sd58982; end
                S_M2: begin mul_req_a = m2_g64;  mul_req_b = 64'sd6554;  end
                S_V1: begin mul_req_a = $signed({24'd0, vm_w[ci]}); mul_req_b = 64'sd65470; end
                S_V3: begin mul_req_a = P_w[ci]; mul_req_b = P_w[ci]; end
                S_V4: begin mul_req_a = W_w[ci]; mul_req_b = 64'sd66; end
                S_A3: begin mul_req_a = a3_mn2; mul_req_b = a3_rm2; end
                S_A4: begin mul_req_a = E_w[ci]; mul_req_b = ct2_r; end
                S_I4: begin
                    mul_req_a = i4_en; mul_req_b = i4_sq;
                    mul_req_md[0] = i4_live;
                    mul_req_md[11:1] = i4_e2p[10:0];
                    mul_req_md[22:12] = i4_se[10:0];
                end
                S_I5: begin
                    mul_req_a = i5_tmp; mul_req_b = sx48(at_r[47:0]);
                    mul_req_md[0] = i5_live;
                    mul_req_md[11:1] = i5_e2p2[10:0];
                end
                default: ;
            endcase
        end
    end

    always_comb begin
        sh0_in_valid = 1'b0;
        sh0_in_mode  = 2'd0;
        sh0_in_v     = 64'sd0;
        sh0_in_s     = 9'sd0;
        sh0_in_tag   = ci;
        sh1_in_valid = 1'b0;
        sh1_in_mode  = 2'd0;
        sh1_in_v     = 64'sd0;
        sh1_in_s     = 9'sd0;
        sh1_in_tag   = ci;
        if (is_sh_st && (cnt < N)) begin
            sh0_in_valid = 1'b1;
            if (is_sh_dual) sh1_in_valid = 1'b1;
            case (st)
                S_M3: begin
                    sh0_in_mode = 2'd0; sh0_in_v = W_w[ci]; sh0_in_s = s1_sh_r;
                    sh1_in_mode = 2'd0; sh1_in_v = E_w[ci]; sh1_in_s = s2_sh_r;
                end
                S_V2: begin
                    sh0_in_mode = 2'd0; sh0_in_v = $signed(v2_ag); sh0_in_s = -9'(signed'(v2_sg));
                end
                S_V5: begin
                    sh0_in_mode = 2'd0; sh0_in_v = v5_th;
                    sh0_in_s = v5_shh_w[ci];
                    sh1_in_mode = 2'd0; sh1_in_v = v5_tl;
                    sh1_in_s = v5_shl_w[ci];
                end
                S_V6: begin
                    sh0_in_mode = 2'd0; sh0_in_v = P_w[ci];
                    sh0_in_s = 9'sd40 - 9'(v6_bls);
                end
                S_A1: begin
                    sh0_in_mode = 2'd0; sh0_in_v = a1_s;
                    sh0_in_s = a1_sh_w[ci];
                end
                S_A5: begin
                    sh0_in_mode = 2'd0; sh0_in_v = W_w[ci];
                    sh0_in_s = a5_sh_w[ci];
                end
                S_A6: begin
                    sh0_in_mode = 2'd0; sh0_in_v = P_w[ci];
                    sh0_in_s = 9'(ebmax_r) + 9'sd68 - 9'(P_r);
                end
                S_S1: begin
                    logic [6:0] dn;
                    dn = 7'((4 + ws_r[1:0]) * mag4(wc_w[ci][2:0]));
                    sh0_in_mode = 2'd0; sh0_in_v = $signed({57'd0, dn});
                    sh0_in_s = 9'(ws_r >> 2) + 9'sd34 - 9'(P_r);
                end
                S_S2: begin
                    logic [6:0] dn;
                    dn = 7'((4 + ws_new_r[1:0]) * mag4(wc_new[ci][2:0]));
                    sh0_in_mode = 2'd0; sh0_in_v = $signed({57'd0, dn});
                    sh0_in_s = 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
                end
                S_I1: begin
                    sh0_in_mode = 2'd0; sh0_in_v = $signed(64'(2 + ws_new_r[1:0]));
                    sh0_in_s = 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
                    sh0_in_valid = !i1_issued;
                end
                S_I2: begin
                    sh0_in_mode = 2'd0; sh0_in_v = i2_evc;
                    sh0_in_s = i2_sh_w[ci];
                end
                S_I6: begin
                    sh0_in_mode = 2'd0; sh0_in_v = S_w[ci];
                    sh0_in_s = ec_r - ec2_r;
                    sh1_in_mode = 2'd0; sh1_in_v = W_w[ci];
                    sh1_in_s = e2_w[ci] - ec2_r;
                end
                S_B2: begin
                    sh0_in_mode = 2'd1; sh0_in_v = S_w[ci];
                    sh0_in_s = 9'(signed'(s0_r));
                end
                S_B3: begin
                    sh0_in_mode = 2'd1; sh0_in_v = S_w[ci];
                    sh0_in_s = 9'(signed'(s1b_r));
                end
                S_R1: begin
                    sh0_in_mode = 2'd2; sh0_in_v = $signed(64'(SQRT2_Q62));
                    sh0_in_s = 9'(r1_shthr);
                end
                default: begin
                    sh0_in_valid = 1'b0;
                    sh1_in_valid = 1'b0;
                end
            endcase
        end
    end

    always_comb begin
        vp_in_valid = 1'b0;
        vp_in_sign  = 1'b0;
        vp_in_vm    = 40'd0;
        vp_in_ve    = 11'sd0;
        vp_in_tag   = ci;
        if (is_vp_st && (cnt < N)) begin
            vp_in_valid = 1'b1;
            vp_in_vm = vm_a[ci];
            vp_in_ve = ve_a[ci];
            vp_in_sign = (st == S_I3);
        end
    end

    // ---------------------------------------------------------------- sequential state machine
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            done <= 1'b0;
            cnt <= 5'd0;
            pend <= 6'd0;
            a4s_cnt <= 5'd0;
            P_r <= '0; pg_r <= '0; ct_r <= '0; at_r <= '0; ct2_r <= '0;
            me_r <= '0; me_res <= '0; ws_r <= '0; ws_new_r <= '0;
            e1_r <= '0; e2e_r <= '0; ec_r <= '0; ec2_r <= '0;
            ebmax_r <= NEG_E; topmax_r <= NEG_E;
            s1_sh_r <= '0; s2_sh_r <= '0; flmin_r <= 11'sd1023; cap_r <= '0;
            s0_r <= '0; s1b_r <= '0; over_r <= 1'b0;
            amax64_r <= '0; amax48_r <= '0;
            bnd_r <= '0; nbnd_r <= '0; bnd_bl_r <= '0; bnd_abs_r <= '0;
            b1_mag_q <= 64'd0; b1_v_q <= 1'b0;
            i5p_v <= 1'b0; i5p_lv <= 1'b0; i5p_tag <= 4'd0; i5p_val <= 64'sd0;
            i5t_v <= 1'b0; i5t_t1 <= '0; i5t_t2 <= '0;
            i2p_v <= 1'b0; i2p_gtb <= 1'b0; i2p_gtn <= 1'b0; i2p_vmnz <= 1'b0;
            i4p_v <= 1'b0; i4s_v <= 1'b0; i4t_v <= 1'b0;
            i4p_p <= 64'sd0; i4p_tag <= 4'd0; i4p_lv <= 1'b0; i4p_ep <= '0; i4p_sep <= '0;
            i4s_tag <= 4'd0; i4s_lv <= 1'b0; i4s_ep <= '0; i4s_sep <= '0; i4s_mag <= 58'd0; i4s_sign <= 1'b0;
            i4t_tag <= 4'd0; i4t_lv <= 1'b0; i4t_ep2 <= '0; i4t_sign <= 1'b0; i4t_hi <= 34'd0;
            i2p_idx <= 5'd0; i2p_e1 <= 64'sd0;
            ap_v <= 1'b0; ap_idx <= 5'd0; ap_val <= 64'sd0;
            a3p_v <= 1'b0; a3p_live <= 1'b0; a3p_clip <= 1'b0; a3p_tag <= 4'd0; a3p_e2cl <= '0;
            i5a_v <= 1'b0; i5a_lv <= 1'b0; i5a_tag <= 4'd0; i5a_mag <= 64'd0;
            i5s_v <= 1'b0; i5s_lv <= 1'b0; i5s_tag <= 4'd0; i5s_p <= 18'd0;
            m1p_v <= 1'b0; m1p_m2 <= 1'b0; m1p_val <= 64'sd0;
            m1a_v <= 1'b0; m1a_m2 <= 1'b0; m1a_mag <= 64'd0;
            m1s_v <= 1'b0; m1s_m2 <= 1'b0; m1s_p <= 18'd0;
            m1b_v <= 1'b0; m1b_m2 <= 1'b0; m1b_bl <= 7'd0;
            ss_p_v <= 1'b0; ss_p_s2 <= 1'b0; ss_p_sign <= 1'b0; ss_p_tag <= 4'd0; ss_p_val <= 48'd0; ss_p_hi <= 48'd0;
            ss_a_v <= 1'b0; ss_a_s2 <= 1'b0; ss_a_tag <= 4'd0; ss_a_dec <= 48'sd0; ss_a_hi <= 48'd0;
            ss_b_v <= 1'b0; ss_b_s2 <= 1'b0; ss_b_tag <= 4'd0; ss_b_diff <= 49'sd0;
            ss_c_v <= 1'b0; ss_c_s2 <= 1'b0; ss_c_tag <= 4'd0; ss_c_val <= 48'sd0;
            ss_d_v <= 1'b0; ss_d_s2 <= 1'b0; ss_d_tag <= 4'd0; ss_d_mag <= 64'd0;
            hot_cnt <= '0; inj_cnt <= '0; clip_cnt <= '0; enc_clip_r <= 1'b0;
            i1_issued <= 1'b0;
            v5b_v <= 1'b0; v5b_idx <= 5'd0;
            v5c_v <= 1'b0; v5c_idx <= 5'd0; v5c_hi <= 1'b0; v5c_z1 <= 1'b0; v5c_zr <= 1'b0;
            v5c_ec <= '0; v5c_e1v <= '0; v5c_e2v <= '0;
            blp_v <= 1'b0; blp_idx <= 5'd0; blp_p <= 18'd0;
            blq_v <= 1'b0; blq_idx <= 5'd0; blq_bl <= 7'd0;
            bls_v <= 1'b0; bls_idx <= 5'd0; bls_sn <= 7'd0;
            v2q_v <= 1'b0; v2q_idx <= 5'd0; v2q_bl <= 7'd0;
            sh_md1 <= 64'd0; sh_md2 <= 64'd0; sh_md3 <= 64'd0; sh_md4 <= 64'd0; sh_md5 <= 64'd0;
            r0d1_v <= 1'b0; r0d1_nz <= 1'b0; r0d1_idx <= 5'd0;
            r0d1_k_w <= 7'd0; r0d1_thr_w <= 7'd0; r0d1_fl_w <= '0;
        end else begin
            done <= 1'b0;

            // metadata pipeline tracks the five-register shifter output valid
            sh_md1 <= sh_md_in;
            sh_md2 <= sh_md1;
            sh_md3 <= sh_md2;
            sh_md4 <= sh_md3;
            sh_md5 <= sh_md4;

            // I4 response pipeline: capture, absolute value, round, then sign and write.
            i4p_v <= 1'b0;
            if ((st == S_I4) && mul_rsp_valid) begin
                i4p_v   <= 1'b1;
                i4p_p   <= mul_rsp_p;
                i4p_tag <= mul_rsp_tag;
                i4p_lv  <= mul_rsp_md[0];
                i4p_ep  <= $signed(mul_rsp_md[11:1]);
                i4p_sep <= $signed(mul_rsp_md[22:12]);
            end
            i4s_v <= i4p_v;
            if (i4p_v) begin
                i4s_tag  <= i4p_tag;
                i4s_lv   <= i4p_lv;
                i4s_ep   <= i4p_ep;
                i4s_sep  <= i4p_sep;
                i4s_sign <= i4p_p[63];
                i4s_mag  <= abs64u(i4p_p);
            end
            i4t_v <= i4s_v;
            if (i4s_v) begin
                i4t_tag  <= i4s_tag;
                i4t_lv   <= i4s_lv;
                i4t_ep2  <= i4s_ep + i4s_sep;
                i4t_sign <= i4s_sign;
                i4t_hi   <= i4s_mag[57:24] + {33'd0, i4s_mag[23]};
            end
            // A3 response pipeline: the clamp and maximum update run one clock after the multiply issue.
            a3p_v <= 1'b0;
            if ((st == S_A3) && mul_issue) begin
                a3p_v    <= 1'b1;
                a3p_tag  <= ci;
                a3p_live <= a3_live;
                a3p_e2cl <= a3_e2v;
            end
            if (a3p_v) begin
                logic signed [EW-1:0] e2cl;
                logic clipv;
                clipv = (a3p_e2cl < E2_MIN) || (a3p_e2cl > E2_MAX);
                e2cl  = (a3p_e2cl < E2_MIN) ? E2_MIN : ((a3p_e2cl > E2_MAX) ? E2_MAX : a3p_e2cl);
                e2_w[a3p_tag]   <= e2cl;
                live_w[a3p_tag] <= a3p_live;
                if (a3p_live && clipv) clip_cnt <= clip_cnt + 6'd1;
                if (e2cl > ebmax_r) ebmax_r <= e2cl;
            end

            // I5 bit-length pipeline: split absolute value and leading-one count after the multiplier response.
            i5p_v <= 1'b0;
            if ((st == S_I5) && mul_rsp_valid) begin
                i5p_v   <= 1'b1;
                i5p_tag <= mul_rsp_tag;
                i5p_lv  <= mul_rsp_md[0];
                i5p_val <= mul_rsp_p;
            end
            i5a_v <= i5p_v;
            if (i5p_v) begin
                i5a_tag <= i5p_tag;
                i5a_lv  <= i5p_lv;
                i5a_mag <= abs64u(i5p_val);
            end
            i5s_v <= i5a_v;
            if (i5a_v) begin
                i5s_tag <= i5a_tag;
                i5s_lv  <= i5a_lv;
                i5s_p   <= bl_split(i5a_mag);
            end
            if (i5s_v) begin
                logic [7:0] i5res;
                i5res = bl_finish(i5s_p);
                w2bl_w[i5s_tag] <= i5s_lv ? i5res[6:0] : 7'd0;
            end

            // M1/M2 bit-length pipeline: split absolute value, leading-one count, and topmax update.
            m1p_v <= 1'b0;
            if (((st == S_M1) || (st == S_M2)) && mul_rsp_valid) begin
                m1p_v   <= 1'b1;
                m1p_m2  <= (st == S_M2);
                m1p_val <= mul_rsp_p;
            end
            m1a_v <= m1p_v;
            if (m1p_v) begin
                m1a_m2  <= m1p_m2;
                m1a_mag <= abs64u(m1p_val);
            end
            m1s_v <= m1a_v;
            if (m1a_v) begin
                m1s_m2 <= m1a_m2;
                m1s_p  <= bl_split(m1a_mag);
            end
            m1b_v <= m1s_v;
            if (m1s_v) begin
                logic [7:0] m1res;
                m1res = bl_finish(m1s_p);
                m1b_m2 <= m1s_m2;
                m1b_bl <= m1res[6:0];
            end
            if (m1b_v) begin
                logic signed [EW-1:0] tv;
                tv = (m1b_bl == 7'd0) ? NEG_E : ((m1b_m2 ? e2e_r : e1_r) + EW'(m1b_bl));
                if (tv > topmax_r) topmax_r <= tv;
            end

            // S1/S2 store-project and error pipeline: split negate, difference, clamp, and max update.
            ss_p_v <= 1'b0;
            if (((st == S_S1) || (st == S_S2)) && sh0_out_valid) begin
                ss_p_v    <= 1'b1;
                ss_p_s2   <= (st == S_S2);
                ss_p_sign <= sh_md5[0];
                ss_p_tag  <= sh0_out_tag;
                ss_p_val  <= sh0_out_q[47:0];
                ss_p_hi   <= sh_md5[48:1];
            end
            ss_a_v <= ss_p_v;
            if (ss_p_v) begin
                ss_a_s2  <= ss_p_s2;
                ss_a_tag <= ss_p_tag;
                ss_a_dec <= ss_p_sign ? -$signed(ss_p_val) : $signed(ss_p_val);
                ss_a_hi  <= ss_p_hi;
            end
            ss_b_v <= ss_a_v;
            if (ss_a_v) begin
                logic signed [48:0] d49;
                d49 = ss_a_s2 ? ($signed({ss_a_hi[47], ss_a_hi}) - $signed({ss_a_dec[47], ss_a_dec}))
                              : ($signed({ss_a_dec[47], ss_a_dec}) - $signed({ss_a_hi[47], ss_a_hi}));
                ss_b_s2   <= ss_a_s2;
                ss_b_tag  <= ss_a_tag;
                ss_b_diff <= d49;
            end
            ss_c_v <= ss_b_v;
            if (ss_b_v) begin
                ss_c_s2  <= ss_b_s2;
                ss_c_tag <= ss_b_tag;
                ss_c_val <= clamp49(ss_b_diff);
            end
            ss_d_v <= ss_c_v;
            if (ss_c_v) begin
                ss_d_s2  <= ss_c_s2;
                ss_d_tag <= ss_c_tag;
                if (!ss_c_s2) begin
                    ss_d_mag <= mag48w(ss_c_val);
                end
            end

            // shared handshake counters
            if (is_mul_st) begin
                if (mul_issue) cnt <= cnt + 5'd1;
                pend <= pend + (mul_issue ? 6'd1 : 6'd0) - (mul_rsp_valid ? 6'd1 : 6'd0);
            end
            if (is_sh_st) begin
                if (sh0_in_valid) cnt <= cnt + 5'd1;
                pend <= pend + (sh0_in_valid ? 6'd1 : 6'd0) - (sh0_out_valid ? 6'd1 : 6'd0);
            end
            if (is_vp_st) begin
                if (vp_in_valid) cnt <= cnt + 5'd1;
                pend <= pend + (vp_in_valid ? 6'd1 : 6'd0) - (vp_out_valid ? 6'd1 : 6'd0);
            end

            case (st)
                S_IDLE: begin
                    if (start) begin
                        P_r <= P;
                        pg_r <= pg;
                        ct_r <= ct;
                        at_r <= at;
                        ct2_r <= $signed({52'd0, ct[31:20]});
                        me_r <= me;
                        ws_r <= $signed({{(EW-WW){1'b0}}, ws});
                        e1_r <= me - EW'(16);
                        e2e_r <= $signed({{(EW-PW){1'b0}}, pg}) - EW'(68) - EW'(16);
                        ebmax_r <= NEG_E;
                        topmax_r <= NEG_E;
                        hot_cnt <= '0; inj_cnt <= '0; clip_cnt <= '0; enc_clip_r <= 1'b0;
                        i1_issued <= 1'b0;
                        cnt <= 5'd0; pend <= 6'd0;
                        for (int i = 0; i < N; i++) begin
                            mm_w[i] <= mm[i];
                            vm_w[i] <= vm_i[i];
                            ve_w[i] <= ve_i[i];
                            g_w[i]  <= g[i];
                            wc_w[i] <= wc[i];
                        end
                        st <= S_M1;
                    end
                end

                // ============================================================ m_ema
                S_M1: begin
                    if (mul_rsp_valid) begin
                        W_w[mul_rsp_tag] <= mul_rsp_p;
                    end
                    if (cnt == N && pend == 0 && !m1p_v && !m1a_v && !m1s_v && !m1b_v) begin
            cnt <= 0; st <= S_M2;
                    end
                end
                S_M2: begin
                    if (mul_rsp_valid) begin
                        E_w[mul_rsp_tag] <= mul_rsp_p;
                    end
                    if (cnt == N && pend == 0 && !m1p_v && !m1a_v && !m1s_v && !m1b_v) begin
                        logic signed [EW-1:0] ec;
                        ec = (topmax_r == NEG_E) ? '0 : (topmax_r - EW'(60));
                        ec_r <= ec;
                        s1_sh_r <= 9'(clipv(e1_r - ec));
                        s2_sh_r <= 9'(clipv(e2e_r - ec));
            cnt <= 0; st <= S_M3;
                    end
                end
                S_M3: begin
                    if (sh0_out_valid) begin
                        S_w[sh0_out_tag] <= (sh_md5[0] ? 64'sd0 : sh0_out_q) +
                                            (sh_md5[1] ? 64'sd0 : sh1_out_q);
                    end
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_V1; end
                end

                // ============================================================ v_ema
                S_V1: begin
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        e1bl_w[blp_idx] <= bres[6:0];
                    end
                    if (mul_rsp_valid) begin
                        E_w[mul_rsp_tag] <= mul_rsp_p;
                        blp_p <= bl_split($unsigned(mul_rsp_p));
                        blp_idx <= mul_rsp_tag;
                        blp_v <= 1'b1;
                    end else begin
                        blp_v <= 1'b0;
                    end
          if (cnt == N && pend == 0 && !blp_v) begin cnt <= 0; st <= S_V1B; end
                end
                S_V1B: begin
                    if (ap_v) err_mag_w[ap_idx] <= abs64u(ap_val);
                    if (cnt < N) begin
                        ap_val <= sxGW(g_w[ci]);
                        ap_idx <= ci; ap_v <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0; cnt <= 0; st <= S_V1C;
                    end
                end
                S_V1C: begin
                    if (v2q_v) begin
                        logic [6:0] sg;
                        logic signed [EW-1:0] e2v;
                        sg  = (v2q_bl > 7'd23) ? 7'(v2q_bl - 7'd23) : 7'd0;
                        e2v = EW'(2) * (pg_s - EW'(68) + EW'(sg)) - EW'(16);
                        v2_sg_w[v2q_idx]  <= sg;
                        v2_e2v_w[v2q_idx] <= e2v;
                    end
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        gbl_w[blp_idx] <= bres[6:0];
                        v2q_v <= 1'b1; v2q_idx <= blp_idx; v2q_bl <= bres[6:0];
                    end else begin
                        v2q_v <= 1'b0;
                    end
                    if (cnt < N) begin
                        blp_p <= bl_split(err_mag_w[ci]);
                        blp_v <= 1'b1; blp_idx <= ci;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (blp_v) begin
                        blp_v <= 1'b0;
                    end else if (v2q_v) begin
                        cnt <= 0; st <= S_V2;
                    end
                end
                S_V2: begin
                    if (sh0_in_valid) e2_w[ci] <= v2_e2v;
                    if (sh0_out_valid) P_w[sh0_out_tag] <= sh0_out_q;
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_V3; end
                end
                S_V3: begin
                    if (mul_rsp_valid) W_w[mul_rsp_tag] <= mul_rsp_p;
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_V4; end
                end
                S_V4: begin
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        wbl_w[blp_idx] <= bres[6:0];
                    end
                    if (mul_rsp_valid) begin
                        W_w[mul_rsp_tag] <= mul_rsp_p;
                        blp_p <= bl_split($unsigned(mul_rsp_p));
                        blp_idx <= mul_rsp_tag;
                        blp_v <= 1'b1;
                    end else begin
                        blp_v <= 1'b0;
                    end
          if (cnt == N && pend == 0 && !blp_v) begin cnt <= 0; v5b_v <= 1'b0; v5b_idx <= 5'd0; v5c_v <= 1'b0; st <= S_V5A; end
                end
                S_V5A: begin
                    // stage C: subtract the block exponent and clamp the two shift counts
                    if (v5c_v) begin
                        logic signed [EW-1:0] eh, el, sh, sl;
                        eh = v5c_hi ? (v5c_z1 ? NEG_E : v5c_e1v) : v5c_e2v;
                        el = v5c_hi ? v5c_e2v : (v5c_z1 ? NEG_E : v5c_e1v);
                        sh = clipv(eh - v5c_ec);
                        sl = clipv(el - v5c_ec);
                        v5_shh_w[v5c_idx] <= 9'(sh);
                        v5_shl_w[v5c_idx] <= 9'(sl);
                        v5_hi_w[v5c_idx]   <= v5c_hi;
                        v5_zero_w[v5c_idx] <= v5c_zr;
                        v5_ec_w[v5c_idx]   <= v5c_ec;
                        e2_w[v5c_idx]      <= v5c_ec;
                    end
                    // stage B: compare the two prepared tops and form the block exponent
                    if (v5b_v) begin
                        logic signed [EW-1:0] e1v, e2v, tp1, tp2, top, ec;
                        logic hi, z1, zr;
                        e1v = v5_e1v_w[v5b_idx];
                        e2v = v5_e2v_w[v5b_idx];
                        tp1 = v5_tp1_w[v5b_idx];
                        tp2 = v5_tp2_w[v5b_idx];
                        z1  = v5_z1_w[v5b_idx];
                        hi  = (tp1 >= tp2);
                        top = hi ? tp1 : tp2;
                        zr  = (top == NEG_E);
                        ec  = zr ? '0 : (top - EW'(60));
                        v5c_v   <= 1'b1;
                        v5c_idx <= v5b_idx;
                        v5c_hi  <= hi;
                        v5c_z1  <= z1;
                        v5c_zr  <= zr;
                        v5c_ec  <= ec;
                        v5c_e1v <= e1v;
                        v5c_e2v <= e2v;
                    end else begin
                        v5c_v <= 1'b0;
                    end
                    // stage A: read E/W and form the two candidate tops
                    if (cnt < N) begin
                        logic signed [EW-1:0] e1v, e2v, tp1, tp2;
                        logic z1, z2;
                        z1  = (E_w[ci] == 64'sd0);
                        z2  = (W_w[ci] == 64'sd0);
                        e1v = $signed(ve_w[ci]) - EW'(16);
                        e2v = e2_w[ci];
                        tp1 = z1 ? NEG_E : (e1v + EW'($signed(e1bl_w[ci])));
                        tp2 = z2 ? NEG_E : (e2v + EW'($signed(wbl_w[ci])));
                        v5_z1_w[ci]   <= z1;
                        v5_z2_w[ci]   <= z2;
                        v5_e1v_w[ci]  <= e1v;
                        v5_e2v_w[ci]  <= e2v;
                        v5_tp1_w[ci]  <= tp1;
                        v5_tp2_w[ci]  <= tp2;
                        v5b_v   <= 1'b1;
                        v5b_idx <= ci;
                        if (cnt == 5'(N-1)) begin cnt <= N; end
                        else cnt <= cnt + 5'd1;
                    end else if (v5b_v) begin
                        v5b_v <= 1'b0;
                    end else if (v5c_v) begin
                        v5c_v <= 1'b0;
            cnt <= 0; st <= S_V5;
                    end
                end
                S_V5: begin
                    if (sh0_out_valid) begin
                        P_w[sh0_out_tag] <= ((sh_md5[0] || sh_md5[1]) ? 64'sd0 : sh0_out_q) +
                                            ((sh_md5[0] || sh_md5[2]) ? 64'sd0 : sh1_out_q);
                    end
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_V6A; end
                end
                S_V6A: begin
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        v6bl_w[blp_idx]   <= bres[6:0];
                        v6zero_w[blp_idx] <= bres[7];
                    end
                    if (cnt < N) begin
                        blp_p <= bl_split($unsigned(P_w[ci]));
                        blp_v <= 1'b1; blp_idx <= ci;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (blp_v) begin
            blp_v <= 1'b0; cnt <= 0; st <= S_V6;
                    end
                end
                S_V6: begin
                    if (sh0_out_valid) begin
                        if (sh_md5[0]) begin
                            vm_a[sh0_out_tag] <= '0;
                            ve_a[sh0_out_tag] <= '0;
                        end else begin
                            logic carry;
                            logic [63:0] vmo;
                            logic signed [EW-1:0] ecv;
                            carry = (sh0_out_q >= V_ONE);
                            vmo = carry ? ($unsigned(sh0_out_q) >> 1) : $unsigned(sh0_out_q);
                            ecv = $signed(sh_md5[18:8]);
                            vm_a[sh0_out_tag] <= VW'(vmo);
                            ve_a[sh0_out_tag] <= ecv + EW'(sh_md5[7:1]) - EW'(40) + EW'(carry);
                        end
                    end
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_A0B; end
                end

                // ============================================================ adam_delta
                S_A0B: begin
                    if (ap_v) err_mag_w[ap_idx] <= abs64u(ap_val);
                    if (cnt < N) begin
                        ap_val <= S_w[ci];
                        ap_idx <= ci; ap_v <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0; cnt <= 0; st <= S_A0C;
                    end
                end
                S_A0C: begin
                    if (blp_v) begin
                        logic [7:0] bres;
                        logic [6:0] blv, k1v;
                        bres = bl_finish(blp_p);
                        blv  = bres[6:0];
                        k1v  = (blv > 7'd32) ? 7'(blv - 7'd32) : 7'd0;
                        e1bl_w[blp_idx]  <= blv;
                        swbl_w[blp_idx]  <= blv;
                        a1_k1_w[blp_idx] <= k1v;
                        a1_sh_w[blp_idx] <= -9'(signed'(k1v));
                    end
                    if (cnt < N) begin
                        blp_p <= bl_split(err_mag_w[ci]);
                        blp_v <= 1'b1; blp_idx <= ci;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (blp_v) begin
                        blp_v <= 1'b0; cnt <= 0; st <= S_A1;
                    end
                end
                S_A1: begin
                    if (sh0_in_valid) if (a1_hot) hot_cnt <= hot_cnt + 5'd1;
                    if (sh0_out_valid) begin
                        W_w[sh0_out_tag] <= {21'd0, sh_md5[8], sh_md5[7], sh_md5[6:0], sh0_out_q[33:0]};
                    end
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_A2; end
                end
                S_A2: begin
                    if (vp_out_valid) E_w[vp_out_tag] <= {22'd0, vp_out_re, vp_out_mant};
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_A3; end
                end
                S_A3: begin
                    if (mul_rsp_valid) E_w[mul_rsp_tag] <= mul_rsp_p;
          if (cnt == N && pend == 0 && !a3p_v) begin cnt <= 0; a4s_cnt <= 5'd0; st <= S_A4; end
                end
                S_A4: begin
                    if (a4s_cnt < N) begin
                        a5_sh_w[a4s_cnt] <= 9'(e2_w[a4s_cnt] - ebmax_r);
                        if (a4s_cnt == 5'(N-1)) a4s_cnt <= N;
                        else a4s_cnt <= a4s_cnt + 5'd1;
                    end
                    if (mul_rsp_valid) W_w[mul_rsp_tag] <= mul_rsp_p;
          if (cnt == N && pend == 0 && a4s_cnt == N) begin cnt <= 0; st <= S_A5; end
                end
                S_A5: begin
                    if (sh0_out_valid) P_w[sh0_out_tag] <= sh_md5[0] ? sh0_out_q : 64'sd0;
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_A6; end
                end
                S_A6: begin
                    if (sh0_out_valid) dw_f[sh0_out_tag] <= sh0_out_q;
                    if (cnt == N && pend == 0) begin
            cnt <= 0;
                        if (BIAS) begin
                            amax64_r <= 64'd0;
                            st <= S_B1;
                        end else begin
                            amax48_r <= 48'd0;
                            st <= S_S1;
                        end
                    end
                end

                // ============================================================ store_project (weight)
                S_S1: begin
                    if (ss_c_v && !ss_c_s2) begin
                        TGT_w[ss_c_tag] <= ss_c_val;
                    end
                    if (ss_d_v && !ss_d_s2) begin
                        if (ss_d_mag > amax48_r) amax48_r <= ss_d_mag;
                    end
          if (cnt == N && pend == 0 && !ss_busy) begin cnt <= 0; st <= S_ENC_GO; end
                end
                S_ENC_GO: begin
          cnt <= 0;
                    st <= S_ENC_WAIT;
                end
                S_ENC_WAIT: begin
                    if (enc_done_w) begin
                        for (int i = 0; i < N; i++) wc_new[i] <= enc_p_w[i];
                        ws_new_r <= $signed({{(EW-WW){1'b0}}, enc_scale_w[WW-1:0]});
                        enc_clip_r <= enc_clip_w;
            cnt <= 0;
                        st <= S_S2;
                    end
                end
                S_S2: begin
                    if (ss_c_v && ss_c_s2) begin
                        E_w[ss_c_tag]   <= sx48(ss_c_val);
                        err_f[ss_c_tag] <= sx48(ss_c_val);
                    end
          if (cnt == N && pend == 0 && !ss_busy) begin cnt <= 0; st <= S_I1; end
                end

                // ============================================================ inject (weight)
                S_I1: begin
                    if (sh0_in_valid) i1_issued <= 1'b1;
                    if (sh0_out_valid) begin
                        logic signed [63:0] bv;
                        bv = sh0_out_q <<< 6;
                        bnd_r <= bv;
                        nbnd_r <= -bv;
                        i1_issued <= 1'b0;
            cnt <= 0;
                        st <= S_I1N1;
                    end
                end
                S_I1N1: begin
                    bnd_abs_r <= abs64u(bnd_r);
                    st <= S_I1N2;
                end
                S_I1N2: begin
                    blp_p <= bl_split(bnd_abs_r);
                    st <= S_I1N3;
                end
                S_I1N3: begin
                    logic [7:0] bres;
                    bres = bl_finish(blp_p);
                    bnd_bl_r <= bres[6:0];
                    st <= S_I1B;
                end
                S_I1B: begin
                    if (ap_v) err_mag_w[ap_idx] <= abs64u(ap_val);
                    if (cnt < N) begin
                        ap_val <= E_w[ci];
                        ap_idx <= ci; ap_v <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0; cnt <= 0; st <= S_I1C;
                    end
                end
                S_I1C: begin
                    if (bls_v) begin
                        i2_sh_w[bls_idx]  <= -9'(signed'(bls_sn));
                        i2_e2p_w[bls_idx] <= EW'(P_r) - EW'(68) + EW'(bls_sn) + EW'(4);
                    end
                    if (blq_v) begin
                        logic [6:0] ibl, snv;
                        ibl = (blq_bl > bnd_bl_r) ? bnd_bl_r : blq_bl;
                        snv = (ibl > 7'd24) ? 7'(ibl - 7'd24) : 7'd0;
                        bls_idx <= blq_idx;
                        bls_sn  <= snv;
                    end
                    bls_v <= blq_v;
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        e1bl_w[blp_idx] <= bres[6:0];
                        blq_v <= 1'b1; blq_idx <= blp_idx; blq_bl <= bres[6:0];
                    end else begin
                        blq_v <= 1'b0;
                    end
                    if (cnt < N) begin
                        blp_p <= bl_split(err_mag_w[ci]);
                        blp_v <= 1'b1; blp_idx <= ci;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (blp_v) begin
                        blp_v <= 1'b0;
                    end else if (!blq_v && bls_v) begin
                        cnt <= 0; i2p_v <= 1'b0; st <= S_I1D;
                    end
                end
                S_I1D: begin
                    if (i2p_v) begin
                        logic signed [63:0] evc;
                        logic livev, clipv;
                        evc   = i2p_gtb ? bnd_r : (i2p_gtn ? nbnd_r : i2p_e1);
                        livev = i2p_vmnz && (evc != 64'sd0);
                        clipv = i2p_gtb | i2p_gtn;
                        i2_evc_w[i2p_idx]  <= evc;
                        i2_live_w[i2p_idx] <= livev;
                        i2_clip_w[i2p_idx] <= clipv;
                    end
                    if (cnt < N) begin
                        logic signed [63:0] e1;
                        logic hgtb, heqb, lgtb, hgtn, heqn, lgtn;
                        e1   = E_w[ci];
                        hgtb = $signed(e1[63:32]) > $signed(bnd_r[63:32]);
                        heqb = (e1[63:32] == bnd_r[63:32]);
                        lgtb = (e1[31:0] > bnd_r[31:0]);
                        hgtn = $signed(nbnd_r[63:32]) > $signed(e1[63:32]);
                        heqn = (nbnd_r[63:32] == e1[63:32]);
                        lgtn = (nbnd_r[31:0] > e1[31:0]);
                        i2p_e1   <= e1;
                        i2p_gtb  <= hgtb | (heqb & lgtb);
                        i2p_gtn  <= hgtn | (heqn & lgtn);
                        i2p_vmnz <= (vm_a[ci] != '0);
                        i2p_idx  <= ci;
                        i2p_v    <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (i2p_v) begin
            i2p_v <= 1'b0; cnt <= 0; st <= S_I2;
                    end
                end
                S_I2: begin
                    if (sh0_in_valid && i2_clip_inc) inj_cnt <= inj_cnt + 5'd1;
                    if (sh0_out_valid) begin
                        W_w[sh0_out_tag] <= {26'd0, sh_md5[11], sh_md5[10:0], sh0_out_q[25:0]};
                    end
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_I3; end
                end
                S_I3: begin
                    if (vp_out_valid) E_w[vp_out_tag] <= {22'd0, vp_out_re, vp_out_mant};
          if (cnt == N && pend == 0) begin cnt <= 0; st <= S_I4; end
                end
                S_I4: begin
                    if (i4t_v) begin
                        logic [33:0] tmpv;
                        tmpv = i4t_sign ? (34'd0 - i4t_hi) : i4t_hi;
                        E_w[i4t_tag] <= {18'd0, i4t_lv, i4t_ep2[10:0], tmpv};
                    end
                    if (cnt == N && pend == 0 && !i4p_v && !i4s_v && !i4t_v) begin cnt <= 0; st <= S_I5; end
                end
                S_I5: begin
                    if (mul_rsp_valid) begin
                        logic lv;
                        logic signed [EW-1:0] ep2;
                        logic signed [63:0] p2;
                        lv = mul_rsp_md[0];
                        ep2 = $signed(mul_rsp_md[11:1]);
                        p2 = lv ? mul_rsp_p : 64'sd0;
                        W_w[mul_rsp_tag] <= p2;
                        e2_w[mul_rsp_tag] <= ep2;
                    end
                    if (cnt == N && pend == 0 && !i5p_v && !i5a_v && !i5s_v) begin
                        topmax_r <= NEG_E;
                        i5t_v <= 1'b0;
            cnt <= 0; st <= S_I5T;
                    end
                end
                S_I5T: begin
                    if (i5t_v) begin
                        logic signed [EW-1:0] tm;
                        tm = topmax_r;
                        if (i5t_t1 > tm) tm = i5t_t1;
                        if (i5t_t2 > tm) tm = i5t_t2;
                        topmax_r <= tm;
                    end
                    if (cnt < N) begin
                        logic signed [63:0] p2v;
                        logic signed [EW-1:0] ep2v, t1, t2;
                        p2v = W_w[ci];
                        ep2v = e2_w[ci];
                        t1 = (S_w[ci] == 64'sd0) ? NEG_E : (ec_r + EW'(swbl_w[ci]));
                        t2 = (p2v == 64'sd0) ? NEG_E : (ep2v + EW'(w2bl_w[ci]));
                        i5t_t1 <= t1;
                        i5t_t2 <= t2;
                        i5t_v  <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (i5t_v) begin
                        i5t_v <= 1'b0;
                        cnt <= 0; st <= S_I5TD;
                    end
                end
                S_I5TD: begin
                    ec2_r <= (topmax_r == NEG_E) ? '0 : (topmax_r - EW'(60));
          cnt <= 0; st <= S_I6;
                end
                S_I6: begin
                    if (sh0_out_valid) begin
                        S_w[sh0_out_tag] <= (sh_md5[0] ? 64'sd0 : sh0_out_q) +
                                            (sh_md5[1] ? 64'sd0 : sh1_out_q);
                    end
                    if (cnt == N && pend == 0) begin
                        ec_r <= ec2_r;
                        amax64_r <= 64'd0;
            cnt <= 0; st <= S_B1;
                    end
                end

                // ============================================================ bfp_round
                S_B1: begin
                    if (b1_v_q) begin
                        if (b1_mag_q > amax64_r) amax64_r <= b1_mag_q;
                    end
                    if (cnt < N) begin
                        b1_mag_q <= abs64u(S_w[ci]);
                        b1_v_q   <= 1'b1;
                        cnt      <= cnt + 5'd1;
                    end else begin
                        b1_v_q <= 1'b0;
                        if (b1_v_q) begin
                            cnt <= 0;
                            st  <= S_B1D;
                        end
                    end
                end
                S_B1D: begin
                    blp_p <= bl_split(amax64_r);
                    blp_v <= 1'b1;
                    st <= S_B1E;
                end
                S_B1E: begin
                    logic [7:0] bres;
                    logic [6:0] blA;
                    bres = bl_finish(blp_p);
                    blA  = bres[6:0];
                    s0_r <= (blA > 7'(MBITS-1)) ? (blA - 7'(MBITS-1)) : 7'd0;
                    over_r <= 1'b0;
          cnt <= 0;
                    blp_v <= 1'b0;
                    st <= S_B2;
                end
                S_B2: begin
                    if (sh0_out_valid) begin
                        logic signed [63:0] cap_s;
                        cap_s = $signed((64'd1 << (MBITS-1)) - 64'd1);
                        if (($signed(sh0_out_q) > cap_s) || ($signed(sh0_out_q) < -cap_s))
                            over_r <= 1'b1;
                    end
                    if (cnt == N && pend == 0) begin
                        s1b_r <= s0_r + (over_r ? 7'd1 : 7'd0);
            cnt <= 0; st <= S_B3;
                    end
                end
                S_B3: begin
                    if (sh0_out_valid) mm_f[sh0_out_tag] <= MW'(sh0_out_q);
                    if (cnt == N && pend == 0) begin
                        me_res <= ec_r + EW'(s1b_r);
            cnt <= 0;
                        if (BIAS || !R6) st <= S_DONE;
                        else begin
                            flmin_r <= 11'sd1023;
                            st <= S_R0B;
                        end
                    end
                end

                // ============================================================ v_store_r6
                S_R0B: begin
                    if (cnt < N) begin
                        err_mag_w[ci] <= {24'd0, vm_a[ci]};
                        if (cnt == 5'(N-1)) begin cnt <= 0; st <= S_R0C; end
                        else cnt <= cnt + 5'd1;
                    end
                end
                S_R0C: begin
                    if (blp_v) begin
                        logic [7:0] bres;
                        bres = bl_finish(blp_p);
                        r1bl_w[blp_idx] <= bres[6:0];
                    end
                    if (cnt < N) begin
                        blp_p <= bl_split(err_mag_w[ci]);
                        blp_v <= 1'b1; blp_idx <= ci;
                        if (cnt == 5'(N-1)) cnt <= N;
                        else cnt <= cnt + 5'd1;
                    end else if (blp_v) begin
            blp_v <= 1'b0; cnt <= 0; st <= S_R0D;
                    end
                end
                S_R0D: begin
                    if (r0d1_v) begin
                        r1_nz_w[r0d1_idx]  <= r0d1_nz;
                        r1_k_w[r0d1_idx]   <= r0d1_k_w;
                        r1_fl_w[r0d1_idx]  <= r0d1_fl_w;
                        r1_thr_w[r0d1_idx] <= r0d1_thr_w;
                    end
                    if (cnt < N) begin
                        logic nz;
                        logic [6:0] blv, kv, thr;
                        logic signed [EW-1:0] flv;
                        nz  = (vm_a[ci] != '0);
                        blv = r1bl_w[ci];
                        kv  = (nz && (blv > 7'd0)) ? 7'(blv - 7'd1) : 7'd0;
                        flv = $signed(ve_a[ci]) + EW'(kv);
                        thr = (7'd62 > kv) ? 7'(7'd62 - kv) : 7'd0;
                        r0d1_nz    <= nz;
                        r0d1_k_w   <= kv;
                        r0d1_fl_w  <= flv;
                        r0d1_thr_w <= thr;
                        r0d1_idx   <= ci;
                        r0d1_v     <= 1'b1;
                        if (cnt == 5'(N-1)) cnt <= 5'(N);
                        else cnt <= cnt + 5'd1;
                    end else if (r0d1_v) begin
                        r0d1_v <= 1'b0;
                        cnt <= 0;
                        st  <= S_R1;
                    end
                end
                S_R1: begin
                    if (sh0_in_valid && r1_nz) begin
                        if (r1_fl < flmin_r) flmin_r <= r1_fl;
                    end
                    if (sh0_out_valid) begin
                        logic [39:0] vm_cur;
                        logic [39:0] thr40;
                        logic gt;
                        logic signed [EW-1:0] flv, lv;
                        vm_cur = sh_md5[51:12];
                        if (sh_md5[0]) begin
                            flv = $signed(sh_md5[11:1]);
                            thr40 = sh0_out_q[39:0];
                            gt = (vm_cur > thr40); // 40'(thr), matching v_store_r6
                            lv = flv + EW'(gt);
                            E_w[sh0_out_tag] <= {52'd0, 1'b1, lv[10:0]};
                        end else begin
                            E_w[sh0_out_tag] <= 64'd0;
                        end
                    end
                    if (cnt == N && pend == 0) begin
                        logic signed [EW-1:0] twoe;
                        twoe = -($signed(flmin_r) >>> 1) - ($signed(flmin_r) >>> 1);
                        cap_r <= EW'(62) - twoe;
            cnt <= 0; st <= S_R2;
                    end
                end
                S_R2: begin
                    if (cnt < N) begin
                        logic nz;
                        logic signed [EW-1:0] Lv, Lq;
                        nz = E_w[ci][11];
                        Lv = $signed(E_w[ci][10:0]);
                        if (nz) begin
                            vm_f[ci] <= VW'(1) << (VW - 1);
                            Lq = (Lv < cap_r) ? Lv : cap_r;
                            ve_f[ci] <= Lq - EW'(VW - 1);
                        end else begin
                            vm_f[ci] <= '0;
                            ve_f[ci] <= '0;
                        end
                        if (cnt == 5'(N-1)) st <= S_DONE;
                        else cnt <= cnt + 5'd1;
                    end
                end

                S_DONE: begin
                    done <= 1'b1;
                    st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign busy = (st != S_IDLE);
    assign me_o = me_res;
    assign ws_o = BIAS ? ws_r[WW-1:0] : ws_new_r[WW-1:0];
    assign hot_o = hot_cnt;
    assign clip_o = clip_cnt;
    assign inj_o = inj_cnt;
    assign enc_clip_o = enc_clip_r;

    generate
        for (genvar gi = 0; gi < N; gi++) begin : g_out
            assign mm_o[gi]  = mm_f[gi];
            assign wc_o[gi]  = BIAS ? wc_w[gi] : wc_new[gi];
            assign dw_o[gi]  = dw_f[gi];
            assign err_o[gi] = BIAS ? 64'sd0 : err_f[gi];
            if (BIAS) begin : g_biasv
                assign vm_o[gi] = vm_a[gi];
                assign ve_o[gi] = ve_a[gi];
            end else begin : g_weightv
                assign vm_o[gi] = vm_f[gi];
                assign ve_o[gi] = ve_f[gi];
            end
        end
    endgenerate

endmodule
