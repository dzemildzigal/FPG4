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

    typedef enum logic [6:0] {
        S_IDLE = 7'h00,
        S_M1 = 7'h20,
        S_M2 = 7'h21,
        S_M3 = 7'h40,
        S_V1 = 7'h22,
        S_V1B = 7'h01,
        S_V1C = 7'h02,
        S_V2 = 7'h41,
        S_V3 = 7'h23,
        S_V4 = 7'h24,
        S_V5A = 7'h03,
        S_V5 = 7'h42,
        S_V6A = 7'h04,
        S_V6 = 7'h43,
        S_A1 = 7'h44,
        S_A0B = 7'h05,
        S_A0C = 7'h06,
        S_A2 = 7'h60,
        S_A3 = 7'h25,
        S_A4 = 7'h26,
        S_A5 = 7'h45,
        S_A6 = 7'h46,
        S_S1 = 7'h47,
        S_ENC_GO = 7'h07,
        S_ENC_WAIT = 7'h08,
        S_S2 = 7'h48,
        S_I1 = 7'h49,
        S_I1N1 = 7'h09,
        S_I1N2 = 7'h0a,
        S_I1N3 = 7'h0b,
        S_I1B = 7'h0c,
        S_I1C = 7'h0d,
        S_I1D = 7'h0e,
        S_I2 = 7'h4a,
        S_I3 = 7'h61,
        S_I4 = 7'h27,
        S_I5 = 7'h28,
        S_I5T = 7'h0f,
        S_I5TD = 7'h10,
        S_I6 = 7'h4b,
        S_B1 = 7'h11,
        S_B1D = 7'h12,
        S_B2 = 7'h4c,
        S_B3 = 7'h4d,
        S_R0B = 7'h14,
        S_R0C = 7'h15,
        S_R0D = 7'h16,
        S_R1 = 7'h4e,
        S_R2 = 7'h17,
        S_DONE = 7'h18,
        S_M2E = 7'h19,
        S_M2F = 7'h1a,
        S_M2G = 7'h1b,
        S_I1N1A = 7'h1c,
        S_S1M = 7'h1d
    } st_e;

    function automatic logic auto_state(input logic [6:0] s);
        case (s)
            S_V1B, S_V1C, S_V5A, S_V6A, S_A0B, S_A0C,
            S_I1B, S_I1C, S_I1D, S_I5T, S_B1,
            S_R0B, S_R0C, S_R0D, S_R2: auto_state = 1'b1;
            default: auto_state = 1'b0;
        endcase
    endfunction
    (* fsm_encoding = "user_encoding" *) st_e st;
    logic [54:0] go;
    logic [6:0] succ_w;
    logic done_req;
    logic adv_r;
    wire adv = adv_r;
    assign succ_w =
        (7'(S_M1) & {7{go[0]}}) |
        (7'(S_M2) & {7{go[1]}}) |
        (7'(S_M2E) & {7{go[2]}}) |
        (7'(S_V1) & {7{go[3]}}) |
        (7'(S_V1B) & {7{go[4]}}) |
        (7'(S_V1C) & {7{go[5]}}) |
        (7'(S_V2) & {7{go[6]}}) |
        (7'(S_V3) & {7{go[7]}}) |
        (7'(S_V4) & {7{go[8]}}) |
        (7'(S_V5A) & {7{go[9]}}) |
        (7'(S_V5) & {7{go[10]}}) |
        (7'(S_V6A) & {7{go[11]}}) |
        (7'(S_V6) & {7{go[12]}}) |
        (7'(S_A0B) & {7{go[13]}}) |
        (7'(S_A2) & {7{go[14]}}) |
        (7'(S_A0C) & {7{go[15]}}) |
        (7'(S_A1) & {7{go[16]}}) |
        (7'(S_A3) & {7{go[17]}}) |
        (7'(S_A4) & {7{go[18]}}) |
        (7'(S_A5) & {7{go[19]}}) |
        (7'(S_A6) & {7{go[20]}}) |
        ((BIAS ? 7'(S_B1) : 7'(S_S1)) & {7{go[21]}}) |
        (7'(S_S1M) & {7{go[22]}}) |
        (7'(S_ENC_WAIT) & {7{go[23]}}) |
        (7'(S_S2) & {7{go[24]}}) |
        (7'(S_I1) & {7{go[25]}}) |
        (7'(S_I1N1) & {7{go[26]}}) |
        (7'(S_I1N1A) & {7{go[27]}}) |
        (7'(S_I1N3) & {7{go[28]}}) |
        (7'(S_I1B) & {7{go[29]}}) |
        (7'(S_I1C) & {7{go[30]}}) |
        (7'(S_I1D) & {7{go[31]}}) |
        (7'(S_I2) & {7{go[32]}}) |
        (7'(S_I3) & {7{go[33]}}) |
        (7'(S_I4) & {7{go[34]}}) |
        (7'(S_I5) & {7{go[35]}}) |
        (7'(S_I5T) & {7{go[36]}}) |
        (7'(S_I5TD) & {7{go[37]}}) |
        (7'(S_I6) & {7{go[38]}}) |
        (7'(S_B1) & {7{go[39]}}) |
        (7'(S_B1D) & {7{go[40]}}) |
        (7'(S_B2) & {7{go[41]}}) |
        (7'(S_B3) & {7{go[42]}}) |
        (((BIAS || !R6) ? 7'(S_DONE) : 7'(S_R0B)) & {7{go[43]}}) |
        (7'(S_R0C) & {7{go[44]}}) |
        (7'(S_R0D) & {7{go[45]}}) |
        (7'(S_R1) & {7{go[46]}}) |
        (7'(S_R2) & {7{go[47]}}) |
        (7'(S_DONE) & {7{go[48]}}) |
        (7'(S_M2F) & {7{go[50]}}) |
        (7'(S_M2G) & {7{go[51]}}) |
        (7'(S_M3) & {7{go[52]}}) |
        (7'(S_I1N2) & {7{go[53]}}) |
        (7'(S_ENC_GO) & {7{go[54]}});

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
    logic v5c1_v, v5c1_hi, v5c1_zr;
    logic [4:0] v5c1_idx;
    logic signed [EW-1:0] v5c1_eh, v5c1_el, v5c1_ec;
    logic v5c2_v;
    logic [4:0] v5c2_idx;
    logic v5c2_hi, v5c2_zr;
    logic signed [EW-1:0] v5c2_ec, v5c2_dh, v5c2_dl;
    logic signed [EW-1:0] v5c_ec, v5c_e1v, v5c_e2v;
    logic br_v;
    logic [63:0] br_x;
    logic [4:0] br_idx;
    // Magnitude pipeline: raw input, low/high split, result.
    logic        ar_v, ar_b1;
    logic signed [63:0] ar_x;
    logic [4:0]  ar_idx;
    logic        aa_v, aa_b1, aa_sign, aa_loz;
    logic [31:0] aa_lo, aa_hiraw;
    logic [4:0]  aa_idx;
    logic        ab_v, ab_b1;
    logic [63:0] ab_mag;
    logic [4:0]  ab_idx;
    logic blp_v;
    logic [4:0] blp_idx;
    logic [17:0] blp_p;
    logic blf_v;
    logic [4:0] blf_idx;
    logic [6:0] blf_bl;
    logic blf_zero;
    // Single registered write port for E_w.
    logic        ew_we;
    logic [3:0]  ew_tag;
    logic [63:0] ew_data;
    logic        ew_we_q;
    logic [3:0]  ew_tag_q;
    logic [63:0] ew_data_q;
    logic signed [EW-1:0] r1_lv_c;
    // V5D write stage.
    logic        e2_we;
    logic [3:0]           e2_tag;
    logic signed [EW-1:0] e2_data;
    logic                 e2_we_q;
    logic [3:0]           e2_tag_q;
    logic signed [EW-1:0] e2_data_q;
    // Single registered write ports for W_w, P_w, S_w.
    logic        ww_we;
    logic [3:0]  ww_tag;
    logic [63:0] ww_data;
    logic        ww_we_q;
    logic [3:0]  ww_tag_q;
    logic [63:0] ww_data_q;
    logic        pw_we;
    logic [3:0]  pw_tag;
    logic [63:0] pw_data;
    logic        pw_we_q;
    logic [3:0]  pw_tag_q;
    logic [63:0] pw_data_q;
    logic        sw_we;
    logic [3:0]  sw_tag;
    logic [63:0] sw_data;
    logic        sw_we_q;
    logic [3:0]  sw_tag_q;
    logic [63:0] sw_data_q;
    logic signed [EW-1:0] a3p_e2c;
    logic                 a3p_clipv;
    logic                 r2_busy_q, ss_busy_q;
    logic [47:0]          s1m_w [0:N-1];
    logic [4:0]           s1m_cnt;
    logic [2:0]           s1m_ph;
    logic [47:0]          s1m_x;
    logic                 s1m_gt, s1m_eq;
    logic        v5d_v;
    logic [4:0]  v5d_idx;
    logic signed [8:0] v5d_sh, v5d_sl;
    logic        v5d_hi, v5d_zr;
    logic signed [EW-1:0] v5d_ec;
    // Bound magnitude split.
    logic        bnda_sign, bnda_loz;
    logic [31:0] bnda_lo, bnda_hiraw;
    logic blq_v;
    logic [4:0] blq_idx;
    logic [6:0] blq_bl;
    logic bls_v;
    logic [4:0] bls_idx;
    logic [6:0] bls_sn;
    logic v2q_v;
    logic [4:0] v2q_idx;
    logic [6:0] v2q_bl;
    logic v2r_v;
    logic [4:0] v2r_idx;
    logic [6:0] v2r_sg;
    logic [63:0] err_mag_w [0:N-1];

    (* ram_style = "distributed" *) logic                 live_w [0:N-1];


    logic [PW-1:0]        P_r, pg_r;
    logic signed [AW-1:0] ct_r, at_r;
    logic signed [63:0]   ct2_r;
    logic signed [EW-1:0] ws_r, ws_new_r;
    logic signed [EW-1:0] me_r, me_res;
    logic signed [EW-1:0] e1_r, e2e_r, ec_r, ec2_r;
    logic signed [EW-1:0] ebmax_r, topmax_m_r, topmax_i_r;
    logic signed [EW-1:0] i2e2p_base_r;
    logic signed [8:0]    s1_sh_r, s2_sh_r;
    logic signed [EW-1:0] flmin_r, cap_r;
    logic [6:0]           s0_r, s1b_r;
    logic                 over_r;
    logic [6:0]           amaxbl_r;
    logic [47:0]          amax48_r;
    logic signed [63:0]   bnd_r, nbnd_r;
    logic [6:0]           bnd_bl_r;
    logic [63:0]          bnd_abs_r;
    logic [6:0]           a1_k1_w [0:N-1];
    logic                 a1_live_w [0:N-1];
    logic                 a1_hot_w [0:N-1];
    logic [N-1:0]         wzero_b, ezero_b;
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
    logic                 i5t_v, i5u_v;
    logic signed [EW-1:0] i5t_t1, i5t_t2, i5u_mx;
    logic                 bl_busy_q, ab_busy_q;
    logic                 i2p_v, i2p_gtb, i2p_gtn, i2p_vmnz;
    logic [4:0]           i2p_idx;
    logic signed [63:0]   i2p_e1;
    logic [VW-1:0]        i2p_vm;
    logic                 i2q_v, i2q_gtb, i2q_gtn, i2q_vmnz, i2q_e1nz;
    logic [4:0]           i2q_idx;
    logic signed [63:0]   i2q_e1;
    logic                 bnd_nz_r;
    logic                 i2p_gtb_c, i2p_gtn_c;
    logic                 ap_v;
    logic [4:0]           ap_idx;
    logic signed [63:0]   ap_val;
    // VP request pipeline (three stages: raw read, zero flag, normalized value)
    logic                 vpq_v, vpq_sign;
    logic [VW-1:0]        vpq_vm;
    logic signed [EW-1:0] vpq_ve;
    logic [3:0]           vpq_tag;
    logic                 vpq2_v, vpq2_sign, vpq2_zero;
    logic [VW-1:0]        vpq2_vm;
    logic signed [EW-1:0] vpq2_ve;
    logic [3:0]           vpq2_tag;
    logic                 vpq3_v, vpq3_sign;
    logic [VW-1:0]        vpq3_vm;
    logic signed [EW-1:0] vpq3_ve;
    logic [3:0]           vpq3_tag;
    // R2 raw and write stages
    logic                 r2r_v;
    logic [4:0]           r2r_idx;
    logic [63:0]          r2r_e;
    logic                 r2f_v, r2f_nz;
    logic [4:0]           r2f_idx;
    logic signed [EW-1:0] r2f_lq;
    // R1 response pipeline
    logic                 r1a_v, r1a_nz;
    logic [3:0]           r1a_tag;
    logic signed [EW-1:0] r1a_fl;
    logic                 r1a_hi_gt, r1a_hi_eq, r1a_lo_gt;
    // R0D raw and split stages
    logic                 r0r_v;
    logic [4:0]           r0r_idx;
    logic [VW-1:0]        r0r_vm;
    logic signed [EW-1:0] r0r_ve;
    logic [6:0]           r0r_bl;
    logic                 r0a_v, r0a_nz;
    logic [4:0]           r0a_idx;
    logic signed [EW-1:0] r0a_ve;
    logic [6:0]           r0a_kv, r0a_thr;
    // A1 metadata pipeline
    logic                 a1r_v;
    logic [4:0]           a1r_idx;
    logic [63:0]          a1r_s;
    logic [VW-1:0]        a1r_vm;
    logic signed [EW-1:0] a1r_ve;
    logic                 a1f_v, a1f_snz, a1f_vnz, a1f_hotv;
    logic [4:0]           a1f_idx;
    // V6 response pipeline
    logic                 v6a_v, v6a_z, v6a_carry;
    logic [3:0]           v6a_tag;
    logic [63:0]          v6a_q, v6a_md;
    // M1/M2 bit-length tag and zero flag
    logic [3:0]           m1p_tag, m1a_tag, m1s_tag, m1b_tag;
    logic                 m1b_zero;
    logic                 m1t_v;
    logic signed [EW-1:0] m1t_tv;
    // M2 exponent and clip pipeline
    logic signed [EW-1:0] ec_raw, m2d1, m2d2;
    logic                 topmax_neg;
    // A3 maximum update stage
    logic                 a3q_v, a3q_live;
    logic [3:0]           a3q_tag;
    logic signed [EW-1:0] a3q_e2cl;
    // Shared 64-bit response adder pipeline (M3, V5, I6)
    logic                 add_a_v;
    logic [63:0]          add_a_a, add_a_b;
    logic [3:0]           add_a_tag;
    logic                 add_b_v;
    logic [31:0]          add_b_lo, add_b_hiA, add_b_hiB;
    logic                 add_b_cy;
    logic [3:0]           add_b_tag;
    logic                 add_c_v;
    logic [63:0]          add_c_y;
    logic [3:0]           add_c_tag;
    // V5 stage-A raw and zero/exponent split
    logic                 v5a0_v;
    logic [4:0]           v5a0_idx;
    logic [63:0]          v5a0_E, v5a0_W;
    logic signed [EW-1:0] v5a0_ve, v5a0_e2;
    logic [6:0]           v5a0_e1bl, v5a0_wbl;
    logic                 v5a1_v, v5a1_z1, v5a1_z2;
    logic [4:0]           v5a1_idx;
    logic signed [EW-1:0] v5a1_e1v, v5a1_e2v;
    logic [6:0]           v5a1_e1bl, v5a1_wbl;
    // V5 stage-B split pipeline
    logic                 v5b1_v, v5b2_v;
    logic [4:0]           v5b1_idx, v5b2_idx;
    logic signed [EW-1:0] v5b1_e1v, v5b1_e2v, v5b1_tp1, v5b1_tp2;
    logic                 v5b1_z1, v5b2_hi, v5b2_z1;
    logic signed [EW-1:0] v5b2_e1v, v5b2_e2v, v5b2_top;
    // I4 two-stage limb-magnitude pipeline
    logic                 i4u_v, i4u_lv, i4u_sign;
    logic [3:0]           i4u_tag;
    logic signed [EW-1:0] i4u_ep2;
    logic [7:0]           i4u_xA, i4u_xD;
    logic [8:0]           i4u_xB, i4u_xC;
    logic                 i4u_zA, i4u_zB, i4u_zC;
    logic                 i4v_v, i4v_lv;
    logic [3:0]           i4v_tag;
    logic signed [EW-1:0] i4v_ep2;
    logic [33:0]          i4v_val;
    // Response capture stage: register the three shared-unit outputs before state logic.
    logic                 mr_v;
    logic signed [63:0]   mr_p;
    logic [3:0]           mr_tag;
    logic [31:0]          mr_md;
    logic                 sr_v;
    logic signed [63:0]   sr_q0, sr_q1;
    logic [3:0]           sr_tag;
    logic [63:0]          sr_md;
    logic                 vr_v;
    logic [30:0]          vr_mant;
    logic signed [10:0]   vr_re;
    logic [3:0]           vr_tag;
    logic                 a3p_v, a3p_live, a3p_clip;
    logic [3:0]           a3p_tag;
    logic signed [EW-1:0] a3p_e2cl;
    logic                 a3r_v, a3r_live, a3r_hot;
    logic [3:0]           a3r_tag;
    logic [6:0]           a3r_k1;
    logic signed [EW-1:0] a3r_rew, a3r_ec, a3r_e2v;
    logic                 i5a_v, i5a_lv, i5a_sign, i5a_loz;
    logic [3:0]           i5a_tag;
    logic [31:0]          i5a_lo, i5a_hiraw;
    logic                 i5m_v, i5m_lv;
    logic [3:0]           i5m_tag;
    logic [63:0]          i5m_mag;
    logic                 i5s_v, i5s_lv;
    logic                 i5b_v, i5b_lv;
    logic [3:0]           i5b_tag;
    logic [6:0]           i5b_bl;
    logic [3:0]           i5s_tag;
    logic [17:0]          i5s_p;
    logic                 m1p_v, m1p_m2;
    logic signed [63:0]   m1p_val;
    logic                 m1a_v, m1a_m2, m1a_sign, m1a_loz;
    logic [31:0]          m1a_lo, m1a_hiraw;
    logic                 m1m_v, m1m_m2;
    logic [3:0]           m1m_tag;
    logic [63:0]          m1m_mag;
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
    logic       auto_q;
    logic [5:0] pend;
    logic       pend_zero;
    logic       issue_w, rsp_w;
    logic [5:0] pend_step;
    logic [4:0] a4s_cnt;
    logic a4_rv;
    logic [63:0] a4_e_q;
    logic [3:0] a4_tag;
    logic a4s_p_v;
    logic [3:0] a4s_p_idx;
    logic signed [EW-1:0] a4s_e;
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
    // Multiplier request raw-read stage: capture the array operands one clock before
    // the operand mux, then send the selected operands to u_mul.
    logic                     raw_v;
    logic [6:0]               raw_st;
    logic [3:0]               raw_tag;
    logic signed [MW-1:0]     raw_mm;
    logic signed [GW-1:0]     raw_g;
    logic [VW-1:0]            raw_vm;
    logic signed [63:0]       raw_W, raw_E, raw_P, raw_a4, raw_ct2;
    logic signed [AW-1:0]     raw_at;
    logic                     state_mul_v;
    wire                      raw_ready, st_mul_fire, u_mul_fire;
    assign raw_ready = !raw_v || mul_req_ready;
    assign u_mul_fire = mul_req_valid && mul_req_ready;

    opt_mul_low4 u_mul (
        .clk(clk), .clr(clr),
        .req_valid(mul_req_valid), .req_ready(mul_req_ready),
        .req_a(mul_req_a), .req_b(mul_req_b), .req_tag(mul_req_tag), .req_md(mul_req_md),
        .rsp_valid(mul_rsp_valid), .rsp_p(mul_rsp_p), .rsp_tag(mul_rsp_tag), .rsp_md(mul_rsp_md));
    assign mul_issue = st_mul_fire;

    logic                     sh0_in_valid, sh0_out_valid;
    logic                     sh0_p_valid;
    logic [1:0]               sh0_p_mode;
    logic signed [63:0]       sh0_p_v, sh0_out_q;
    logic signed [8:0]        sh0_p_s;
    logic [3:0]               sh0_p_tag, sh0_out_tag;

    opt_shift_pipe u_sh0 (
        .clk(clk), .clr(clr),
        .in_valid(sh0_p_valid), .in_mode(sh0_p_mode), .in_v(sh0_p_v),
        .in_s(sh0_p_s), .in_tag(sh0_p_tag),
        .out_valid(sh0_out_valid), .out_q(sh0_out_q), .out_tag(sh0_out_tag));

    logic                     sh1_in_valid, sh1_out_valid;
    logic                     sh1_p_valid;
    logic [1:0]               sh1_p_mode;
    logic signed [63:0]       sh1_p_v, sh1_out_q;
    logic signed [8:0]        sh1_p_s;
    logic [3:0]               sh1_p_tag, sh1_out_tag;

    opt_shift_pipe u_sh1 (
        .clk(clk), .clr(clr),
        .in_valid(sh1_p_valid), .in_mode(sh1_p_mode), .in_v(sh1_p_v),
        .in_s(sh1_p_s), .in_tag(sh1_p_tag),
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
    logic signed [ACC_W-1:0] enc_v_r [0:N-1];
    logic               enc_vs_r [0:N-1];
    generate if (!BIAS) begin : g_enc
        enc_block #(.FMT(SCALE_UE6M2), .LANES(N), .QUNITS(QUNITS), .STOCH(STOCH)) u_enc (
            .clk(clk), .clr(clr), .seed_bus(seed_bus), .p_exp(9'(P_r)),
            .start(enc_start_w), .up(1'b0), .v(enc_v_r), .vs(enc_vs_r),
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
        is_mul_st = (st[6:5] == 2'b01);
        is_sh_st  = (st[6:5] == 2'b10);
        is_sh_dual = (st == S_M3) || (st == S_V5) || (st == S_I6);
        is_vp_st  = (st[6:5] == 2'b11);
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
    logic i4p_v, i4a_v, i4s_v, i4t_v;
    logic signed [63:0] i4p_p;
    logic [3:0] i4p_tag, i4a_tag, i4s_tag, i4t_tag;
    logic i4p_lv, i4a_lv, i4s_lv, i4t_lv;
    logic signed [EW-1:0] i4p_ep, i4p_sep, i4a_ep, i4a_sep, i4s_ep, i4s_sep, i4t_ep2;
    logic [57:0] i4s_mag;
    logic i4p_sign, i4a_sign, i4s_sign, i4t_sign;
    logic [31:0] i4a_lo, i4a_hiraw;
    logic i4a_loz;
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
        a1_live = 1'b0;
        a1_hot = 1'b0;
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
        begin
            logic [7:0] rm2;
            rm2 = {1'b0, rmw[30:24]} + {7'd0, rmw[23]};
            a3_rm2 = a3_hot ? 64'sd64 : $signed({56'd0, rm2});
        end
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
    // Shift request/metadata group stage: select among four state slots with st[1:0], register
    // the four group partials, then select the group with registered st[3:2].
    logic [1:0]  shq_sel;
    logic [3:0]  shq_tag;
    logic        sh0q_valid, sh1q_valid;
    logic [1:0]  sh0q_mode_g0, sh0q_mode_g1, sh0q_mode_g2, sh0q_mode_g3;
    logic signed [63:0] sh0q_v_g0, sh0q_v_g1, sh0q_v_g2, sh0q_v_g3;
    logic signed [8:0]  sh0q_s_g0, sh0q_s_g1, sh0q_s_g2, sh0q_s_g3;
    logic [63:0]        sh0q_md_g0, sh0q_md_g1, sh0q_md_g2, sh0q_md_g3;
    logic [1:0]  sh1q_mode_g0, sh1q_mode_g2;
    logic signed [63:0] sh1q_v_g0, sh1q_v_g2;
    logic signed [8:0]  sh1q_s_g0, sh1q_s_g2;
    logic [63:0]        sh_md_sel;
    logic [63:0]        sh_md1, sh_md2, sh_md3, sh_md4, sh_md5, sh_md6, sh_md7;
    logic [1:0]  c0_mode, c1_mode, c2_mode, c3_mode;
    logic signed [63:0] c0_v, c1_v, c2_v, c3_v;
    logic signed [8:0]  c0_s, c1_s, c2_s, c3_s;
    logic [63:0] c0_md, c1_md, c2_md, c3_md;
    logic [1:0]  d0_mode, d2_mode;
    logic signed [63:0] d0_v, d2_v;
    logic signed [8:0]  d0_s, d2_s;

    // Raw shift-group array read stage, one clock ahead of the slot/arithmetic mux.
    logic        shr_v, shr1_v;
    logic [3:0]  shr_tag;
    logic [1:0]  shr_slot, shr_grp;
    logic signed [63:0] shr_W, shr_E, shr_S, shr_P;
    logic signed [47:0] shr_TGT;
    logic signed [63:0] shr_dw, shr_em, shr_i2evc;
    logic signed [EW-1:0] shr_e2, shr_i2e2p, shr_r1fl;
    logic [39:0] shr_vm;
    logic [6:0]  shr_a1k1, shr_v2sg, shr_r1thr, shr_v6bl, shr_swbl, shr_w2bl;
    logic signed [8:0] shr_a1sh, shr_a5sh, shr_v5shh, shr_v5shl, shr_i2sh;
    logic [3:0]  shr_wcw, shr_wcn;
    logic        shr_wzero, shr_ezero, shr_live, shr_a1live, shr_a1hot;
    logic        shr_v5hi, shr_v5zero, shr_v5z1, shr_v5z2;
    logic        shr_v6zero, shr_i2live;
    logic        shr_r1nz;

    always_comb begin
        logic signed [63:0] v5th, v5tl;
        logic v5thz, v5tlz;
        v5th  = shr_v5hi ? shr_E : shr_W;
        v5tl  = shr_v5hi ? shr_W : shr_E;
        v5thz = shr_v5hi ? shr_v5z1 : shr_v5z2;
        v5tlz = shr_v5hi ? shr_v5z2 : shr_v5z1;
        c0_mode = 2'd0; c0_v = 64'sd0; c0_s = 9'sd0; c0_md = 64'd0;
        c1_mode = 2'd0; c1_v = 64'sd0; c1_s = 9'sd0; c1_md = 64'd0;
        c2_mode = 2'd0; c2_v = 64'sd0; c2_s = 9'sd0; c2_md = 64'd0;
        c3_mode = 2'd0; c3_v = 64'sd0; c3_s = 9'sd0; c3_md = 64'd0;
        d0_mode = 2'd0; d0_v = 64'sd0; d0_s = 9'sd0;
        d2_mode = 2'd0; d2_v = 64'sd0; d2_s = 9'sd0;
        case (shr_slot)
            2'd0: begin
                // slot 0: group0 M3, group1 A1, group2 S2, group3 B2
                c0_mode = 2'd0; c0_v = shr_W; c0_s = s1_sh_r;
                c0_md = 64'd0; c0_md[0] = shr_wzero; c0_md[1] = shr_ezero;
                d0_mode = 2'd0; d0_v = shr_E; d0_s = s2_sh_r;
                c1_mode = 2'd0; c1_v = shr_S; c1_s = shr_a1sh;
                c1_md = 64'd0; c1_md[6:0] = shr_a1k1; c1_md[7] = shr_a1live; c1_md[8] = shr_a1hot;
                c2_mode = 2'd0;
                c2_v = $signed({57'd0, 7'((4 + ws_new_r[1:0]) * mag4(shr_wcn[2:0]))});
                c2_s = 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
                c2_md = 64'd0; c2_md[0] = shr_wcn[3]; c2_md[48:1] = shr_TGT;
                c3_mode = 2'd1; c3_v = shr_S; c3_s = 9'(signed'(s0_r));
            end
            2'd1: begin
                // slot 1: group0 V2, group1 A5, group2 I1, group3 B3
                c0_mode = 2'd0; c0_v = $signed(shr_em); c0_s = -9'(signed'(shr_v2sg));
                c1_mode = 2'd0; c1_v = shr_W; c1_s = shr_a5sh;
                c1_md = 64'd0; c1_md[0] = shr_live;
                c2_mode = 2'd0; c2_v = $signed(64'(2 + ws_new_r[1:0]));
                c2_s = 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
                c3_mode = 2'd1; c3_v = shr_S; c3_s = 9'(signed'(s1b_r));
            end
            2'd2: begin
                // slot 2: group0 V5, group1 A6, group2 I2, group3 R1; sh1 V5
                c0_mode = 2'd0; c0_v = v5th; c0_s = shr_v5shh;
                c0_md = 64'd0; c0_md[0] = shr_v5zero; c0_md[1] = v5thz; c0_md[2] = v5tlz;
                d0_mode = 2'd0; d0_v = v5tl; d0_s = shr_v5shl;
                c1_mode = 2'd0; c1_v = shr_P; c1_s = 9'(ebmax_r) + 9'sd68 - 9'(P_r);
                c2_mode = 2'd0; c2_v = shr_i2evc; c2_s = shr_i2sh;
                c2_md = 64'd0; c2_md[10:0] = shr_i2e2p; c2_md[11] = shr_i2live;
                c3_mode = 2'd2; c3_v = $signed(64'(SQRT2_Q62)); c3_s = 9'(shr_r1thr);
                c3_md = 64'd0; c3_md[0] = shr_r1nz; c3_md[11:1] = shr_r1fl; c3_md[51:12] = shr_vm;
            end
            2'd3: begin
                // slot 3: group0 V6, group1 S1, group2 I6, group3 default; sh1 I6
                c0_mode = 2'd0; c0_v = shr_P; c0_s = 9'sd40 - 9'(shr_v6bl);
                c0_md = 64'd0; c0_md[0] = shr_v6zero; c0_md[7:1] = shr_v6bl;
                c0_md[18:8] = shr_e2[10:0];
                c1_mode = 2'd0;
                c1_v = $signed({57'd0, 7'((4 + ws_r[1:0]) * mag4(shr_wcw[2:0]))});
                c1_s = 9'(ws_r >> 2) + 9'sd34 - 9'(P_r);
                c1_md = 64'd0; c1_md[0] = shr_wcw[3]; c1_md[48:1] = shr_dw[47:0];
                c2_mode = 2'd0; c2_v = shr_S; c2_s = ec_r - ec2_r;
                c2_md = 64'd0; c2_md[0] = (shr_swbl == 7'd0); c2_md[1] = (shr_w2bl == 7'd0);
                d2_mode = 2'd0; d2_v = shr_W; d2_s = shr_e2 - ec2_r;
            end
        endcase
    end

    always_comb begin
        sh0_p_mode = 2'd0; sh0_p_v = 64'sd0; sh0_p_s = 9'sd0; sh_md_sel = 64'd0;
        sh1_p_mode = 2'd0; sh1_p_v = 64'sd0; sh1_p_s = 9'sd0;
        case (shq_sel)
            2'd0: begin
                sh0_p_mode = sh0q_mode_g0; sh0_p_v = sh0q_v_g0; sh0_p_s = sh0q_s_g0;
                sh_md_sel = sh0q_md_g0;
                sh1_p_mode = sh1q_mode_g0; sh1_p_v = sh1q_v_g0; sh1_p_s = sh1q_s_g0;
            end
            2'd1: begin
                sh0_p_mode = sh0q_mode_g1; sh0_p_v = sh0q_v_g1; sh0_p_s = sh0q_s_g1;
                sh_md_sel = sh0q_md_g1;
            end
            2'd2: begin
                sh0_p_mode = sh0q_mode_g2; sh0_p_v = sh0q_v_g2; sh0_p_s = sh0q_s_g2;
                sh_md_sel = sh0q_md_g2;
                sh1_p_mode = sh1q_mode_g2; sh1_p_v = sh1q_v_g2; sh1_p_s = sh1q_s_g2;
            end
            default: begin
                sh0_p_mode = sh0q_mode_g3; sh0_p_v = sh0q_v_g3; sh0_p_s = sh0q_s_g3;
                sh_md_sel = sh0q_md_g3;
            end
        endcase
    end
    assign sh0_p_valid = sh0q_valid;
    assign sh0_p_tag   = shq_tag;
    assign sh1_p_valid = sh1q_valid;
    assign sh1_p_tag   = shq_tag;

    // ---------------------------------------------------------------- operand muxes
    always_comb begin
        state_mul_v = 1'b0;
        if (is_mul_st) state_mul_v = (st == S_A4) ? a4_rv : !cnt[4];
    end
    assign st_mul_fire = state_mul_v && raw_ready;

    always_comb begin
        logic [7:0] rm2;
        rm2 = {1'b0, raw_E[30:24]} + {7'd0, raw_E[23]};
        mul_req_valid = raw_v;
        mul_req_a = 64'sd0;
        mul_req_b = 64'sd0;
        mul_req_tag = raw_tag;
        mul_req_md = 32'd0;
        case (raw_st)
            S_M1: begin mul_req_a = sxMW(raw_mm); mul_req_b = 64'sd58982; end
            S_M2: begin mul_req_a = sxGW(raw_g);  mul_req_b = 64'sd6554;  end
            S_V1: begin mul_req_a = $signed({24'd0, raw_vm}); mul_req_b = 64'sd65470; end
            S_V3: begin mul_req_a = raw_P; mul_req_b = raw_P; end
            S_V4: begin mul_req_a = raw_W; mul_req_b = 64'sd66; end
            S_A3: begin
                mul_req_a = $signed({{30{raw_W[33]}}, raw_W[33:0]});
                mul_req_b = raw_W[42] ? 64'sd64 : $signed({56'd0, rm2});
            end
            S_A4: begin mul_req_a = $signed(raw_a4); mul_req_b = raw_ct2; end
            S_I4: begin
                mul_req_a = $signed({{38{raw_W[25]}}, raw_W[25:0]});
                mul_req_b = $signed({33'd0, raw_E[30:0]});
                mul_req_md[0] = raw_W[37];
                mul_req_md[11:1] = raw_W[36:26];
                mul_req_md[22:12] = raw_E[41:31];
            end
            S_I5: begin
                mul_req_a = $signed({{30{raw_E[33]}}, raw_E[33:0]});
                mul_req_b = sx48(raw_at[47:0]);
                mul_req_md[0] = raw_E[45];
                mul_req_md[11:1] = raw_E[44:34];
            end
            default: ;
        endcase
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            raw_v <= 1'b0; raw_st <= 7'd0; raw_tag <= 4'd0;
            raw_mm <= '0; raw_g <= '0; raw_vm <= '0;
            raw_W <= 64'sd0; raw_E <= 64'sd0; raw_P <= 64'sd0;
            raw_a4 <= 64'sd0; raw_ct2 <= 64'sd0; raw_at <= '0;
        end else if (raw_ready) begin
            raw_v <= st_mul_fire;
            if (st_mul_fire) begin
                raw_st  <= st;
                raw_tag <= (st == S_A4) ? a4_tag : ci;
                raw_mm  <= mm_w[ci];
                raw_g   <= g_w[ci];
                raw_vm  <= vm_w[ci];
                raw_W   <= W_w[ci];
                raw_E   <= E_w[ci];
                raw_P   <= P_w[ci];
                raw_a4  <= a4_e_q;
                raw_ct2 <= ct2_r;
                raw_at  <= at_r;
            end
        end
    end

    always_comb begin
        sh0_in_valid = 1'b0;
        sh1_in_valid = 1'b0;
        if (is_sh_st) begin
            sh0_in_valid = !cnt[4];
            if (is_sh_dual) sh1_in_valid = !cnt[4];
            if (st == S_I1) sh0_in_valid = !cnt[4] && !i1_issued;
        end
    end

    logic vp_req;
    assign vp_req = is_vp_st && (cnt < 5'(N));
    logic auto_succ, cnt_step;
    assign auto_succ = auto_state(succ_w);
    assign cnt_step = st_mul_fire || (is_sh_st && sh0_in_valid) || (is_vp_st && vp_req) || (auto_q && !cnt[4]);
    assign issue_w = mul_issue || sh0_in_valid || vp_req;
    assign rsp_w   = mr_v || sr_v || vr_v;
    assign pend_step = pend + (issue_w ? 6'd1 : 6'd0) - (rsp_w ? 6'd1 : 6'd0);
    always_ff @(posedge clk) begin
        if (clr) begin
            vpq_v <= 1'b0; vpq_sign <= 1'b0; vpq_vm <= '0; vpq_ve <= '0; vpq_tag <= 4'd0;
            vpq2_v <= 1'b0; vpq2_sign <= 1'b0; vpq2_zero <= 1'b0; vpq2_vm <= '0; vpq2_ve <= '0; vpq2_tag <= 4'd0;
            vpq3_v <= 1'b0; vpq3_sign <= 1'b0; vpq3_vm <= '0; vpq3_ve <= '0; vpq3_tag <= 4'd0;
        end else begin
            vpq_v <= vp_req;
            if (vp_req) begin
                vpq_vm   <= vm_a[ci];
                vpq_ve   <= $signed(ve_a[ci]);
                vpq_sign <= (st == S_I3);
                vpq_tag  <= ci;
            end
            vpq2_v <= vpq_v;
            if (vpq_v) begin
                vpq2_vm   <= vpq_vm;
                vpq2_ve   <= vpq_ve;
                vpq2_sign <= vpq_sign;
                vpq2_tag  <= vpq_tag;
                vpq2_zero <= (vpq_vm == '0);
            end
            vpq3_v <= vpq2_v;
            if (vpq2_v) begin
                vpq3_vm   <= vpq2_zero ? 40'd1 : 40'(vpq2_vm);
                vpq3_ve   <= vpq2_ve;
                vpq3_sign <= vpq2_sign;
                vpq3_tag  <= vpq2_tag;
            end
        end
    end
    assign vp_in_valid = vpq3_v;
    assign vp_in_sign  = vpq3_sign;
    assign vp_in_vm    = 40'(vpq3_vm);
    assign vp_in_ve    = 11'(vpq3_ve);
    assign vp_in_tag   = vpq3_tag;

    // Single E_w write request mux. All writers pass through one register stage.
    always_comb begin
        ew_we   = 1'b0;
        ew_tag  = 4'd0;
        ew_data = 64'd0;
        case (st)
            S_M2, S_V1, S_A3: if (mr_v) begin
                ew_we = 1'b1; ew_tag = mr_tag; ew_data = mr_p;
            end
            S_A2, S_I3: if (vr_v) begin
                ew_we = 1'b1; ew_tag = vr_tag; ew_data = {22'd0, vr_re, vr_mant};
            end
            S_S2: if (ss_c_v && ss_c_s2) begin
                ew_we = 1'b1; ew_tag = ss_c_tag; ew_data = sx48(ss_c_val);
            end
            S_I4: if (i4v_v) begin
                ew_we = 1'b1; ew_tag = i4v_tag; ew_data = {18'd0, i4v_lv, i4v_ep2[10:0], i4v_val};
            end
            S_R1: if (r1a_v) begin
                ew_we = 1'b1; ew_tag = r1a_tag;
                ew_data = r1a_nz ? {52'd0, 1'b1, r1_lv_c[10:0]} : 64'd0;
            end
            default: ;
        endcase
    end
    always_comb begin
        r1_lv_c = r1a_fl + EW'(r1a_hi_gt || (r1a_hi_eq && r1a_lo_gt));
    end
    always_comb begin
        a3p_e2c = (a3p_e2cl < E2_MIN) ? E2_MIN : ((a3p_e2cl > E2_MAX) ? E2_MAX : a3p_e2cl);
        a3p_clipv = (a3p_e2cl < E2_MIN) || (a3p_e2cl > E2_MAX);
    end
    always_comb begin
        a3r_e2v = a3r_ec + EW'(a3r_k1) + (a3r_hot ? (11'sd24 - 11'sd30) : a3r_rew) + EW'(4);
    end
    always_comb begin
        e2_we   = 1'b0;
        e2_tag  = 4'd0;
        e2_data = '0;
        case (st)
            S_A3: if (a3q_v) begin e2_we = 1'b1; e2_tag = a3q_tag; e2_data = a3q_e2cl; end
            S_I5: if (mr_v) begin e2_we = 1'b1; e2_tag = mr_tag; e2_data = $signed(mr_md[11:1]); end
            S_V2: if (sh0_in_valid) begin e2_we = 1'b1; e2_tag = ci; e2_data = v2_e2v; end
            S_V5A: if (v5d_v) begin e2_we = 1'b1; e2_tag = v5d_idx; e2_data = v5d_ec; end
            default: ;
        endcase
    end
    // W_w/P_w/S_w write request funnels (one registered write port each).
    always_comb begin
        ww_we   = 1'b0;
        ww_tag  = 4'd0;
        ww_data = 64'd0;
        case (st)
            S_M1, S_V3, S_V4, S_A4: if (mr_v) begin
                ww_we = 1'b1; ww_tag = mr_tag; ww_data = mr_p;
            end
            S_I5: if (mr_v) begin
                ww_we = 1'b1; ww_tag = mr_tag; ww_data = mr_md[0] ? mr_p : 64'sd0;
            end
            S_A1: if (sr_v) begin
                ww_we = 1'b1; ww_tag = sr_tag;
                ww_data = {21'd0, sr_md[8], sr_md[7], sr_md[6:0], sr_q0[33:0]};
            end
            S_I2: if (sr_v) begin
                ww_we = 1'b1; ww_tag = sr_tag;
                ww_data = {26'd0, sr_md[11], sr_md[10:0], sr_q0[25:0]};
            end
            default: ;
        endcase
    end
    always_comb begin
        pw_we   = 1'b0;
        pw_tag  = 4'd0;
        pw_data = 64'd0;
        case (st)
            S_V2: if (sr_v) begin
                pw_we = 1'b1; pw_tag = sr_tag; pw_data = sr_q0;
            end
            S_A5: if (sr_v) begin
                pw_we = 1'b1; pw_tag = sr_tag; pw_data = sr_md[0] ? sr_q0 : 64'sd0;
            end
            S_V5: if (add_c_v) begin
                pw_we = 1'b1; pw_tag = add_c_tag; pw_data = add_c_y;
            end
            default: ;
        endcase
    end
    always_comb begin
        sw_we   = 1'b0;
        sw_tag  = 4'd0;
        sw_data = 64'd0;
        case (st)
            S_M3, S_I6: if (add_c_v) begin
                sw_we = 1'b1; sw_tag = add_c_tag; sw_data = add_c_y;
            end
            default: ;
        endcase
    end

    // Shared 64-bit response adder input mux (states are sequential).
    logic        add_in_v;
    logic [63:0] add_in_a, add_in_b;
    logic [3:0]  add_in_tag;
    always_comb begin
        add_in_v   = 1'b0;
        add_in_a   = 64'd0;
        add_in_b   = 64'd0;
        add_in_tag = sr_tag;
        case (st)
            S_M3: if (sr_v) begin
                add_in_v = 1'b1;
                add_in_a = sr_md[0] ? 64'd0 : sr_q0;
                add_in_b = sr_md[1] ? 64'd0 : sr_q1;
                add_in_tag = sr_tag;
            end
            S_I6: if (sr_v) begin
                add_in_v = 1'b1;
                add_in_a = sr_md[0] ? 64'd0 : sr_q0;
                add_in_b = sr_md[1] ? 64'd0 : sr_q1;
                add_in_tag = sr_tag;
            end
            S_V5: if (sr_v) begin
                add_in_v = 1'b1;
                add_in_a = (sr_md[0] || sr_md[1]) ? 64'd0 : sr_q0;
                add_in_b = (sr_md[0] || sr_md[2]) ? 64'd0 : sr_q1;
                add_in_tag = sr_tag;
            end
            default: ;
        endcase
    end

    // ---------------------------------------------------------------- bit-length input stage request
    // Stage 1 registers the raw value at index ci (or the response value); stage 2 runs bl_split.
    // This removes the array read from the bl_split path and keeps one element per clock.
    logic        br_in_v;
    logic [63:0] br_in_x;
    logic [4:0]  br_in_idx;
    always_comb begin
        br_in_v   = 1'b0;
        br_in_x   = 64'd0;
        br_in_idx = 5'd0;
        case (st)
            S_V1: if (mr_v) begin
                br_in_v = 1'b1; br_in_x = $unsigned(mr_p); br_in_idx = {1'b0, mr_tag};
            end
            S_V4: if (mr_v) begin
                br_in_v = 1'b1; br_in_x = $unsigned(mr_p); br_in_idx = {1'b0, mr_tag};
            end
            S_V1C: begin
                br_in_v = !cnt[4]; br_in_x = err_mag_w[ci]; br_in_idx = {1'b0, ci};
            end
            S_V6A: begin
                br_in_v = !cnt[4]; br_in_x = $unsigned(P_w[ci]); br_in_idx = {1'b0, ci};
            end
            S_A0C: begin
                br_in_v = !cnt[4]; br_in_x = err_mag_w[ci]; br_in_idx = {1'b0, ci};
            end
            S_I1C: begin
                br_in_v = !cnt[4]; br_in_x = err_mag_w[ci]; br_in_idx = {1'b0, ci};
            end
            S_R0C: begin
                br_in_v = !cnt[4]; br_in_x = err_mag_w[ci]; br_in_idx = {1'b0, ci};
            end
            S_B1: begin
                if (ab_v && ab_b1) begin
                    br_in_v = 1'b1; br_in_x = ab_mag; br_in_idx = {1'b0, ab_idx};
                end
            end
            S_I1N2: begin
                br_in_v = 1'b1; br_in_x = bnd_abs_r; br_in_idx = 5'd0;
            end
            default: ;
        endcase
    end

    // ---------------------------------------------------------------- magnitude input request
    logic        ab_in_v;
    logic signed [63:0] ab_in_x;
    logic [4:0]  ab_in_idx;
    logic        ab_in_b1;
    always_comb begin
        ab_in_v   = 1'b0;
        ab_in_x   = 64'sd0;
        ab_in_idx = 5'd0;
        ab_in_b1  = 1'b0;
        case (st)
            S_V1B: if (ap_v) begin
                ab_in_v = 1'b1; ab_in_x = ap_val; ab_in_idx = ap_idx; ab_in_b1 = 1'b0;
            end
            S_A0B: if (ap_v) begin
                ab_in_v = 1'b1; ab_in_x = ap_val; ab_in_idx = ap_idx; ab_in_b1 = 1'b0;
            end
            S_I1B: if (ap_v) begin
                ab_in_v = 1'b1; ab_in_x = ap_val; ab_in_idx = ap_idx; ab_in_b1 = 1'b0;
            end
            S_B1: if (!cnt[4]) begin
                ab_in_v = 1'b1; ab_in_x = S_w[ci]; ab_in_idx = {1'b0, ci}; ab_in_b1 = 1'b1;
            end
            default: ;
        endcase
    end

    always_comb begin
        logic hgtb, heqb, lgtb, hgtn, heqn, lgtn;
        hgtb = $signed(i2p_e1[63:32]) > $signed(bnd_r[63:32]);
        heqb = (i2p_e1[63:32] == bnd_r[63:32]);
        lgtb = (i2p_e1[31:0] > bnd_r[31:0]);
        hgtn = $signed(nbnd_r[63:32]) > $signed(i2p_e1[63:32]);
        heqn = (nbnd_r[63:32] == i2p_e1[63:32]);
        lgtn = (nbnd_r[31:0] > i2p_e1[31:0]);
        i2p_gtb_c = hgtb | (heqb & lgtb);
        i2p_gtn_c = hgtn | (heqn & lgtn);
    end

    // ---------------------------------------------------------------- sequential state machine
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            go <= '0;
            adv_r <= 1'b0;
            done <= 1'b0;
            done_req <= 1'b0;
            cnt <= 5'd0;
            auto_q <= 1'b0;
            pend <= 6'd0; pend_zero <= 1'b1;
            a4s_cnt <= 5'd0;
            a4_rv <= 1'b0; a4_e_q <= 64'd0; a4_tag <= 4'd0;
            a4s_p_v <= 1'b0; a4s_p_idx <= 4'd0; a4s_e <= '0;
            P_r <= '0; pg_r <= '0; ct_r <= '0; at_r <= '0; ct2_r <= '0;
            me_r <= '0; me_res <= '0; ws_r <= '0; ws_new_r <= '0;
            e1_r <= '0; e2e_r <= '0; ec_r <= '0; ec2_r <= '0;
            ebmax_r <= NEG_E; topmax_m_r <= NEG_E; topmax_i_r <= NEG_E;
            i2e2p_base_r <= '0;
            wzero_b <= '0; ezero_b <= '0;
            bl_busy_q <= 1'b0; ab_busy_q <= 1'b0;
            s1_sh_r <= '0; s2_sh_r <= '0; flmin_r <= 11'sd1023; cap_r <= '0;
            s0_r <= '0; s1b_r <= '0; over_r <= 1'b0;
            amaxbl_r <= 7'd0; amax48_r <= '0;
            bnd_r <= '0; nbnd_r <= '0; bnd_nz_r <= 1'b0; bnd_bl_r <= '0; bnd_abs_r <= '0;
            b1_mag_q <= 64'd0; b1_v_q <= 1'b0;
            i5p_v <= 1'b0; i5p_lv <= 1'b0; i5p_tag <= 4'd0; i5p_val <= 64'sd0;
            i5t_v <= 1'b0; i5t_t1 <= '0; i5t_t2 <= '0;
            i5u_v <= 1'b0; i5u_mx <= '0;
            i2p_v <= 1'b0; i2p_gtb <= 1'b0; i2p_gtn <= 1'b0; i2p_vmnz <= 1'b0;
            i4p_v <= 1'b0; i4a_v <= 1'b0; i4s_v <= 1'b0; i4t_v <= 1'b0;
            i4p_p <= 64'sd0; i4p_tag <= 4'd0; i4p_lv <= 1'b0; i4p_ep <= '0; i4p_sep <= '0; i4p_sign <= 1'b0;
            i4a_tag <= 4'd0; i4a_lv <= 1'b0; i4a_ep <= '0; i4a_sep <= '0; i4a_sign <= 1'b0; i4a_lo <= 32'd0; i4a_hiraw <= 32'd0; i4a_loz <= 1'b0;
            i4s_tag <= 4'd0; i4s_lv <= 1'b0; i4s_ep <= '0; i4s_sep <= '0; i4s_mag <= 58'd0; i4s_sign <= 1'b0;
            i4t_tag <= 4'd0; i4t_lv <= 1'b0; i4t_ep2 <= '0; i4t_sign <= 1'b0; i4t_hi <= 34'd0;
            i2p_idx <= 5'd0; i2p_e1 <= 64'sd0;
            i2p_vm <= '0;
            i2q_v <= 1'b0; i2q_gtb <= 1'b0; i2q_gtn <= 1'b0; i2q_vmnz <= 1'b0;
            i2q_e1nz <= 1'b0; i2q_idx <= 5'd0; i2q_e1 <= 64'sd0;
            ap_v <= 1'b0; ap_idx <= 5'd0; ap_val <= 64'sd0;
            a3p_v <= 1'b0; a3p_live <= 1'b0; a3p_clip <= 1'b0; a3p_tag <= 4'd0; a3p_e2cl <= '0;
            a3r_v <= 1'b0; a3r_live <= 1'b0; a3r_hot <= 1'b0; a3r_tag <= 4'd0; a3r_k1 <= 7'd0;
            a3r_rew <= '0; a3r_ec <= '0;
            i5a_v <= 1'b0; i5a_lv <= 1'b0; i5a_sign <= 1'b0; i5a_loz <= 1'b0; i5a_tag <= 4'd0;
            i5a_lo <= 32'd0; i5a_hiraw <= 32'd0;
            i5m_v <= 1'b0; i5m_lv <= 1'b0; i5m_tag <= 4'd0; i5m_mag <= 64'd0;
            i5s_v <= 1'b0; i5s_lv <= 1'b0; i5s_tag <= 4'd0; i5s_p <= 18'd0;
            i5b_v <= 1'b0; i5b_lv <= 1'b0; i5b_tag <= 4'd0; i5b_bl <= 7'd0;
            m1p_v <= 1'b0; m1p_m2 <= 1'b0; m1p_val <= 64'sd0;
            m1a_v <= 1'b0; m1a_m2 <= 1'b0; m1a_sign <= 1'b0; m1a_loz <= 1'b0; m1a_lo <= 32'd0; m1a_hiraw <= 32'd0;
            m1m_v <= 1'b0; m1m_m2 <= 1'b0; m1m_tag <= 4'd0; m1m_mag <= 64'd0;
            m1s_v <= 1'b0; m1s_m2 <= 1'b0; m1s_p <= 18'd0;
            m1b_v <= 1'b0; m1b_m2 <= 1'b0; m1b_bl <= 7'd0;
            m1t_v <= 1'b0; m1t_tv <= '0;
            ec_raw <= '0; m2d1 <= '0; m2d2 <= '0; topmax_neg <= 1'b0;
            a3q_v <= 1'b0; a3q_live <= 1'b0; a3q_tag <= 4'd0; a3q_e2cl <= '0;
            e2_we_q <= 1'b0; e2_tag_q <= 4'd0; e2_data_q <= '0;
            ww_we_q <= 1'b0; ww_tag_q <= 4'd0; ww_data_q <= 64'd0;
            pw_we_q <= 1'b0; pw_tag_q <= 4'd0; pw_data_q <= 64'd0;
            sw_we_q <= 1'b0; sw_tag_q <= 4'd0; sw_data_q <= 64'd0;
            r2_busy_q <= 1'b0; ss_busy_q <= 1'b0;
            s1m_cnt <= 5'd0; s1m_ph <= 3'd0; s1m_x <= 48'd0; s1m_gt <= 1'b0; s1m_eq <= 1'b0;
            add_a_v <= 1'b0; add_a_a <= 64'd0; add_a_b <= 64'd0; add_a_tag <= 4'd0;
            add_b_v <= 1'b0; add_b_lo <= 32'd0; add_b_cy <= 1'b0; add_b_hiA <= 32'd0; add_b_hiB <= 32'd0; add_b_tag <= 4'd0;
            add_c_v <= 1'b0; add_c_y <= 64'd0; add_c_tag <= 4'd0;
            v5a0_v <= 1'b0; v5a0_idx <= 5'd0; v5a0_E <= 64'd0; v5a0_W <= 64'd0; v5a0_ve <= '0; v5a0_e2 <= '0; v5a0_e1bl <= 7'd0; v5a0_wbl <= 7'd0;
            v5a1_v <= 1'b0; v5a1_z1 <= 1'b0; v5a1_z2 <= 1'b0; v5a1_idx <= 5'd0; v5a1_e1v <= '0; v5a1_e2v <= '0; v5a1_e1bl <= 7'd0; v5a1_wbl <= 7'd0;
            v5b1_v <= 1'b0; v5b1_idx <= 5'd0; v5b1_e1v <= '0; v5b1_e2v <= '0; v5b1_tp1 <= '0; v5b1_tp2 <= '0; v5b1_z1 <= 1'b0;
            v5b2_v <= 1'b0; v5b2_idx <= 5'd0; v5b2_hi <= 1'b0; v5b2_z1 <= 1'b0; v5b2_e1v <= '0; v5b2_e2v <= '0; v5b2_top <= '0;
            i4u_v <= 1'b0; i4u_lv <= 1'b0; i4u_sign <= 1'b0; i4u_tag <= 4'd0; i4u_ep2 <= '0;
            i4u_xA <= 8'd0; i4u_xB <= 9'd0; i4u_xC <= 9'd0; i4u_xD <= 8'd0;
            i4u_zA <= 1'b0; i4u_zB <= 1'b0; i4u_zC <= 1'b0;
            i4v_v <= 1'b0; i4v_lv <= 1'b0; i4v_tag <= 4'd0; i4v_ep2 <= '0; i4v_val <= 34'd0;
            ss_p_v <= 1'b0; ss_p_s2 <= 1'b0; ss_p_sign <= 1'b0; ss_p_tag <= 4'd0; ss_p_val <= 48'd0; ss_p_hi <= 48'd0;
            ss_a_v <= 1'b0; ss_a_s2 <= 1'b0; ss_a_tag <= 4'd0; ss_a_dec <= 48'sd0; ss_a_hi <= 48'd0;
            ss_b_v <= 1'b0; ss_b_s2 <= 1'b0; ss_b_tag <= 4'd0; ss_b_diff <= 49'sd0;
            ss_c_v <= 1'b0; ss_c_s2 <= 1'b0; ss_c_tag <= 4'd0; ss_c_val <= 48'sd0;
            ss_d_v <= 1'b0; ss_d_s2 <= 1'b0; ss_d_tag <= 4'd0; ss_d_mag <= 64'd0;
            hot_cnt <= '0; inj_cnt <= '0; clip_cnt <= '0; enc_clip_r <= 1'b0;
            i1_issued <= 1'b0;
            v5b_v <= 1'b0; v5b_idx <= 5'd0;
            v5c_v <= 1'b0; v5c_idx <= 5'd0; v5c_hi <= 1'b0; v5c_z1 <= 1'b0; v5c_zr <= 1'b0;
            v5c1_v <= 1'b0; v5c1_idx <= 5'd0; v5c1_hi <= 1'b0; v5c1_zr <= 1'b0;
            v5c1_eh <= '0; v5c1_el <= '0; v5c1_ec <= '0;
            v5c2_v <= 1'b0; v5c2_idx <= 5'd0; v5c2_hi <= 1'b0; v5c2_zr <= 1'b0; v5c2_ec <= '0; v5c2_dh <= '0; v5c2_dl <= '0;
            v5c_ec <= '0; v5c_e1v <= '0; v5c_e2v <= '0;
            br_v <= 1'b0; br_x <= 64'd0; br_idx <= 5'd0;
            ar_v <= 1'b0; ar_b1 <= 1'b0; ar_x <= 64'sd0; ar_idx <= 5'd0;
            aa_v <= 1'b0; aa_b1 <= 1'b0; aa_sign <= 1'b0; aa_loz <= 1'b0; aa_lo <= 32'd0; aa_hiraw <= 32'd0; aa_idx <= 5'd0;
            ab_v <= 1'b0; ab_b1 <= 1'b0; ab_mag <= 64'd0; ab_idx <= 5'd0;
            blp_v <= 1'b0; blp_idx <= 5'd0; blp_p <= 18'd0;
            blf_v <= 1'b0; blf_idx <= 5'd0; blf_bl <= 7'd0; blf_zero <= 1'b0;
            ew_we_q <= 1'b0; ew_tag_q <= 4'd0; ew_data_q <= 64'd0;
            v5d_v <= 1'b0; v5d_idx <= 5'd0; v5d_sh <= 9'sd0; v5d_sl <= 9'sd0; v5d_hi <= 1'b0; v5d_zr <= 1'b0; v5d_ec <= '0;
            bnda_sign <= 1'b0; bnda_loz <= 1'b0; bnda_lo <= 32'd0; bnda_hiraw <= 32'd0;
            mr_v <= 1'b0; mr_p <= 64'sd0; mr_tag <= 4'd0; mr_md <= 32'd0;
            sr_v <= 1'b0; sr_q0 <= 64'sd0; sr_q1 <= 64'sd0; sr_tag <= 4'd0; sr_md <= 64'd0;
            vr_v <= 1'b0; vr_mant <= 31'd0; vr_re <= 11'sd0; vr_tag <= 4'd0;
            r1a_v <= 1'b0; r1a_nz <= 1'b0; r1a_tag <= 4'd0; r1a_fl <= '0;
            r1a_hi_gt <= 1'b0; r1a_hi_eq <= 1'b0; r1a_lo_gt <= 1'b0;
            r2r_v <= 1'b0; r2r_idx <= 5'd0; r2r_e <= 64'd0;
            r2f_v <= 1'b0; r2f_nz <= 1'b0; r2f_idx <= 5'd0; r2f_lq <= '0;
            r0r_v <= 1'b0; r0r_idx <= 5'd0; r0r_vm <= '0; r0r_ve <= '0; r0r_bl <= 7'd0;
            r0a_v <= 1'b0; r0a_nz <= 1'b0; r0a_idx <= 5'd0; r0a_ve <= '0; r0a_kv <= 7'd0; r0a_thr <= 7'd0;
            a1r_v <= 1'b0; a1r_idx <= 5'd0; a1r_s <= 64'd0; a1r_vm <= '0; a1r_ve <= '0;
            a1f_v <= 1'b0; a1f_snz <= 1'b0; a1f_vnz <= 1'b0; a1f_hotv <= 1'b0; a1f_idx <= 5'd0;
            v6a_v <= 1'b0; v6a_z <= 1'b0; v6a_carry <= 1'b0; v6a_tag <= 4'd0; v6a_q <= 64'd0; v6a_md <= 64'd0;
            m1p_tag <= 4'd0; m1a_tag <= 4'd0; m1s_tag <= 4'd0; m1b_tag <= 4'd0; m1b_zero <= 1'b0;
            blq_v <= 1'b0; blq_idx <= 5'd0; blq_bl <= 7'd0;
            bls_v <= 1'b0; bls_idx <= 5'd0; bls_sn <= 7'd0;
            v2q_v <= 1'b0; v2q_idx <= 5'd0; v2q_bl <= 7'd0;
            v2r_v <= 1'b0; v2r_idx <= 5'd0; v2r_sg <= 7'd0;
            sh_md1 <= 64'd0; sh_md2 <= 64'd0; sh_md3 <= 64'd0; sh_md4 <= 64'd0; sh_md5 <= 64'd0; sh_md6 <= 64'd0; sh_md7 <= 64'd0;
            shq_sel <= 2'd0; shq_tag <= 4'd0; sh0q_valid <= 1'b0; sh1q_valid <= 1'b0;
            sh0q_mode_g0 <= 2'd0; sh0q_mode_g1 <= 2'd0; sh0q_mode_g2 <= 2'd0; sh0q_mode_g3 <= 2'd0;
            sh0q_v_g0 <= 64'sd0; sh0q_v_g1 <= 64'sd0; sh0q_v_g2 <= 64'sd0; sh0q_v_g3 <= 64'sd0;
            sh0q_s_g0 <= 9'sd0; sh0q_s_g1 <= 9'sd0; sh0q_s_g2 <= 9'sd0; sh0q_s_g3 <= 9'sd0;
            sh0q_md_g0 <= 64'd0; sh0q_md_g1 <= 64'd0; sh0q_md_g2 <= 64'd0; sh0q_md_g3 <= 64'd0;
            sh1q_mode_g0 <= 2'd0; sh1q_mode_g2 <= 2'd0;
            sh1q_v_g0 <= 64'sd0; sh1q_v_g2 <= 64'sd0;
            sh1q_s_g0 <= 9'sd0; sh1q_s_g2 <= 9'sd0;
            shr_v <= 1'b0; shr1_v <= 1'b0; shr_tag <= 4'd0; shr_slot <= 2'd0; shr_grp <= 2'd0;
            shr_W <= 64'sd0; shr_E <= 64'sd0; shr_S <= 64'sd0; shr_P <= 64'sd0; shr_TGT <= 48'sd0;
            shr_dw <= 64'sd0; shr_em <= 64'sd0; shr_i2evc <= 64'sd0;
            shr_e2 <= '0; shr_i2e2p <= '0; shr_r1fl <= '0; shr_vm <= 40'd0;
            shr_a1k1 <= 7'd0; shr_v2sg <= 7'd0; shr_r1thr <= 7'd0; shr_v6bl <= 7'd0;
            shr_swbl <= 7'd0; shr_w2bl <= 7'd0;
            shr_a1sh <= 9'sd0; shr_a5sh <= 9'sd0; shr_v5shh <= 9'sd0; shr_v5shl <= 9'sd0; shr_i2sh <= 9'sd0;
            shr_wcw <= 4'd0; shr_wcn <= 4'd0;
            shr_wzero <= 1'b0; shr_ezero <= 1'b0; shr_live <= 1'b0; shr_a1live <= 1'b0; shr_a1hot <= 1'b0;
            shr_v5hi <= 1'b0; shr_v5zero <= 1'b0; shr_v5z1 <= 1'b0; shr_v5z2 <= 1'b0;
            shr_v6zero <= 1'b0; shr_i2live <= 1'b0; shr_r1nz <= 1'b0;
            r0d1_v <= 1'b0; r0d1_nz <= 1'b0; r0d1_idx <= 5'd0;
            r0d1_k_w <= 7'd0; r0d1_thr_w <= 7'd0; r0d1_fl_w <= '0;
        end else begin
            go <= '0;
            adv_r <= 1'b0;
            done <= 1'b0;
            if ((st == S_IDLE) && done_req) begin
                done <= 1'b1;
                done_req <= 1'b0;
            end
            if (adv) cnt <= 5'd0;
            if (adv) auto_q <= auto_succ;
            if (adv) st <= st_e'(succ_w);
            pend <= pend_step;
            pend_zero <= (pend_step == 6'd0);

            // Capture shared-unit responses into one register stage before the state logic.
            mr_v <= mul_rsp_valid;
            if (mul_rsp_valid) begin
                mr_p <= mul_rsp_p; mr_tag <= mul_rsp_tag; mr_md <= mul_rsp_md;
            end
            sr_v <= sh0_out_valid;
            if (sh0_out_valid) begin
                sr_q0 <= sh0_out_q; sr_q1 <= sh1_out_q; sr_tag <= sh0_out_tag; sr_md <= sh_md7;
            end
            vr_v <= vp_out_valid;
            if (vp_out_valid) begin
                vr_mant <= vp_out_mant; vr_re <= vp_out_re; vr_tag <= vp_out_tag;
            end
            br_v <= br_in_v;
            if (br_in_v) begin
                br_x <= br_in_x; br_idx <= br_in_idx;
            end
            blp_v <= br_v;
            if (br_v) begin
                blp_p <= bl_split(br_x); blp_idx <= br_idx;
            end
            blf_v <= blp_v;
            if (blp_v) begin
                logic [7:0] bres;
                bres = bl_finish(blp_p);
                blf_bl <= bres[6:0];
                blf_zero <= bres[7];
                blf_idx <= blp_idx;
            end
            bl_busy_q <= br_in_v | br_v | blp_v | blf_v | blq_v | bls_v;
            ab_busy_q <= ab_in_v | ar_v | aa_v | ab_v;
            r2_busy_q <= r2r_v | r2f_v;
            ss_busy_q <= ss_p_v || ss_a_v || ss_b_v || ss_c_v || ss_d_v;
            ew_we_q <= ew_we;
            if (ew_we) begin
                ew_tag_q  <= ew_tag;
                ew_data_q <= ew_data;
            end
            e2_we_q <= e2_we;
            if (e2_we) begin
                e2_tag_q  <= e2_tag;
                e2_data_q <= e2_data;
            end
            ww_we_q <= ww_we;
            if (ww_we) begin
                ww_tag_q  <= ww_tag;
                ww_data_q <= ww_data;
            end
            pw_we_q <= pw_we;
            if (pw_we) begin
                pw_tag_q  <= pw_tag;
                pw_data_q <= pw_data;
            end
            sw_we_q <= sw_we;
            if (sw_we) begin
                sw_tag_q  <= sw_tag;
                sw_data_q <= sw_data;
            end
            ar_v <= ab_in_v;
            if (ab_in_v) begin
                ar_x <= ab_in_x; ar_idx <= ab_in_idx; ar_b1 <= ab_in_b1;
            end
            aa_v <= ar_v;
            if (ar_v) begin
                aa_idx  <= ar_idx;
                aa_b1   <= ar_b1;
                aa_sign <= ar_x[63];
                aa_lo   <= ar_x[63] ? (32'(~ar_x[31:0]) + 32'd1) : ar_x[31:0];
                aa_hiraw <= ar_x[63:32];
                aa_loz  <= (ar_x[31:0] == 32'd0);
            end
            ab_v <= aa_v;
            if (aa_v) begin
                ab_idx <= aa_idx;
                ab_b1  <= aa_b1;
                ab_mag <= {(aa_sign ? (32'(~aa_hiraw) + {31'd0, aa_loz}) : aa_hiraw), aa_lo};
            end

            // Raw array/state capture stage for the shift request group.
            shr_v      <= sh0_in_valid;
            shr1_v     <= sh1_in_valid;
            shr_tag    <= ci;
            shr_slot   <= st[1:0];
            shr_grp    <= st[3:2];
            shr_W      <= W_w[ci];
            shr_E      <= E_w[ci];
            shr_S      <= S_w[ci];
            shr_P      <= P_w[ci];
            shr_TGT    <= TGT_w[ci];
            shr_dw     <= dw_f[ci];
            shr_em     <= err_mag_w[ci];
            shr_i2evc  <= i2_evc_w[ci];
            shr_e2     <= e2_w[ci];
            shr_i2e2p  <= i2_e2p_w[ci];
            shr_r1fl   <= r1_fl_w[ci];
            shr_vm     <= vm_a[ci];
            shr_a1k1   <= a1_k1_w[ci];
            shr_v2sg   <= v2_sg_w[ci];
            shr_r1thr  <= r1_thr_w[ci];
            shr_v6bl   <= v6bl_w[ci];
            shr_swbl   <= swbl_w[ci];
            shr_w2bl   <= w2bl_w[ci];
            shr_a1sh   <= a1_sh_w[ci];
            shr_a5sh   <= a5_sh_w[ci];
            shr_v5shh  <= v5_shh_w[ci];
            shr_v5shl  <= v5_shl_w[ci];
            shr_i2sh   <= i2_sh_w[ci];
            shr_wcw    <= wc_w[ci];
            shr_wcn    <= wc_new[ci];
            shr_wzero  <= wzero_b[ci];
            shr_ezero  <= ezero_b[ci];
            shr_live   <= live_w[ci];
            shr_a1live <= a1_live_w[ci];
            shr_a1hot  <= a1_hot_w[ci];
            shr_v5hi   <= v5_hi_w[ci];
            shr_v5zero <= v5_zero_w[ci];
            shr_v5z1   <= v5_z1_w[ci];
            shr_v5z2   <= v5_z2_w[ci];
            shr_v6zero <= v6zero_w[ci];
            shr_i2live <= i2_live_w[ci];
            shr_r1nz   <= r1_nz_w[ci];

            // metadata pipeline tracks the seven-register shifter output valid
            sh0q_valid <= shr_v;
            sh1q_valid <= shr1_v;
            shq_sel    <= shr_grp;
            shq_tag    <= shr_tag;
            sh0q_mode_g0 <= c0_mode; sh0q_v_g0 <= c0_v; sh0q_s_g0 <= c0_s; sh0q_md_g0 <= c0_md;
            sh0q_mode_g1 <= c1_mode; sh0q_v_g1 <= c1_v; sh0q_s_g1 <= c1_s; sh0q_md_g1 <= c1_md;
            sh0q_mode_g2 <= c2_mode; sh0q_v_g2 <= c2_v; sh0q_s_g2 <= c2_s; sh0q_md_g2 <= c2_md;
            sh0q_mode_g3 <= c3_mode; sh0q_v_g3 <= c3_v; sh0q_s_g3 <= c3_s; sh0q_md_g3 <= c3_md;
            sh1q_mode_g0 <= d0_mode; sh1q_v_g0 <= d0_v; sh1q_s_g0 <= d0_s;
            sh1q_mode_g2 <= d2_mode; sh1q_v_g2 <= d2_v; sh1q_s_g2 <= d2_s;
            sh_md1 <= sh_md_sel;
            sh_md2 <= sh_md1;
            sh_md3 <= sh_md2;
            sh_md4 <= sh_md3;
            sh_md5 <= sh_md4;
            sh_md6 <= sh_md5;
            sh_md7 <= sh_md6;

            // Shared 64-bit response adder pipeline for M3, V5, and I6.
            add_a_v <= add_in_v;
            if (add_in_v) begin
                add_a_a <= add_in_a;
                add_a_b <= add_in_b;
                add_a_tag <= add_in_tag;
            end
            add_b_v <= add_a_v;
            if (add_a_v) begin
                logic [16:0] s0, h0, h1;
                s0 = {1'b0, add_a_a[15:0]} + {1'b0, add_a_b[15:0]};
                h0 = {1'b0, add_a_a[31:16]} + {1'b0, add_a_b[31:16]};
                h1 = h0 + 17'd1;
                add_b_lo <= {s0[16] ? h1[15:0] : h0[15:0], s0[15:0]};
                add_b_cy <= s0[16] ? h1[16] : h0[16];
                add_b_hiA <= add_a_a[63:32];
                add_b_hiB <= add_a_b[63:32];
                add_b_tag <= add_a_tag;
            end
            add_c_v <= add_b_v;
            if (add_b_v) begin
                logic [16:0] t0, th0, th1;
                logic [31:0] hi32;
                t0 = {1'b0, add_b_hiA[15:0]} + {1'b0, add_b_hiB[15:0]} + {16'd0, add_b_cy};
                th0 = {1'b0, add_b_hiA[31:16]} + {1'b0, add_b_hiB[31:16]};
                th1 = th0 + 17'd1;
                hi32 = {t0[16] ? th1[15:0] : th0[15:0], t0[15:0]};
                add_c_y <= {hi32, add_b_lo};
                add_c_tag <= add_b_tag;
            end

            // I4 response pipeline: capture, absolute value, round, then sign and write.
            i4p_v <= 1'b0;
            if ((st == S_I4) && mr_v) begin
                i4p_v   <= 1'b1;
                i4p_p   <= mr_p;
                i4p_tag <= mr_tag;
                i4p_lv  <= mr_md[0];
                i4p_ep  <= $signed(mr_md[11:1]);
                i4p_sep <= $signed(mr_md[22:12]);
            end
            i4a_v <= i4p_v;
            if (i4p_v) begin
                i4a_tag   <= i4p_tag;
                i4a_lv    <= i4p_lv;
                i4a_ep    <= i4p_ep;
                i4a_sep   <= i4p_sep;
                i4a_sign  <= i4p_p[63];
                i4a_lo    <= i4p_p[63] ? (32'(~i4p_p[31:0]) + 32'd1) : i4p_p[31:0];
                i4a_hiraw <= i4p_p[63:32];
                i4a_loz   <= (i4p_p[31:0] == 32'd0);
            end
            i4s_v <= i4a_v;
            if (i4a_v) begin
                i4s_tag  <= i4a_tag;
                i4s_lv   <= i4a_lv;
                i4s_ep   <= i4a_ep;
                i4s_sep  <= i4a_sep;
                i4s_sign <= i4a_sign;
                i4s_mag  <= {(i4a_sign ? (32'(~i4a_hiraw) + {31'd0, i4a_loz}) : i4a_hiraw), i4a_lo};
            end
            i4t_v <= i4s_v;
            if (i4s_v) begin
                i4t_tag  <= i4s_tag;
                i4t_lv   <= i4s_lv;
                i4t_ep2  <= i4s_ep + i4s_sep;
                i4t_sign <= i4s_sign;
                i4t_hi   <= i4s_mag[57:24] + {33'd0, i4s_mag[23]};
            end
            i4u_v <= i4t_v;
            if (i4t_v) begin
                i4u_tag  <= i4t_tag;
                i4u_lv   <= i4t_lv;
                i4u_ep2  <= i4t_ep2;
                i4u_sign <= i4t_sign;
                i4u_xA   <= i4t_hi[7:0];
                i4u_xB   <= i4t_hi[16:8];
                i4u_xC   <= i4t_hi[25:17];
                i4u_xD   <= i4t_hi[33:26];
                i4u_zA   <= (i4t_hi[7:0] == 8'd0);
                i4u_zB   <= (i4t_hi[16:8] == 9'd0);
                i4u_zC   <= (i4t_hi[25:17] == 9'd0);
            end
            i4v_v <= i4u_v;
            if (i4u_v) begin
                logic cB, cC, cD;
                logic [7:0] rA, rD;
                logic [8:0] rB, rC;
                cB = i4u_sign && i4u_zA;
                cC = i4u_sign && i4u_zA && i4u_zB;
                cD = cC && i4u_zC;
                rA = i4u_sign ? (8'(~i4u_xA) + 8'd1) : i4u_xA;
                rB = i4u_sign ? (9'(~i4u_xB) + {8'd0, cB}) : i4u_xB;
                rC = i4u_sign ? (9'(~i4u_xC) + {8'd0, cC}) : i4u_xC;
                rD = i4u_sign ? (8'(~i4u_xD) + {7'd0, cD}) : i4u_xD;
                i4v_val <= {rD, rC, rB, rA};
                i4v_tag <= i4u_tag;
                i4v_lv  <= i4u_lv;
                i4v_ep2 <= i4u_ep2;
            end
            // A3 pipeline: capture raw issue fields from the raw register stage when the
            // multiplier accepts the request, then add and clamp, then maximum update.
            a3r_v <= 1'b0;
            if ((raw_st == S_A3) && u_mul_fire) begin
                a3r_v    <= 1'b1;
                a3r_tag  <= raw_tag;
                a3r_live <= raw_W[41];
                a3r_k1   <= raw_W[40:34];
                a3r_rew  <= $signed(raw_E[41:31]);
                a3r_hot  <= raw_W[42];
                a3r_ec   <= ec_r;
            end
            a3p_v <= a3r_v;
            if (a3r_v) begin
                a3p_tag  <= a3r_tag;
                a3p_live <= a3r_live;
                a3p_e2cl <= a3r_e2v;
            end
            a3q_v <= a3p_v;
            if (a3p_v) begin
                live_w[a3p_tag] <= a3p_live;
                if (a3p_live && a3p_clipv) clip_cnt <= clip_cnt + 6'd1;
                a3q_e2cl <= a3p_e2c;
                a3q_live <= a3p_live;
                a3q_tag  <= a3p_tag;
            end
            if (a3q_v && a3q_live) begin
                if (a3q_e2cl > ebmax_r) ebmax_r <= a3q_e2cl;
            end

            // I5 bit-length pipeline: split absolute value and leading-one count after the multiplier response.
            i5p_v <= 1'b0;
            if ((st == S_I5) && mr_v) begin
                i5p_v   <= 1'b1;
                i5p_tag <= mr_tag;
                i5p_lv  <= mr_md[0];
                i5p_val <= mr_p;
            end
            i5a_v <= i5p_v;
            if (i5p_v) begin
                i5a_tag   <= i5p_tag;
                i5a_lv    <= i5p_lv;
                i5a_sign  <= i5p_val[63];
                i5a_lo    <= i5p_val[63] ? (32'(~i5p_val[31:0]) + 32'd1) : i5p_val[31:0];
                i5a_hiraw <= i5p_val[63:32];
                i5a_loz   <= (i5p_val[31:0] == 32'd0);
            end
            i5m_v <= i5a_v;
            if (i5a_v) begin
                i5m_tag <= i5a_tag;
                i5m_lv  <= i5a_lv;
                i5m_mag <= {(i5a_sign ? (32'(~i5a_hiraw) + {31'd0, i5a_loz}) : i5a_hiraw), i5a_lo};
            end
            i5s_v <= i5m_v;
            if (i5m_v) begin
                i5s_tag <= i5m_tag;
                i5s_lv  <= i5m_lv;
                i5s_p   <= bl_split(i5m_mag);
            end
            i5b_v <= i5s_v;
            if (i5s_v) begin
                logic [7:0] i5res;
                i5res = bl_finish(i5s_p);
                i5b_tag <= i5s_tag;
                i5b_lv  <= i5s_lv;
                i5b_bl  <= i5res[6:0];
            end
            if (i5b_v) begin
                w2bl_w[i5b_tag] <= i5b_lv ? i5b_bl : 7'd0;
            end

            // M1/M2 bit-length pipeline: split absolute value, leading-one count, and topmax update.
            m1p_v <= 1'b0;
            if (((st == S_M1) || (st == S_M2)) && mr_v) begin
                m1p_v   <= 1'b1;
                m1p_m2  <= (st == S_M2);
                m1p_val <= mr_p;
                m1p_tag <= mr_tag;
            end
            m1a_v <= m1p_v;
            if (m1p_v) begin
                m1a_m2    <= m1p_m2;
                m1a_tag   <= m1p_tag;
                m1a_sign  <= m1p_val[63];
                m1a_lo    <= m1p_val[63] ? (32'(~m1p_val[31:0]) + 32'd1) : m1p_val[31:0];
                m1a_hiraw <= m1p_val[63:32];
                m1a_loz   <= (m1p_val[31:0] == 32'd0);
            end
            m1m_v <= m1a_v;
            if (m1a_v) begin
                m1m_m2  <= m1a_m2;
                m1m_tag <= m1a_tag;
                m1m_mag <= {(m1a_sign ? (32'(~m1a_hiraw) + {31'd0, m1a_loz}) : m1a_hiraw), m1a_lo};
            end
            m1s_v <= m1m_v;
            if (m1m_v) begin
                m1s_m2  <= m1m_m2;
                m1s_tag <= m1m_tag;
                m1s_p   <= bl_split(m1m_mag);
            end
            m1b_v <= m1s_v;
            if (m1s_v) begin
                logic [7:0] m1res;
                m1res = bl_finish(m1s_p);
                m1b_m2   <= m1s_m2;
                m1b_tag  <= m1s_tag;
                m1b_bl   <= m1res[6:0];
                m1b_zero <= m1res[7];
            end
            m1t_v <= m1b_v;
            if (m1b_v) begin
                logic signed [EW-1:0] tv;
                tv = (m1b_bl == 7'd0) ? NEG_E : ((m1b_m2 ? e2e_r : e1_r) + EW'(m1b_bl));
                m1t_tv <= tv;
                if (m1b_m2) ezero_b[m1b_tag] <= (m1b_bl == 7'd0);
                else        wzero_b[m1b_tag] <= (m1b_bl == 7'd0);
            end
            if (m1t_v) begin
                if (m1t_tv > topmax_m_r) topmax_m_r <= m1t_tv;
            end

            // S1/S2 store-project and error pipeline: split negate, difference, clamp, and max update.
            ss_p_v <= 1'b0;
            if (((st == S_S1) || (st == S_S2)) && sr_v) begin
                ss_p_v    <= 1'b1;
                ss_p_s2   <= (st == S_S2);
                ss_p_sign <= sr_md[0];
                ss_p_tag  <= sr_tag;
                ss_p_val  <= sr_q0[47:0];
                ss_p_hi   <= sr_md[48:1];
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

            if (cnt_step) cnt <= cnt + 5'd1;

            if (ew_we_q) E_w[ew_tag_q] <= ew_data_q;
            if (e2_we_q) e2_w[e2_tag_q] <= e2_data_q;
            if (ww_we_q) W_w[ww_tag_q] <= ww_data_q;
            if (pw_we_q) P_w[pw_tag_q] <= pw_data_q;
            if (sw_we_q) S_w[sw_tag_q] <= sw_data_q;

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
                        i2e2p_base_r <= EW'(P) - EW'(64);
                        topmax_m_r <= NEG_E;
                        topmax_i_r <= NEG_E;
                        hot_cnt <= '0; inj_cnt <= '0; clip_cnt <= '0; enc_clip_r <= 1'b0;
                        i1_issued <= 1'b0;
                        for (int i = 0; i < N; i++) begin
                            mm_w[i] <= mm[i];
                            vm_w[i] <= vm_i[i];
                            ve_w[i] <= ve_i[i];
                            g_w[i]  <= g[i];
                            wc_w[i] <= wc[i];
                        end
                        if (!go[0]) begin go[0] <= 1'b1; adv_r <= 1'b1; end
                    end
                end

                // ============================================================ m_ema
                S_M1: begin
                    if (cnt[4] && pend_zero && !m1p_v && !m1a_v && !m1s_v && !m1b_v && !m1t_v) begin
 if (!go[1]) begin go[1] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_M2: begin
                    if (cnt[4] && pend_zero && !m1p_v && !m1a_v && !m1s_v && !m1b_v && !m1t_v) begin
 if (!go[2]) begin go[2] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_M2E: begin
                    ec_raw <= topmax_m_r - EW'(60);
                    topmax_neg <= (topmax_m_r == NEG_E);
                    if (!go[50]) begin go[50] <= 1'b1; adv_r <= 1'b1; end
                end
                S_M2F: begin
                    logic signed [EW-1:0] ecv;
                    ecv = topmax_neg ? '0 : ec_raw;
                    ec_r <= ecv;
                    m2d1 <= e1_r - ecv;
                    m2d2 <= e2e_r - ecv;
                    if (!go[51]) begin go[51] <= 1'b1; adv_r <= 1'b1; end
                end
                S_M2G: begin
                    s1_sh_r <= 9'(clipv(m2d1));
                    s2_sh_r <= 9'(clipv(m2d2));
                    if (!go[52]) begin go[52] <= 1'b1; adv_r <= 1'b1; end
                end
                S_M3: begin
          if (cnt[4] && pend_zero && !add_a_v && !add_b_v && !add_c_v) begin  if (!go[3]) begin go[3] <= 1'b1; adv_r <= 1'b1; end end
                end

                // ============================================================ v_ema
                S_V1: begin
                    if (blf_v) begin
                        e1bl_w[blf_idx] <= blf_bl;
                    end
          if (cnt[4] && pend_zero && !bl_busy_q) begin  if (!go[4]) begin go[4] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_V1B: begin
                    if (ab_v && !ab_b1) err_mag_w[ab_idx] <= ab_mag;
                    if (!cnt[4]) begin
                        ap_val <= sxGW(g_w[ci]);
                        ap_idx <= ci; ap_v <= 1'b1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0;
                    end
                    if (cnt[4] && !ap_v && !ab_busy_q) begin
 if (!go[5]) begin go[5] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_V1C: begin
                    if (v2q_v) begin
                        logic [6:0] sg;
                        sg = (v2q_bl > 7'd23) ? 7'(v2q_bl - 7'd23) : 7'd0;
                        v2r_v <= 1'b1; v2r_idx <= v2q_idx; v2r_sg <= sg;
                    end else begin
                        v2r_v <= 1'b0;
                    end
                    if (v2r_v) begin
                        v2_sg_w[v2r_idx]  <= v2r_sg;
                        v2_e2v_w[v2r_idx] <= EW'(2) * (e2e_r + EW'(v2r_sg) + EW'(8));
                    end
                    if (blf_v) begin
                        gbl_w[blf_idx] <= blf_bl;
                        v2q_v <= 1'b1; v2q_idx <= blf_idx; v2q_bl <= blf_bl;
                    end else begin
                        v2q_v <= 1'b0;
                    end
                    if (!cnt[4]) begin
                    end else if (!br_v && !blp_v && !blf_v && !v2q_v && v2r_v) begin
 if (!go[6]) begin go[6] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_V2: begin
          if (cnt[4] && pend_zero) begin  if (!go[7]) begin go[7] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_V3: begin
          if (cnt[4] && pend_zero) begin  if (!go[8]) begin go[8] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_V4: begin
                    if (blf_v) begin
                        wbl_w[blf_idx] <= blf_bl;
                    end
          if (cnt[4] && pend_zero && !bl_busy_q) begin  v5a0_v <= 1'b0; v5a1_v <= 1'b0; v5b_v <= 1'b0; v5b1_v <= 1'b0; v5b2_v <= 1'b0; v5b_idx <= 5'd0; v5c_v <= 1'b0; v5c1_v <= 1'b0; v5c2_v <= 1'b0; v5d_v <= 1'b0; if (!go[9]) begin go[9] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_V5A: begin
                    // stage C0: select the two exponents and block exponent
                    v5c1_v <= v5c_v;
                    if (v5c_v) begin
                        v5c1_idx <= v5c_idx;
                        v5c1_hi  <= v5c_hi;
                        v5c1_zr  <= v5c_zr;
                        v5c1_ec  <= v5c_ec;
                        v5c1_eh  <= v5c_hi ? (v5c_z1 ? NEG_E : v5c_e1v) : v5c_e2v;
                        v5c1_el  <= v5c_hi ? v5c_e2v : (v5c_z1 ? NEG_E : v5c_e1v);
                    end
                    // stage C2: subtract the block exponent
                    v5c2_v <= v5c1_v;
                    if (v5c1_v) begin
                        v5c2_idx <= v5c1_idx;
                        v5c2_hi  <= v5c1_hi;
                        v5c2_zr  <= v5c1_zr;
                        v5c2_ec  <= v5c1_ec;
                        v5c2_dh  <= v5c1_eh - v5c1_ec;
                        v5c2_dl  <= v5c1_el - v5c1_ec;
                    end
                    // stage D: clamp the two shift counts and store the V5 metadata
                    if (v5c2_v) begin
                        logic signed [EW-1:0] sh, sl;
                        sh = clipv(v5c2_dh);
                        sl = clipv(v5c2_dl);
                        v5d_idx <= v5c2_idx;
                        v5d_sh  <= 9'(sh);
                        v5d_sl  <= 9'(sl);
                        v5d_hi  <= v5c2_hi;
                        v5d_zr  <= v5c2_zr;
                        v5d_ec  <= v5c2_ec;
                    end
                    v5d_v <= v5c2_v;
                    if (v5d_v) begin
                        v5_shh_w[v5d_idx] <= v5d_sh;
                        v5_shl_w[v5d_idx] <= v5d_sl;
                        v5_hi_w[v5d_idx]  <= v5d_hi;
                        v5_zero_w[v5d_idx] <= v5d_zr;
                        v5_ec_w[v5d_idx]  <= v5d_ec;
                    end
                    // stage B2b: form zero flag and block exponent
                    v5c_v <= v5b2_v;
                    if (v5b2_v) begin
                        logic signed [EW-1:0] ec;
                        logic zr;
                        zr = (v5b2_top == NEG_E);
                        ec = zr ? '0 : (v5b2_top - EW'(60));
                        v5c_idx <= v5b2_idx;
                        v5c_hi  <= v5b2_hi;
                        v5c_z1  <= v5b2_z1;
                        v5c_zr  <= zr;
                        v5c_ec  <= ec;
                        v5c_e1v <= v5b2_e1v;
                        v5c_e2v <= v5b2_e2v;
                    end
                    // stage B2a: compare the two prepared tops
                    v5b2_v <= v5b1_v;
                    if (v5b1_v) begin
                        logic signed [EW-1:0] top;
                        logic hi;
                        hi  = (v5b1_tp1 >= v5b1_tp2);
                        top = hi ? v5b1_tp1 : v5b1_tp2;
                        v5b2_idx <= v5b1_idx;
                        v5b2_hi  <= hi;
                        v5b2_top <= top;
                        v5b2_z1  <= v5b1_z1;
                        v5b2_e1v <= v5b1_e1v;
                        v5b2_e2v <= v5b1_e2v;
                    end
                    // stage B1: capture the prepared tops from the arrays
                    v5b1_v <= v5b_v;
                    if (v5b_v) begin
                        v5b1_idx <= v5b_idx;
                        v5b1_e1v <= v5_e1v_w[v5b_idx];
                        v5b1_e2v <= v5_e2v_w[v5b_idx];
                        v5b1_tp1 <= v5_tp1_w[v5b_idx];
                        v5b1_tp2 <= v5_tp2_w[v5b_idx];
                        v5b1_z1  <= v5_z1_w[v5b_idx];
                    end
                    // stage A0: capture the raw arrays at ci
                    v5a0_v <= (!cnt[4]);
                    v5a0_idx  <= ci;
                    v5a0_E    <= E_w[ci];
                    v5a0_W    <= W_w[ci];
                    v5a0_ve   <= $signed(ve_w[ci]);
                    v5a0_e2   <= e2_w[ci];
                    v5a0_e1bl <= e1bl_w[ci];
                    v5a0_wbl  <= wbl_w[ci];
                    // stage A1: zero flags and exponent inputs
                    v5a1_v <= v5a0_v;
                    if (v5a0_v) begin
                        v5a1_idx  <= v5a0_idx;
                        v5a1_z1   <= (v5a0_E == 64'sd0);
                        v5a1_z2   <= (v5a0_W == 64'sd0);
                        v5a1_e1v  <= $signed(v5a0_ve) - EW'(16);
                        v5a1_e2v  <= v5a0_e2;
                        v5a1_e1bl <= v5a0_e1bl;
                        v5a1_wbl  <= v5a0_wbl;
                    end
                    // stage A2: form the two candidate tops and write the arrays
                    v5b_v <= v5a1_v;
                    if (v5a1_v) begin
                        logic signed [EW-1:0] tp1, tp2;
                        tp1 = v5a1_z1 ? NEG_E : (v5a1_e1v + EW'($signed(v5a1_e1bl)));
                        tp2 = v5a1_z2 ? NEG_E : (v5a1_e2v + EW'($signed(v5a1_wbl)));
                        v5_z1_w[v5a1_idx]   <= v5a1_z1;
                        v5_z2_w[v5a1_idx]   <= v5a1_z2;
                        v5_e1v_w[v5a1_idx]  <= v5a1_e1v;
                        v5_e2v_w[v5a1_idx]  <= v5a1_e2v;
                        v5_tp1_w[v5a1_idx]  <= tp1;
                        v5_tp2_w[v5a1_idx]  <= tp2;
                        v5b_idx <= v5a1_idx;
                    end
                    if (cnt[4] && !v5a0_v && !v5a1_v && !v5b_v && !v5b1_v && !v5b2_v && !v5c_v && !v5c1_v && !v5c2_v) begin

                        if (!go[10]) begin go[10] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_V5: begin
          if (cnt[4] && pend_zero && !add_a_v && !add_b_v && !add_c_v) begin  if (!go[11]) begin go[11] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_V6A: begin
                    if (blf_v) begin
                        v6bl_w[blf_idx]   <= blf_bl;
                        v6zero_w[blf_idx] <= blf_zero;
                    end
                    if (!cnt[4]) begin
                    end else if (!bl_busy_q) begin
 if (!go[12]) begin go[12] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_V6: begin
                    if (sr_v) begin
                        v6a_v     <= 1'b1;
                        v6a_tag   <= sr_tag;
                        v6a_z     <= sr_md[0];
                        v6a_carry <= (!sr_q0[63]) && (|sr_q0[62:40]);
                        v6a_q     <= sr_q0;
                        v6a_md    <= sr_md;
                    end else begin
                        v6a_v <= 1'b0;
                    end
                    if (v6a_v) begin
                        if (v6a_z) begin
                            vm_a[v6a_tag] <= '0;
                            ve_a[v6a_tag] <= '0;
                        end else begin
                            logic [63:0] vmo;
                            logic signed [EW-1:0] ecv;
                            vmo = v6a_carry ? ($unsigned(v6a_q) >> 1) : $unsigned(v6a_q);
                            ecv = $signed(v6a_md[18:8]);
                            vm_a[v6a_tag] <= VW'(vmo);
                            ve_a[v6a_tag] <= ecv + EW'(v6a_md[7:1]) - EW'(40) + EW'(v6a_carry);
                        end
                    end
          if (cnt[4] && pend_zero && !v6a_v) begin  if (!go[13]) begin go[13] <= 1'b1; adv_r <= 1'b1; end end
                end

                // ============================================================ adam_delta
                S_A0B: begin
                    if (ab_v && !ab_b1) err_mag_w[ab_idx] <= ab_mag;
                    if (!cnt[4]) begin
                        ap_val <= S_w[ci];
                        ap_idx <= ci; ap_v <= 1'b1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0;
                    end
                    if (cnt[4] && !ap_v && !ab_busy_q) begin
 if (!go[15]) begin go[15] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_A0C: begin
                    if (blf_v) begin
                        logic [6:0] blv, k1v;
                        blv  = blf_bl;
                        k1v  = (blv > 7'd32) ? 7'(blv - 7'd32) : 7'd0;
                        e1bl_w[blf_idx]  <= blv;
                        swbl_w[blf_idx]  <= blv;
                        a1_k1_w[blf_idx] <= k1v;
                        a1_sh_w[blf_idx] <= -9'(signed'(k1v));
                    end
                    if (!cnt[4]) begin
                        a1r_v   <= 1'b1;
                        a1r_idx <= {1'b0, ci};
                        a1r_s   <= S_w[ci];
                        a1r_vm  <= vm_a[ci];
                        a1r_ve  <= $signed(ve_a[ci]);
                    end else begin
                        a1r_v <= 1'b0;
                    end
                    if (a1r_v) begin
                        a1f_v    <= 1'b1;
                        a1f_idx  <= a1r_idx;
                        a1f_snz  <= |a1r_s;
                        a1f_vnz  <= |a1r_vm;
                        a1f_hotv <= ($signed(a1r_ve) <= -11'sd87);
                    end else begin
                        a1f_v <= 1'b0;
                    end
                    if (a1f_v) begin
                        a1_live_w[a1f_idx] <= a1f_snz && a1f_vnz;
                        a1_hot_w[a1f_idx]  <= a1f_snz && a1f_vnz && a1f_hotv;
                    end
                    if (cnt[4] && !bl_busy_q && !a1f_v) begin
 if (!go[16]) begin go[16] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_A1: begin
                    if (sh0_in_valid) if (a1_hot_w[ci]) hot_cnt <= hot_cnt + 5'd1;
          if (cnt[4] && pend_zero) begin  if (!go[14]) begin go[14] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_A2: begin
          if (cnt[4] && pend_zero) begin  if (!go[17]) begin go[17] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_A3: begin
          if (cnt[4] && pend_zero && !a3r_v && !a3p_v && !a3q_v) begin  a4s_cnt <= 5'd0; if (!go[18]) begin go[18] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_A4: begin
                    // Fill a5_sh_w through a read register: read e2_w[a4s_cnt], subtract next clock.
                    a4s_p_v <= 1'b0;
                    if (a4s_cnt < N) begin
                        a4s_e     <= e2_w[a4s_cnt[3:0]];
                        a4s_p_idx <= a4s_cnt[3:0];
                        a4s_p_v   <= 1'b1;
                        if (a4s_cnt == 5'(N-1)) a4s_cnt <= N;
                        else a4s_cnt <= a4s_cnt + 5'd1;
                    end
                    if (a4s_p_v) a5_sh_w[a4s_p_idx] <= 9'(a4s_e - ebmax_r);
                    // Prefetch the next multiplier operand into a register. The shared mul
                    // counter advances cnt when the current request is accepted.
                    if (a4_rv && raw_ready) begin
                        if (ci == 4'hf) begin
                            a4_rv <= 1'b0;
                        end else begin
                            a4_e_q <= E_w[4'(ci + 4'd1)];
                            a4_tag <= 4'(ci + 4'd1);
                        end
                    end else if (!a4_rv && !cnt[4]) begin
                        a4_e_q <= E_w[ci];
                        a4_tag <= ci;
                        a4_rv  <= 1'b1;
                    end
          if (cnt[4] && !a4_rv && pend_zero && a4s_cnt == N && !a4s_p_v) begin  if (!go[19]) begin go[19] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_A5: begin
          if (cnt[4] && pend_zero) begin  if (!go[20]) begin go[20] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_A6: begin
                    if (sr_v) dw_f[sr_tag] <= sr_q0;
                    if (cnt[4] && pend_zero) begin

                        if (BIAS) begin
                            amaxbl_r <= 7'd0;
                            if (!go[21]) begin go[21] <= 1'b1; adv_r <= 1'b1; end
                        end else begin
                            amax48_r <= 48'd0;
                            if (!go[21]) begin go[21] <= 1'b1; adv_r <= 1'b1; end
                        end
                    end
                end

                // ============================================================ store_project (weight)
                S_S1: begin
                    if (ss_c_v && !ss_c_s2) begin
                        TGT_w[ss_c_tag] <= ss_c_val;
                        enc_vs_r[ss_c_tag] <= ss_c_val[47];
                    end
                    if (ss_d_v && !ss_d_s2) begin
                        s1m_w[ss_d_tag] <= ss_d_mag[47:0];
                        enc_v_r[ss_d_tag] <= $signed(ss_d_mag[47:0]);
                    end
          if (cnt[4] && pend_zero && !ss_busy_q) begin
 s1m_cnt <= 5'd0; s1m_ph <= 3'd0; s1m_gt <= 1'b0; s1m_eq <= 1'b0;
                        if (!go[22]) begin go[22] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_S1M: begin
                    if (s1m_ph == 3'd0) begin
                        s1m_x  <= s1m_w[s1m_cnt[3:0]];
                        s1m_gt <= 1'b0;
                        s1m_eq <= 1'b1;
                    end else if (s1m_ph == 3'd1) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[47:40] > amax48_r[47:40]));
                        s1m_eq <= s1m_eq && (s1m_x[47:40] == amax48_r[47:40]);
                    end else if (s1m_ph == 3'd2) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[39:32] > amax48_r[39:32]));
                        s1m_eq <= s1m_eq && (s1m_x[39:32] == amax48_r[39:32]);
                    end else if (s1m_ph == 3'd3) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[31:24] > amax48_r[31:24]));
                        s1m_eq <= s1m_eq && (s1m_x[31:24] == amax48_r[31:24]);
                    end else if (s1m_ph == 3'd4) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[23:16] > amax48_r[23:16]));
                        s1m_eq <= s1m_eq && (s1m_x[23:16] == amax48_r[23:16]);
                    end else if (s1m_ph == 3'd5) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[15:8] > amax48_r[15:8]));
                        s1m_eq <= s1m_eq && (s1m_x[15:8] == amax48_r[15:8]);
                    end else if (s1m_ph == 3'd6) begin
                        s1m_gt <= s1m_gt || (s1m_eq && (s1m_x[7:0] > amax48_r[7:0]));
                        s1m_eq <= s1m_eq && (s1m_x[7:0] == amax48_r[7:0]);
                    end
                    if (s1m_ph == 3'd7) begin
                        if (s1m_gt) amax48_r <= s1m_x;
                        s1m_ph <= 3'd0;
                        if (s1m_cnt == 5'd15) begin
                            s1m_cnt <= 5'd0;

                            if (!go[54]) begin go[54] <= 1'b1; adv_r <= 1'b1; end
                        end else begin
                            s1m_cnt <= s1m_cnt + 5'd1;
                        end
                    end else begin
                        s1m_ph <= s1m_ph + 3'd1;
                    end
                end
                S_ENC_GO: begin

                    if (!go[23]) begin go[23] <= 1'b1; adv_r <= 1'b1; end
                end
                S_ENC_WAIT: begin
                    if (enc_done_w) begin
                        for (int i = 0; i < N; i++) wc_new[i] <= enc_p_w[i];
                        ws_new_r <= $signed({{(EW-WW){1'b0}}, enc_scale_w[WW-1:0]});
                        enc_clip_r <= enc_clip_w;

                        if (!go[24]) begin go[24] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_S2: begin
                    if (ss_c_v && ss_c_s2) begin
                        err_f[ss_c_tag] <= sx48(ss_c_val);
                    end
          if (cnt[4] && pend_zero && !ss_busy_q) begin  if (!go[25]) begin go[25] <= 1'b1; adv_r <= 1'b1; end end
                end

                // ============================================================ inject (weight)
                S_I1: begin
                    if (sh0_in_valid) i1_issued <= 1'b1;
                    if (sr_v) begin
                        logic signed [63:0] bv;
                        bv = sr_q0 <<< 6;
                        bnd_r <= bv;
                        nbnd_r <= -bv;
                        bnd_nz_r <= (bv != 64'sd0);
                        i1_issued <= 1'b0;

                        if (!go[26]) begin go[26] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I1N1: begin
                    bnda_sign  <= bnd_r[63];
                    bnda_lo    <= bnd_r[63] ? (32'(~bnd_r[31:0]) + 32'd1) : bnd_r[31:0];
                    bnda_hiraw <= bnd_r[63:32];
                    bnda_loz   <= (bnd_r[31:0] == 32'd0);
                    if (!go[27]) begin go[27] <= 1'b1; adv_r <= 1'b1; end
                end
                S_I1N1A: begin
                    bnd_abs_r <= {(bnda_sign ? (32'(~bnda_hiraw) + {31'd0, bnda_loz}) : bnda_hiraw), bnda_lo};
                    if (!go[53]) begin go[53] <= 1'b1; adv_r <= 1'b1; end
                end
                S_I1N2: begin
                    if (!go[28]) begin go[28] <= 1'b1; adv_r <= 1'b1; end
                end
                S_I1N3: begin
                    if (blf_v) begin
                        bnd_bl_r <= blf_bl;
                        if (!go[29]) begin go[29] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I1B: begin
                    if (ab_v && !ab_b1) err_mag_w[ab_idx] <= ab_mag;
                    if (!cnt[4]) begin
                        ap_val <= E_w[ci];
                        ap_idx <= ci; ap_v <= 1'b1;
                    end else if (ap_v) begin
                        ap_v <= 1'b0;
                    end
                    if (cnt[4] && !ap_v && !ab_busy_q) begin
 if (!go[30]) begin go[30] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I1C: begin
                    if (bls_v) begin
                        i2_sh_w[bls_idx]  <= -9'(signed'(bls_sn));
                        i2_e2p_w[bls_idx] <= i2e2p_base_r + EW'(bls_sn);
                    end
                    if (blq_v) begin
                        logic [6:0] ibl, snv;
                        ibl = (blq_bl > bnd_bl_r) ? bnd_bl_r : blq_bl;
                        snv = (ibl > 7'd24) ? 7'(ibl - 7'd24) : 7'd0;
                        bls_idx <= blq_idx;
                        bls_sn  <= snv;
                    end
                    bls_v <= blq_v;
                    if (blf_v) begin
                        e1bl_w[blf_idx] <= blf_bl;
                        blq_v <= 1'b1; blq_idx <= blf_idx; blq_bl <= blf_bl;
                    end else begin
                        blq_v <= 1'b0;
                    end
                    if (!cnt[4]) begin
                    end else if (!bl_busy_q) begin
 i2p_v <= 1'b0; if (!go[31]) begin go[31] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I1D: begin
                    if (i2q_v) begin
                        logic signed [63:0] evc;
                        logic livev, clipv;
                        evc   = i2q_gtb ? bnd_r : (i2q_gtn ? nbnd_r : i2q_e1);
                        livev = i2q_vmnz && (i2q_gtb ? bnd_nz_r : (i2q_gtn ? bnd_nz_r : i2q_e1nz));
                        clipv = i2q_gtb | i2q_gtn;
                        i2_evc_w[i2q_idx]  <= evc;
                        i2_live_w[i2q_idx] <= livev;
                        i2_clip_w[i2q_idx] <= clipv;
                    end
                    // stage q: compare the registered raw operand
                    i2q_v <= 1'b0;
                    if (i2p_v) begin
                        i2q_v    <= 1'b1;
                        i2q_gtb  <= i2p_gtb_c;
                        i2q_gtn  <= i2p_gtn_c;
                        i2q_e1nz <= (i2p_e1 != 64'sd0);
                        i2q_vmnz <= (i2p_vm != '0);
                        i2q_idx  <= i2p_idx;
                        i2q_e1   <= i2p_e1;
                    end
                    // stage p: raw array read
                    i2p_v <= 1'b0;
                    if (!cnt[4]) begin
                        i2p_e1   <= E_w[ci];
                        i2p_vm   <= vm_a[ci];
                        i2p_idx  <= ci;
                        i2p_v    <= 1'b1;
                    end
                    if (cnt[4] && !i2p_v && !i2q_v) begin
                        if (!go[32]) begin go[32] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I2: begin
                    if (sh0_in_valid && i2_clip_inc) inj_cnt <= inj_cnt + 5'd1;
          if (cnt[4] && pend_zero) begin  if (!go[33]) begin go[33] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_I3: begin
          if (cnt[4] && pend_zero) begin  if (!go[34]) begin go[34] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_I4: begin
                    if (cnt[4] && pend_zero && !i4p_v && !i4a_v && !i4s_v && !i4t_v && !i4u_v && !i4v_v) begin  if (!go[35]) begin go[35] <= 1'b1; adv_r <= 1'b1; end end
                end
                S_I5: begin
                    if (cnt[4] && pend_zero && !i5p_v && !i5a_v && !i5m_v && !i5s_v && !i5b_v) begin
                        topmax_i_r <= NEG_E;
                        i5t_v <= 1'b0;
            i5u_v <= 1'b0;
 if (!go[36]) begin go[36] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I5T: begin
                    if (!cnt[4]) begin
                        logic signed [EW-1:0] ep2v, t1, t2;
                        ep2v = e2_w[ci];
                        t1 = (swbl_w[ci] == 7'd0) ? NEG_E : (ec_r + EW'(swbl_w[ci]));
                        t2 = (w2bl_w[ci] == 7'd0) ? NEG_E : (ep2v + EW'(w2bl_w[ci]));
                        i5t_t1 <= t1;
                        i5t_t2 <= t2;
                        i5t_v  <= 1'b1;
                    end else begin
                        i5t_v <= 1'b0;
                    end
                    i5u_v <= i5t_v;
                    if (i5t_v) i5u_mx <= (i5t_t1 > i5t_t2) ? i5t_t1 : i5t_t2;
                    if (i5u_v) begin
                        if (i5u_mx > topmax_i_r) topmax_i_r <= i5u_mx;
                    end
                    if (cnt[4] && !i5t_v && !i5u_v) begin
 if (!go[37]) begin go[37] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_I5TD: begin
                    ec2_r <= (topmax_i_r == NEG_E) ? '0 : (topmax_i_r - EW'(60));
 if (!go[38]) begin go[38] <= 1'b1; adv_r <= 1'b1; end
                end
                S_I6: begin
                    if (cnt[4] && pend_zero && !add_a_v && !add_b_v && !add_c_v) begin
                        ec_r <= ec2_r;
                        amaxbl_r <= 7'd0;
 if (!go[39]) begin go[39] <= 1'b1; adv_r <= 1'b1; end
                    end
                end

                // ============================================================ bfp_round
                S_B1: begin
                    if (blf_v) begin
                        if (blf_bl > amaxbl_r) amaxbl_r <= blf_bl;
                    end
                    if (!cnt[4]) begin
                    end else if (!ab_busy_q && !bl_busy_q) begin

                        if (!go[40]) begin go[40] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_B1D: begin
                    logic [6:0] blA;
                    blA  = amaxbl_r;
                    s0_r <= (blA > 7'(MBITS-1)) ? (blA - 7'(MBITS-1)) : 7'd0;
                    over_r <= 1'b0;

                    if (!go[41]) begin go[41] <= 1'b1; adv_r <= 1'b1; end
                end
                S_B2: begin
                    if (sr_v) begin
                        logic signed [63:0] cap_s;
                        cap_s = $signed((64'd1 << (MBITS-1)) - 64'd1);
                        if (($signed(sr_q0) > cap_s) || ($signed(sr_q0) < -cap_s))
                            over_r <= 1'b1;
                    end
                    if (cnt[4] && pend_zero) begin
                        s1b_r <= s0_r + (over_r ? 7'd1 : 7'd0);
 if (!go[42]) begin go[42] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_B3: begin
                    if (sr_v) mm_f[sr_tag] <= MW'(sr_q0);
                    if (cnt[4] && pend_zero) begin
                        me_res <= ec_r + EW'(s1b_r);

                        if (BIAS || !R6) begin if (!go[43]) begin go[43] <= 1'b1; adv_r <= 1'b1; end end
                        else begin
                            flmin_r <= 11'sd1023;
                            if (!go[43]) begin go[43] <= 1'b1; adv_r <= 1'b1; end
                        end
                    end
                end

                // ============================================================ v_store_r6
                S_R0B: begin
                    if (!cnt[4]) begin
                        err_mag_w[ci] <= {24'd0, vm_a[ci]};
                        if (cnt == 5'(N-1)) begin  if (!go[44]) begin go[44] <= 1'b1; adv_r <= 1'b1; end end
                    end
                end
                S_R0C: begin
                    if (blf_v) begin
                        r1bl_w[blf_idx] <= blf_bl;
                    end
                    if (!cnt[4]) begin
                    end else if (!bl_busy_q) begin
 if (!go[45]) begin go[45] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_R0D: begin
                    if (r0d1_v) begin
                        r1_nz_w[r0d1_idx]  <= r0d1_nz;
                        r1_k_w[r0d1_idx]   <= r0d1_k_w;
                        r1_fl_w[r0d1_idx]  <= r0d1_fl_w;
                        r1_thr_w[r0d1_idx] <= r0d1_thr_w;
                    end
                    if (r0r_v) begin
                        logic nz;
                        logic [6:0] blv, kv, thr;
                        nz  = |r0r_vm;
                        blv = r0r_bl;
                        kv  = (nz && (blv > 7'd0)) ? 7'(blv - 7'd1) : 7'd0;
                        thr = (7'd62 > kv) ? 7'(7'd62 - kv) : 7'd0;
                        r0a_v   <= 1'b1;
                        r0a_nz  <= nz;
                        r0a_kv  <= kv;
                        r0a_thr <= thr;
                        r0a_ve  <= r0r_ve;
                        r0a_idx <= r0r_idx;
                    end else begin
                        r0a_v <= 1'b0;
                    end
                    if (r0a_v) begin
                        r0d1_nz    <= r0a_nz;
                        r0d1_k_w   <= r0a_kv;
                        r0d1_fl_w  <= $signed(r0a_ve) + EW'(r0a_kv);
                        r0d1_thr_w <= r0a_thr;
                        r0d1_idx   <= r0a_idx;
                        r0d1_v     <= 1'b1;
                    end else begin
                        r0d1_v <= 1'b0;
                    end
                    if (!cnt[4]) begin
                        r0r_v   <= 1'b1;
                        r0r_idx <= {1'b0, ci};
                        r0r_vm  <= vm_a[ci];
                        r0r_ve  <= $signed(ve_a[ci]);
                        r0r_bl  <= r1bl_w[ci];
                    end else begin
                        r0r_v <= 1'b0;
                        if (!r0r_v && !r0a_v && r0d1_v) begin

                            if (!go[46]) begin go[46] <= 1'b1; adv_r <= 1'b1; end
                        end
                    end
                end
                S_R1: begin
                    if (r1a_v && r1a_nz) begin
                        if (r1a_fl < flmin_r) flmin_r <= r1a_fl;
                    end
                    if (sr_v) begin
                        r1a_v     <= 1'b1;
                        r1a_nz    <= sr_md[0];
                        r1a_tag   <= sr_tag;
                        r1a_fl    <= $signed(sr_md[11:1]);
                        r1a_hi_gt <= (sr_md[51:32] > sr_q0[39:20]);
                        r1a_hi_eq <= (sr_md[51:32] == sr_q0[39:20]);
                        r1a_lo_gt <= (sr_md[31:12] > sr_q0[19:0]);
                    end else begin
                        r1a_v <= 1'b0;
                    end
                    if (cnt[4] && pend_zero && !r1a_v) begin
                        logic signed [EW-1:0] twoe;
                        twoe = -($signed(flmin_r) >>> 1) - ($signed(flmin_r) >>> 1);
                        cap_r <= EW'(62) - twoe;
 if (!go[47]) begin go[47] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
                S_R2: begin
                    if (!cnt[4]) begin
                        r2r_v   <= 1'b1;
                        r2r_idx <= ci;
                        r2r_e   <= E_w[ci];
                    end else begin
                        r2r_v <= 1'b0;
                    end
                    if (r2r_v) begin
                        logic nz;
                        logic signed [EW-1:0] Lv, Lq;
                        nz = r2r_e[11];
                        Lv = $signed(r2r_e[10:0]);
                        Lq = (Lv < cap_r) ? Lv : cap_r;
                        r2f_v   <= 1'b1;
                        r2f_idx <= r2r_idx;
                        r2f_nz  <= nz;
                        r2f_lq  <= Lq;
                    end else begin
                        r2f_v <= 1'b0;
                    end
                    if (r2f_v) begin
                        if (r2f_nz) begin
                            vm_f[r2f_idx] <= VW'(1) << (VW - 1);
                            ve_f[r2f_idx] <= r2f_lq - EW'(VW - 1);
                        end else begin
                            vm_f[r2f_idx] <= '0;
                            ve_f[r2f_idx] <= '0;
                        end
                    end
                    if (cnt[4] && !r2_busy_q) begin

                        if (!go[48]) begin go[48] <= 1'b1; adv_r <= 1'b1; end
                    end
                end

                S_DONE: begin
                    if (!go[49]) begin
                        done_req <= 1'b1;
                        begin go[49] <= 1'b1; adv_r <= 1'b1; end
                    end
                end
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
