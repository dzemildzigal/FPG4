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
        abs64u = v[63] ? (~$unsigned(v) + 64'd1) : $unsigned(v);
    endfunction

    function automatic logic [6:0] bl64f(input logic signed [63:0] v);
        logic [63:0] a;
        logic g32, g16, g8, g4, g2, g1;
        logic [31:0] w1;
        logic [15:0] w2;
        logic [7:0]  w3;
        logic [3:0]  w4;
        logic [1:0]  w5;
        a = v[63] ? (~$unsigned(v) + 64'd1) : $unsigned(v);
        g32 = |a[63:32]; w1 = g32 ? a[63:32] : a[31:0];
        g16 = |w1[31:16]; w2 = g16 ? w1[31:16] : w1[15:0];
        g8  = |w2[15:8];  w3 = g8  ? w2[15:8]  : w2[7:0];
        g4  = |w3[7:4];   w4 = g4  ? w3[7:4]   : w3[3:0];
        g2  = |w4[3:2];   w5 = g2  ? w4[3:2]   : w4[1:0];
        g1  = w5[1];
        if (a == 64'd0) bl64f = 7'd0;
        else bl64f = 7'd1 + (g32 ? 7'd32 : 7'd0) + (g16 ? 7'd16 : 7'd0)
                            + (g8  ? 7'd8  : 7'd0) + (g4  ? 7'd4  : 7'd0)
                            + (g2  ? 7'd2  : 7'd0) + (g1  ? 7'd1  : 7'd0);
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

    typedef enum logic [5:0] {
        S_IDLE,
        S_M1, S_M2, S_M3,
        S_V1, S_V2, S_V3, S_V4, S_V5, S_V6,
        S_A1, S_A2, S_A3, S_A4, S_A5, S_A6,
        S_S1, S_ENC_GO, S_ENC_WAIT, S_S2,
        S_I1, S_I2, S_I3, S_I4, S_I5, S_I5T, S_I5TD, S_I6,
        S_B1, S_B1D, S_B2, S_B3,
        S_R1, S_R2,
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
    logic [4:0]           hot_cnt, inj_cnt;
    logic [5:0]           clip_cnt;
    logic                 enc_clip_r;
    logic                 i1_issued;

    logic [4:0] cnt;
    logic [5:0] pend;
    logic [3:0] ci;
    assign ci = cnt[3:0];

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

    opt_vpow u_vp (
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

    logic signed [63:0] i5_tmp;
    logic signed [EW-1:0] i5_e2p2;
    logic i5_live;

    logic signed [63:0] m1_mm64, m2_g64;
    always_comb m1_mm64 = sxMW(mm_w[ci]);
    always_comb m2_g64  = sxGW(g_w[ci]);

    // V2: abs(g), scale, e2v
    always_comb begin
        logic signed [63:0] gg;
        gg = sxGW(g_w[ci]);
        v2_ag = gg[63] ? (~$unsigned(gg) + 64'd1) : $unsigned(gg);
        v2_bl = bl64f($signed(v2_ag));
        v2_sg = (v2_bl > 7'd23) ? (v2_bl - 7'd23) : 7'd0;
        v2_e2v = EW'(2) * (pg_s - EW'(68) + EW'(v2_sg)) - EW'(16);
    end

    // V5: align the two squared/v products under the block top
    always_comb begin
        logic signed [6:0] blt1, blt2;
        v5_t1 = E_w[ci];
        v5_t2 = W_w[ci];
        v5_e1v = $signed(ve_w[ci]) - EW'(16);
        v5_e2v = e2_w[ci];
        blt1 = bl64f(v5_t1);
        blt2 = bl64f(v5_t2);
        v5_tp1 = (v5_t1 == 64'sd0) ? NEG_E : (v5_e1v + EW'(blt1));
        v5_tp2 = (v5_t2 == 64'sd0) ? NEG_E : (v5_e2v + EW'(blt2));
        v5_top = (v5_tp1 >= v5_tp2) ? v5_tp1 : v5_tp2;
        v5_zero = (v5_top == NEG_E);
        v5_hi = (v5_tp1 >= v5_tp2);
        v5_ec = v5_zero ? '0 : (v5_top - EW'(60));
        if (v5_hi) begin
            v5_th = v5_t1;
            v5_tl = v5_t2;
            v5_eh = (v5_t1 == 64'sd0) ? NEG_E : v5_e1v;
            v5_el = v5_e2v;
        end else begin
            v5_th = v5_t2;
            v5_tl = v5_t1;
            v5_eh = v5_e2v;
            v5_el = (v5_t1 == 64'sd0) ? NEG_E : v5_e1v;
        end
        v5_thz = (v5_th == 64'sd0);
        v5_tlz = (v5_tl == 64'sd0);
    end

    // V6: normalize the aligned sum
    always_comb begin
        v6_bls = bl64f(P_w[ci]);
        v6_zero = (P_w[ci] == 64'sd0);
    end

    // A1: meta for the Adam first shift
    always_comb begin
        a1_s = S_w[ci];
        a1_live = (a1_s != 64'sd0) && (vm_a[ci] != '0);
        a1_hot = a1_live && ((((-$signed(ve_a[ci])) - 11'sd39) >>> 1) >= 11'sd24);
        a1_k1 = (bl64f(a1_s) > 7'd32) ? 7'(bl64f(a1_s) - 7'd32) : 7'd0;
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
    always_comb begin
        i2_e1 = E_w[ci];
        if (i2_e1 > bnd_r) begin
            i2_evc = bnd_r;
            i2_clip_inc = 1'b1;
        end else if (i2_e1 < nbnd_r) begin
            i2_evc = nbnd_r;
            i2_clip_inc = 1'b1;
        end else begin
            i2_evc = i2_e1;
            i2_clip_inc = 1'b0;
        end
        i2_live = (vm_a[ci] != '0) && (i2_evc != 64'sd0);
        i2_bl = bl64f(i2_evc);
        i2_sn = (i2_bl > 7'd24) ? (i2_bl - 7'd24) : 7'd0;
        i2_e2p = EW'(P_r) - EW'(68) + EW'(i2_sn) + EW'(4);
    end

    // R1: threshold and flmin candidate
    always_comb begin
        r1_vm = $signed({24'd0, vm_a[ci]});
        r1_nz = (vm_a[ci] != '0);
        r1_bl = bl64f(r1_vm);
        r1_k  = (r1_nz && (r1_bl > 7'd0)) ? (r1_bl - 7'd1) : 7'd0;
        r1_fl = $signed(ve_a[ci]) + EW'(r1_k);
        r1_shthr = (7'd62 > r1_k) ? (7'd62 - r1_k) : 7'd0;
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
                    sh0_in_s = 9'(clipv(v5_eh - v5_ec));
                    sh1_in_mode = 2'd0; sh1_in_v = v5_tl;
                    sh1_in_s = 9'(clipv(v5_el - v5_ec));
                end
                S_V6: begin
                    sh0_in_mode = 2'd0; sh0_in_v = P_w[ci];
                    sh0_in_s = 9'sd40 - 9'(v6_bls);
                end
                S_A1: begin
                    sh0_in_mode = 2'd0; sh0_in_v = a1_s;
                    sh0_in_s = -9'(signed'(a1_k1));
                end
                S_A5: begin
                    sh0_in_mode = 2'd0; sh0_in_v = W_w[ci];
                    sh0_in_s = 9'(-(ebmax_r - e2_w[ci]));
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
                    sh0_in_s = -9'(signed'(i2_sn));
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
            P_r <= '0; pg_r <= '0; ct_r <= '0; at_r <= '0; ct2_r <= '0;
            me_r <= '0; me_res <= '0; ws_r <= '0; ws_new_r <= '0;
            e1_r <= '0; e2e_r <= '0; ec_r <= '0; ec2_r <= '0;
            ebmax_r <= NEG_E; topmax_r <= NEG_E;
            s1_sh_r <= '0; s2_sh_r <= '0; flmin_r <= 11'sd1023; cap_r <= '0;
            s0_r <= '0; s1b_r <= '0; over_r <= 1'b0;
            amax64_r <= '0; amax48_r <= '0;
            bnd_r <= '0; nbnd_r <= '0;
            hot_cnt <= '0; inj_cnt <= '0; clip_cnt <= '0; enc_clip_r <= 1'b0;
            i1_issued <= 1'b0;
            sh_md1 <= 64'd0; sh_md2 <= 64'd0; sh_md3 <= 64'd0; sh_md4 <= 64'd0; sh_md5 <= 64'd0;
        end else begin
            done <= 1'b0;

            // metadata pipeline tracks the five-register shifter output valid
            sh_md1 <= sh_md_in;
            sh_md2 <= sh_md1;
            sh_md3 <= sh_md2;
            sh_md4 <= sh_md3;
            sh_md5 <= sh_md4;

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
                        logic signed [EW-1:0] tv1, tm;
                        W_w[mul_rsp_tag] <= mul_rsp_p;
                        tv1 = (mul_rsp_p == 64'sd0) ? NEG_E : (e1_r + EW'(bl64f(mul_rsp_p)));
                        tm = topmax_r;
                        if (tv1 > tm) tm = tv1;
                        topmax_r <= tm;
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_M2; end
                end
                S_M2: begin
                    if (mul_rsp_valid) begin
                        logic signed [EW-1:0] tv2, tm;
                        E_w[mul_rsp_tag] <= mul_rsp_p;
                        tv2 = (mul_rsp_p == 64'sd0) ? NEG_E : (e2e_r + EW'(bl64f(mul_rsp_p)));
                        tm = topmax_r;
                        if (tv2 > tm) tm = tv2;
                        topmax_r <= tm;
                    end
                    if (cnt == N && pend == 0) begin
                        logic signed [EW-1:0] ec;
                        ec = (topmax_r == NEG_E) ? '0 : (topmax_r - EW'(60));
                        ec_r <= ec;
                        s1_sh_r <= 9'(clipv(e1_r - ec));
                        s2_sh_r <= 9'(clipv(e2e_r - ec));
                        cnt <= 0; pend <= 0; st <= S_M3;
                    end
                end
                S_M3: begin
                    if (sh0_out_valid) begin
                        S_w[sh0_out_tag] <= (sh_md5[0] ? 64'sd0 : sh0_out_q) +
                                            (sh_md5[1] ? 64'sd0 : sh1_out_q);
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V1; end
                end

                // ============================================================ v_ema
                S_V1: begin
                    if (mul_rsp_valid) E_w[mul_rsp_tag] <= mul_rsp_p;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V2; end
                end
                S_V2: begin
                    if (sh0_in_valid) e2_w[ci] <= v2_e2v;
                    if (sh0_out_valid) P_w[sh0_out_tag] <= sh0_out_q;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V3; end
                end
                S_V3: begin
                    if (mul_rsp_valid) W_w[mul_rsp_tag] <= mul_rsp_p;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V4; end
                end
                S_V4: begin
                    if (mul_rsp_valid) W_w[mul_rsp_tag] <= mul_rsp_p;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V5; end
                end
                S_V5: begin
                    if (sh0_in_valid) e2_w[ci] <= v5_ec;
                    if (sh0_out_valid) begin
                        P_w[sh0_out_tag] <= ((sh_md5[0] || sh_md5[1]) ? 64'sd0 : sh0_out_q) +
                                            ((sh_md5[0] || sh_md5[2]) ? 64'sd0 : sh1_out_q);
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_V6; end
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
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A1; end
                end

                // ============================================================ adam_delta
                S_A1: begin
                    if (sh0_in_valid) if (a1_hot) hot_cnt <= hot_cnt + 5'd1;
                    if (sh0_out_valid) begin
                        W_w[sh0_out_tag] <= {21'd0, sh_md5[8], sh_md5[7], sh_md5[6:0], sh0_out_q[33:0]};
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A2; end
                end
                S_A2: begin
                    if (vp_out_valid) E_w[vp_out_tag] <= {22'd0, vp_out_re, vp_out_mant};
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A3; end
                end
                S_A3: begin
                    if (mul_issue) begin
                        e2_w[ci] <= a3_e2cl;
                        live_w[ci] <= a3_live;
                        if (a3_clip_inc) clip_cnt <= clip_cnt + 6'd1;
                        if (a3_e2cl > ebmax_r) ebmax_r <= a3_e2cl;
                    end
                    if (mul_rsp_valid) E_w[mul_rsp_tag] <= mul_rsp_p;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A4; end
                end
                S_A4: begin
                    if (mul_rsp_valid) W_w[mul_rsp_tag] <= mul_rsp_p;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A5; end
                end
                S_A5: begin
                    if (sh0_out_valid) P_w[sh0_out_tag] <= sh_md5[0] ? sh0_out_q : 64'sd0;
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_A6; end
                end
                S_A6: begin
                    if (sh0_out_valid) dw_f[sh0_out_tag] <= sh0_out_q;
                    if (cnt == N && pend == 0) begin
                        cnt <= 0; pend <= 0;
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
                    if (sh0_out_valid) begin
                        logic signed [47:0] dec48;
                        logic signed [48:0] diff49;
                        logic signed [47:0] tgt;
                        logic [47:0] tm;
                        dec48 = sh_md5[0] ? $signed(48'(-sh0_out_q)) : $signed(48'(sh0_out_q));
                        diff49 = $signed({dec48[47], dec48}) - $signed({sh_md5[48], sh_md5[48:1]});
                        tgt = clamp49(diff49);
                        TGT_w[sh0_out_tag] <= tgt;
                        tm = mag48w(tgt);
                        if (tm > amax48_r) amax48_r <= tm;
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_ENC_GO; end
                end
                S_ENC_GO: begin
                    cnt <= 0; pend <= 0;
                    st <= S_ENC_WAIT;
                end
                S_ENC_WAIT: begin
                    if (enc_done_w) begin
                        for (int i = 0; i < N; i++) wc_new[i] <= enc_p_w[i];
                        ws_new_r <= $signed({{(EW-WW){1'b0}}, enc_scale_w[WW-1:0]});
                        enc_clip_r <= enc_clip_w;
                        cnt <= 0; pend <= 0;
                        st <= S_S2;
                    end
                end
                S_S2: begin
                    if (sh0_out_valid) begin
                        logic signed [47:0] dec48;
                        logic signed [48:0] diff49;
                        logic signed [47:0] errv;
                        dec48 = sh_md5[0] ? $signed(48'(-sh0_out_q)) : $signed(48'(sh0_out_q));
                        diff49 = $signed({sh_md5[48], sh_md5[48:1]}) -
                                 $signed({dec48[47], dec48});
                        errv = clamp49(diff49);
                        E_w[sh0_out_tag] <= sx48(errv);
                        err_f[sh0_out_tag] <= sx48(errv);
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_I1; end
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
                        cnt <= 0; pend <= 0;
                        st <= S_I2;
                    end
                end
                S_I2: begin
                    if (sh0_in_valid && i2_clip_inc) inj_cnt <= inj_cnt + 5'd1;
                    if (sh0_out_valid) begin
                        W_w[sh0_out_tag] <= {26'd0, sh_md5[11], sh_md5[10:0], sh0_out_q[25:0]};
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_I3; end
                end
                S_I3: begin
                    if (vp_out_valid) E_w[vp_out_tag] <= {22'd0, vp_out_re, vp_out_mant};
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_I4; end
                end
                S_I4: begin
                    if (mul_rsp_valid) begin
                        logic signed [63:0] tmpv, ep, sep, ep2;
                        logic lv;
                        tmpv = sr24f(mul_rsp_p);
                        lv = mul_rsp_md[0];
                        ep = $signed(mul_rsp_md[11:1]);
                        sep = $signed(mul_rsp_md[22:12]);
                        ep2 = ep + sep;
                        E_w[mul_rsp_tag] <= {18'd0, lv, ep2[10:0], tmpv[33:0]};
                    end
                    if (cnt == N && pend == 0) begin cnt <= 0; pend <= 0; st <= S_I5; end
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
                    if (cnt == N && pend == 0) begin
                        topmax_r <= NEG_E;
                        cnt <= 0; pend <= 0; st <= S_I5T;
                    end
                end
                S_I5T: begin
                    if (cnt < N) begin
                        logic signed [63:0] p2v;
                        logic signed [EW-1:0] ep2v, t1, t2, tm;
                        p2v = W_w[ci];
                        ep2v = e2_w[ci];
                        t1 = (S_w[ci] == 64'sd0) ? NEG_E : (ec_r + EW'(bl64f(S_w[ci])));
                        t2 = (p2v == 64'sd0) ? NEG_E : (ep2v + EW'(bl64f(p2v)));
                        tm = topmax_r;
                        if (t1 > tm) tm = t1;
                        if (t2 > tm) tm = t2;
                        topmax_r <= tm;
                        if (cnt == 5'(N-1)) begin cnt <= 0; st <= S_I5TD; end
                        else cnt <= cnt + 5'd1;
                    end
                end
                S_I5TD: begin
                    ec2_r <= (topmax_r == NEG_E) ? '0 : (topmax_r - EW'(60));
                    cnt <= 0; pend <= 0; st <= S_I6;
                end
                S_I6: begin
                    if (sh0_out_valid) begin
                        S_w[sh0_out_tag] <= (sh_md5[0] ? 64'sd0 : sh0_out_q) +
                                            (sh_md5[1] ? 64'sd0 : sh1_out_q);
                    end
                    if (cnt == N && pend == 0) begin
                        ec_r <= ec2_r;
                        amax64_r <= 64'd0;
                        cnt <= 0; pend <= 0; st <= S_B1;
                    end
                end

                // ============================================================ bfp_round
                S_B1: begin
                    if (cnt < N) begin
                        logic [63:0] av;
                        av = abs64u(S_w[ci]);
                        if (av > amax64_r) amax64_r <= av;
                        if (cnt == 5'(N-1)) begin cnt <= 0; st <= S_B1D; end
                        else cnt <= cnt + 5'd1;
                    end
                end
                S_B1D: begin
                    logic [6:0] blA;
                    blA = bl64f($signed(amax64_r));
                    s0_r <= (blA > 7'(MBITS-1)) ? (blA - 7'(MBITS-1)) : 7'd0;
                    over_r <= 1'b0;
                    cnt <= 0; pend <= 0;
                    st <= S_B2;
                end
                S_B2: begin
                    if (sh0_out_valid) begin
                        logic [63:0] q0a, cap;
                        q0a = abs64u(sh0_out_q);
                        cap = (64'd1 << (MBITS-1)) - 64'd1;
                        if (q0a > cap) over_r <= 1'b1;
                    end
                    if (cnt == N && pend == 0) begin
                        s1b_r <= s0_r + (over_r ? 7'd1 : 7'd0);
                        cnt <= 0; pend <= 0; st <= S_B3;
                    end
                end
                S_B3: begin
                    if (sh0_out_valid) mm_f[sh0_out_tag] <= MW'(sh0_out_q);
                    if (cnt == N && pend == 0) begin
                        me_res <= ec_r + EW'(s1b_r);
                        cnt <= 0; pend <= 0;
                        if (BIAS || !R6) st <= S_DONE;
                        else begin
                            flmin_r <= 11'sd1023;
                            st <= S_R1;
                        end
                    end
                end

                // ============================================================ v_store_r6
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
                        cnt <= 0; pend <= 0; st <= S_R2;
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
