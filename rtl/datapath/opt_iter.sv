`timescale 1ns/1ps

// opt_serial: one block's whole optimizer pass, time-multiplexed over one shared arithmetic path.
//
// This block reproduces the SHIPPED optimizer chain (m_ema, v_ema, adam_delta, step_at, store_project,
// inject, bfp_round, v_store_r6) with one element of the sixteen handled at a time. The reference is the
// gate-proven `optim_loop`, whose vectors `vec_optim_loop.txt` are the fixture of tb_opt_serial.
//
// THE TWO EXPENSIVE OPERATORS ARE SHARED AND SEQUENTIAL:
//   * one 64-bit shift/bit-length combinational unit, selected by the current state;
//   * one 64-by-64 multiply, computed low-64 by a 64-cycle shift-add loop.
// The arithmetic order and every clip match the parallel `optim_loop` line for line.

module opt_iter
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

    localparam logic signed [EW-1:0] NEG_E = -11'sd512;
    localparam logic signed [EW-1:0] E2_MIN = -11'sd96;
    localparam logic signed [EW-1:0] E2_MAX =  11'sd80;
    localparam int unsigned MBITS = BIAS ? 40 : 16;
    localparam logic [62:0] SQRT2_Q62 = 63'h5a827999fcef3242;
    localparam logic signed [63:0] V_ONE = 64'sd1099511627776; // 2^40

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

    function automatic logic signed [47:0] sat_sub48(input logic signed [47:0] a, input logic signed [47:0] b);
        logic signed [48:0] t;
        t = $signed({a[47], a}) - $signed({b[47], b});
        if (t > 49'sd140737488355327)       sat_sub48 = 48'sh7fff_ffff_ffff;
        else if (t < -49'sd140737488355328) sat_sub48 = 48'sh8000_0000_0000;
        else                                sat_sub48 = t[47:0];
    endfunction

    function automatic logic signed [47:0] clamp49(input logic signed [48:0] t);
        if (t > 49'sd140737488355327)       clamp49 = 48'sh7fff_ffff_ffff;
        else if (t < -49'sd140737488355328) clamp49 = 48'sh8000_0000_0000;
        else                                clamp49 = t[47:0];
    endfunction

    function automatic logic signed [63:0] sx48(input logic [47:0] v);
        sx48 = {{16{v[47]}}, v};
    endfunction
    function automatic logic signed [63:0] mul65470(input logic [63:0] x);
        mul65470 = $signed((x << 16) - (x << 6) - (x << 1));
    endfunction
    function automatic logic signed [63:0] mul66(input logic signed [63:0] x);
        logic [63:0] u;
        u = $unsigned(x);
        mul66 = $signed((u << 6) + (u << 1));
    endfunction
    function automatic logic signed [63:0] sr24(input logic signed [63:0] v);
        logic signed [63:0] mag;
        mag = (v < 0) ? -v : v;
        mag = (mag + 64'sd8388608) >>> 24;
        sr24 = (v < 0) ? -mag : mag;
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

    typedef enum logic [7:0] {
        S_IDLE,
        S_M_INIT, S_M_P1A, S_M_P1B, S_M_P1C, S_M_P1BL1, S_M_P1BL1W, S_M_P1BL2, S_M_P1BL2W,
        S_M_EC, S_M_S1, S_M_P2A, S_M_P2B, S_M_P2C, S_M_P2SH1, S_M_P2SH1W, S_M_P2SH2, S_M_P2SH2W,
        S_V_A, S_V_BLAG, S_V_BLAGW, S_V_SG, S_V_GN, S_V_GNW, S_V_T1, S_V_T2A, S_V_T2B,
        S_V_BLT1, S_V_BLT1W, S_V_BLT2, S_V_BLT2W, S_V_BLT2X, S_V_SEL, S_V_SH1, S_V_SH1W, S_V_SH2, S_V_SH2W,
        S_V_BLS, S_V_BLSW, S_V_NORM, S_V_NORMW,
        S_A_INIT, S_A_BLS, S_A_BLSW, S_A_LOGW, S_A_LOGD, S_A_SHMN, S_A_SHMW, S_A_SHRM, S_A_SHRMW,
        S_VPH_L24, S_VPH_YH, S_VPH_IOCT, S_VPH_KK, S_VPH_ROM, S_VPH_DIFF, S_VPH_MUL, S_VPH_PRODW, S_VPH_INTERP, S_VPH_SHIFT, S_VPH_DONE,
        S_A_MUL1, S_A_MUL2, S_A_MUL2D, S_A_MUL2E, S_A_P2SH, S_A_P2SHW, S_A_P2DW, S_A_P2DWW,
        S_SP_INIT, S_SP_DECSH, S_SP_DECSHW, S_SP_DECTGT, S_SP_DECTGT2, S_SP_DECTGT3, S_SP_AMAX, S_SP_AMAX2, S_SP_ENCGO, S_SP_ENCW,
        S_SP_NEWSH, S_SP_NEWSHW, S_SP_NEWTGT, S_SP_NEWTGT2, S_SP_NEWTGT3,
        S_INJ_INIT, S_INJ_PL, S_INJ_PLW, S_INJ_BND, S_INJ_BND2, S_INJ_BND3, S_INJ_BLE, S_INJ_BLEW, S_INJ_EN, S_INJ_ENW,
        S_INJ_LOGW, S_INJ_LOGD, S_INJ_MUL1, S_INJ_SH24, S_INJ_SH24W, S_INJ_MUL2,
        S_INJ_TOP2, S_INJ_TOPS, S_INJ_TOPSW, S_INJ_TOPP, S_INJ_TOPPW,
        S_INJ_EC2, S_INJ_SH1, S_INJ_SH1W, S_INJ_SH2, S_INJ_SH2W,
        S_B_INIT, S_B_BLA, S_B_BLA2, S_B_BLAMAX, S_B_BLAMAXW, S_B_Q0, S_B_Q0W, S_B_S1B, S_B_Q1, S_B_Q1W,
        S_R_INIT, S_R_BLVM, S_R_BLVMW, S_R_SHTH, S_R_L, S_R_MIN, S_R_OUT_SH, S_R_OUT_SHW, S_R_OUT, S_R_OUTW, S_R_OUTW2, S_R_OUTW3,
        S_LG_INIT, S_LG_RUN,
        S_BLWAIT, S_SHWAIT, S_ROT, S_MULW, S_DONE
    } st_e;
    st_e st, ret_st;

    // ---------------------------------------------------------------- working storage
    // Indexed working arrays live in distributed RAM with one access at address `ei` per clock.
    // TGT and WC are register banks because the shared encoder reads all sixteen targets at once.
    logic        [3:0]    wc_w [0:N-1];
    logic signed [47:0]   TGT_w[0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   t1_w [0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   t2_w [0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   S_w  [0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   W_w  [0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   E_w  [0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   P2_w [0:N-1];
    (* ram_style = "distributed" *) logic signed [EW-1:0] e2a_w[0:N-1];
    (* ram_style = "distributed" *) logic signed [EW-1:0] e2p_w[0:N-1];
    (* ram_style = "distributed" *) logic                 livea_w[0:N-1];
    (* ram_style = "distributed" *) logic signed [63:0]   dw_f [0:N-1];
    (* ram_style = "distributed" *) logic        [VW-1:0] vm_w [0:N-1];
    (* ram_style = "distributed" *) logic signed [EW-1:0] ve_w [0:N-1];
    (* ram_style = "distributed" *) logic        [6:0]    r_bl [0:N-1];

    logic signed [EW-1:0] me_res, me_r;
    logic signed [EW-1:0] ws_r, ws_new_r;
    logic signed [PW-1:0] P_r;
    logic [PW-1:0]        pg_r;
    logic signed [AW-1:0] ct_r, at_r;
    logic                 enc_clip_r;

    logic [3:0] ei;
    logic [6:0] bl1_r, bl2_r;
    logic [6:0] k1_r, sn_r;
    logic signed [EW-1:0] topmax_r, ebmax_r, ec_r, ec2_r, e2p_r;
    logic signed [EW-1:0] e2c_r, e2r_r;
    logic signed [8:0]  s1_r, s2_r, shstep_r;
    logic signed [63:0] t1_r, t2_r, tmp_r, sum_r, a_r, gn_r;
    logic signed [63:0] mn2_r, rm_r, rm2_r, comb_r, sd_r, sq_r, en_r;
    logic signed [EW-1:0] re_r, re_use_r, e1_r, e2e_r, e1v_r, e2v_r;
    logic signed [EW-1:0] ecv_r, eh_r, el_r, flmin_r, cap_r;
    logic                 hi_r, zero_r, live_r, hot_r, over_r, vph_sign;
    logic signed [63:0]   th_r, tl_r;
    logic [47:0]          amax48_r;
    logic signed [47:0]   dec48_r;
    logic signed [48:0]   diff49_r;
    logic [63:0]          amax64_r, abs64_r;
    logic signed [63:0]   bnd_r, nbnd_r, e_in_r;
    logic                 gt_r, lt_r;
    logic signed [EW-1:0] tp1_r, tp2_r;
    logic [47:0]          tgtmag_r;
    logic [63:0]          vm_cur_r, thr_r;
    logic signed [EW-1:0] ve_cur_r;
    logic signed [EW-1:0] fl_r;
    logic                 ge_r;
    logic [6:0]           s0_r, s1b_r;
    logic [4:0]           hot_cnt, inj_cnt;
    logic [5:0]           clip_cnt;
    logic [3:0]           waitc;
    logic signed [AW-1:0] ct2_r;

    // ---------------------------------------------------------------- limb multiplier
    logic [63:0] mul_mcand, mul_mplier;
    logic signed [63:0] mul_p;
    logic mul_start_q, mul_busy, mul_done, mul_launched;
    opt_mul16 u_mul (
        .clk(clk), .clr(clr), .start(mul_start_q),
        .a($signed(mul_mcand)), .b($signed(mul_mplier)), .p(mul_p),
        .busy(mul_busy), .done(mul_done));
    assign mul_start_q = (st == S_MULW) && !mul_launched;

    // ---------------------------------------------------------------- sequential shift
    logic signed [63:0] sh_v, sh_q;
    logic signed [8:0]  sh_s;
    logic [1:0]         sh_mode;
    logic               sh_start_q, sh_busy, sh_done;
    opt_shift_fast u_sh (
        .clk(clk), .clr(clr), .start(sh_start_q), .mode(sh_mode), .v(sh_v), .s(sh_s),
        .q(sh_q), .busy(sh_busy), .done(sh_done));

    logic signed [63:0] v_sum_now;
    assign v_sum_now = tmp_r + ((zero_r || tl_r == 64'sd0) ? 64'sd0 : sh_q);

    logic signed [63:0] bl_x;
    logic [6:0]         bl_c;
    always_comb begin
        bl_x = 64'sd0;
        case (st)
            S_M_P1C:   bl_x = t1_r;
            S_M_P1BL2: bl_x = t2_r;
            S_V_A:     bl_x = sxGW(g[ei]);
            S_V_T2A:   bl_x = t1_r;
            S_V_BLT2:  bl_x = t2_r;
            S_V_SH2W:  bl_x = v_sum_now;
            S_A_BLS:   bl_x = S_w[ei];
            S_INJ_PL:  bl_x = (E_w[ei] > bnd_r) ? bnd_r :
                              ((E_w[ei] < nbnd_r) ? nbnd_r : E_w[ei]);
            S_INJ_TOP2: bl_x = S_w[ei];
            S_INJ_TOPP: bl_x = P2_w[ei];
            S_B_BLAMAX: bl_x = $signed(amax64_r);
            S_R_BLVM:   bl_x = $signed({24'd0, vm_w[ei]});
            default:    bl_x = 64'sd0;
        endcase
        bl_c = bl64f(bl_x);
    end

    // ---------------------------------------------------------------- shared combinational blocks
    logic [63:0]        lg_x;
    logic [31:0]        lg_y;
    (* ram_style = "distributed" *) logic [31:0] lg_mem [0:N-1];
    logic [4:0]         lg_idx_q;
    logic [7:0]         lg_pv;
    logic [3:0]         lg_pi[0:7];
    log2_q24 u_log (.clk(clk), .x(lg_x), .y(lg_y));

    logic signed [8:0] dec_sh_w, dec_sh_new;
    logic [6:0]        dec_n_old, dec_n_new;
    always_comb begin
        dec_sh_w = 9'(ws_r >> 2) + 9'sd34 - 9'(P_r);
        dec_sh_new = 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
        dec_n_old = 7'((4 + ws_r[1:0]) * mag4(wc_w[ei][2:0]));
        dec_n_new = 7'((4 + ws_new_r[1:0]) * mag4(wc_w[ei][2:0]));
    end

    logic signed [EW-1:0] pg_v;
    always_comb pg_v = $signed({{(EW-PW){1'b0}}, pg_r});

    // ---------------------------------------------------------------- pipelined log/exp for v_pow_half
    logic        vph_inj;
    logic signed [39:0] L24_r, yh_r, ioct_r, frac_r, ioct_c;
    logic [31:0] exp_k_c;
    logic [15:0] e_whole_r;
    logic [7:0]  e_hi_r, e_w_r;
    logic [30:0] rom0, rom1, et0_r, et1_r, et0_r2, vph_mant_r, interp_r;
    logic signed [32:0] diff_r, interp_s;
    logic signed [41:0] prod_r;
    logic [7:0] w_r;
    exp2_rom u_rom0 (.i({1'b0, e_hi_r}),       .q(rom0));
    exp2_rom u_rom1 (.i({1'b0, e_hi_r} + 9'd1), .q(rom1));
    always_comb begin
        ioct_c = $signed(yh_r >>> 24);
        exp_k_c = 32'((40'd1 << 24) - frac_r) >> 8;
        interp_s = prod_r >>> 8;
    end

    // ---------------------------------------------------------------- enc_block (weights only)
    logic                    enc_start_w, enc_done_w, enc_clip_w, enc_nan_w, enc_take_w;
    payload_t                enc_p_w[N];
    scale_t                  enc_scale_w;
    logic signed [ACC_W-1:0] enc_v_w[N];
    logic                    enc_vs_w[N];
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
            .amax($signed(48'(amax48_r))), .amax_ok(1'b1), .amax_take(enc_take_w),
            .p(enc_p_w), .scale(enc_scale_w), .clip(enc_clip_w), .nan(enc_nan_w),
            .done(enc_done_w), .draw_dbg());
    end else begin : g_noenc
        assign enc_done_w  = 1'b0;
        assign enc_clip_w  = 1'b0;
        assign enc_nan_w   = 1'b0;
        assign enc_take_w  = 1'b0;
        assign enc_scale_w = '0;
        for (genvar gi = 0; gi < N; gi++) assign enc_p_w[gi] = '0;
    end endgenerate
    assign enc_start_w = (!BIAS) && (st == S_SP_ENCGO);

    // ---------------------------------------------------------------- log2 input
    always_comb lg_x = (vm_w[lg_idx_q[3:0]] == '0) ? 64'd1 : 64'(vm_w[lg_idx_q[3:0]]);

    // ---------------------------------------------------------------- sequential body
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            done <= 1'b0;
            me_res <= '0; me_r <= '0; ws_r <= '0; ws_new_r <= '0;
            hot_cnt <= '0; clip_cnt <= '0; inj_cnt <= '0; enc_clip_r <= 1'b0;
            ei <= '0; ret_st <= S_IDLE; waitc <= '0; vph_sign <= 1'b0;
            topmax_r <= NEG_E; ebmax_r <= NEG_E; ec_r <= '0; ec2_r <= '0;
            dec48_r <= '0; diff49_r <= '0; tgtmag_r <= '0; abs64_r <= '0; bnd_r <= '0; e_in_r <= '0;
            vm_cur_r <= '0; thr_r <= '0; ve_cur_r <= '0; fl_r <= '0; ge_r <= 1'b0;
            nbnd_r <= '0; gt_r <= 1'b0; lt_r <= 1'b0; tp1_r <= NEG_E; tp2_r <= NEG_E;
            mul_mcand <= '0; mul_mplier <= '0; mul_launched <= 1'b0;
            sh_start_q <= 1'b0; sh_v <= '0; sh_s <= '0; sh_mode <= 2'd0;
            vph_inj <= 1'b0;
            L24_r <= '0; yh_r <= '0; ioct_r <= '0; frac_r <= '0;
            e_whole_r <= '0; e_hi_r <= '0; e_w_r <= '0;
            et0_r <= '0; et1_r <= '0; et0_r2 <= '0; vph_mant_r <= '0; interp_r <= '0;
            diff_r <= '0; prod_r <= '0; w_r <= '0;
            for (int i = 0; i < N; i++) begin
                wc_w[i] <= '0; TGT_w[i] <= '0;
                mm_o[i] <= '0; vm_o[i] <= '0; ve_o[i] <= '0; dw_o[i] <= '0; err_o[i] <= '0;
            end
            P_r <= '0; pg_r <= '0; ct_r <= '0; at_r <= '0;
        end else begin
            done <= 1'b0;
            sh_start_q <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        P_r <= P; pg_r <= pg; ct_r <= ct; at_r <= at; me_r <= me; ws_r <= WW'(ws);
                        for (int i = 0; i < N; i++) begin
                            wc_w[i] <= wc[i];
                            err_o[i] <= '0;
                        end
                        hot_cnt <= '0; clip_cnt <= '0; inj_cnt <= '0; enc_clip_r <= 1'b0;
                        st <= S_M_INIT;
                    end
                end

                // ================================================================ m_ema
                S_M_INIT: begin
                    e1_r <= $signed(me_r) - 11'sd16;
                    e2e_r <= pg_v - 11'sd68 - 11'sd16;
                    topmax_r <= NEG_E;
                    ei <= '0;
                    st <= S_M_P1A;
                end
                S_M_P1A: begin
                    mul_mcand <= $unsigned(sxMW(mm[ei]));
                    mul_mplier <= 64'd58982;
                    ret_st <= S_M_P1B;
                    st <= S_MULW;
                end
                S_M_P1B: begin
                    t1_r <= mul_p;
                    t1_w[ei] <= mul_p;
                    mul_mcand <= $unsigned(sxGW(g[ei]));
                    mul_mplier <= 64'd6554;
                    ret_st <= S_M_P1C;
                    st <= S_MULW;
                end
                S_M_P1C: begin
                    t2_r <= mul_p;
                    t2_w[ei] <= mul_p;
                    bl1_r <= bl_c;
                    st <= S_M_P1BL2;
                end
                S_M_P1BL2: begin
                    bl2_r <= bl_c;
                    begin
                        logic signed [EW-1:0] tv1, tv2, topn;
                        tv1 = (t1_r == 64'sd0) ? NEG_E : (e1_r + EW'(bl1_r));
                        tv2 = (t2_r == 64'sd0) ? NEG_E : (e2e_r + EW'(bl_c));
                        topn = topmax_r;
                        if (tv1 > topn) topn = tv1;
                        if (tv2 > topn) topn = tv2;
                        topmax_r <= topn;
                    end
                    if (ei == 4'(N-1)) st <= S_M_EC;
                    else begin ei <= ei + 4'd1; st <= S_M_P1A; end
                end
                S_M_EC: begin
                    ec_r <= (topmax_r == NEG_E) ? '0 : (topmax_r - EW'(60));
                    st <= S_M_S1;
                end
                S_M_S1: begin
                    s1_r <= 9'(clipv(e1_r - ec_r));
                    s2_r <= 9'(clipv(e2e_r - ec_r));
                    ei <= '0;
                    st <= S_M_P2A;
                end
                S_M_P2A: begin
                    t1_r <= t1_w[ei];
                    t2_r <= t2_w[ei];
                    sh_v <= t1_w[ei]; sh_s <= s1_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_M_P2SH1W; st <= S_SHWAIT;
                end
                S_M_P2SH1W: begin
                    tmp_r <= (t1_r == 64'sd0) ? 64'sd0 : sh_q;
                    sh_v <= t2_r; sh_s <= s2_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_M_P2SH2W; st <= S_SHWAIT;
                end
                S_M_P2SH2W: begin
                    S_w[ei] <= tmp_r + ((t2_r == 64'sd0) ? 64'sd0 : sh_q);
                    if (ei == 4'(N-1)) begin ei <= '0; st <= S_V_A; end
                    else begin ei <= ei + 4'd1; st <= S_M_P2A; end
                end

                // ================================================================ v_ema
                S_V_A: begin
                    logic signed [63:0] ag;
                    logic [6:0] bl2n;
                    ag = (g[ei] < 0) ? -sxGW(g[ei]) : sxGW(g[ei]);
                    bl2n = (bl_c > 7'd23) ? (bl_c - 7'd23) : 7'd0;
                    a_r <= ag;
                    bl1_r <= bl_c;
                    bl2_r <= bl2n;
                    sh_v <= ag; sh_s <= -9'(signed'(bl2n)); sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_V_GNW; st <= S_SHWAIT;
                end
                S_V_GNW: begin
                    gn_r <= sh_q;
                    t1_r <= mul65470(64'($unsigned(vm_i[ei])));
                    mul_mcand <= $unsigned(sh_q);
                    mul_mplier <= $unsigned(sh_q);
                    ret_st <= S_V_T2A;
                    st <= S_MULW;
                end
                S_V_T2A: begin
                    t2_r <= mul66(mul_p);
                    e1v_r <= $signed(ve_i[ei]) - 11'sd16;
                    e2v_r <= EW'(2) * (pg_v - 11'sd68 + EW'(bl2_r)) - 11'sd16;
                    bl1_r <= bl_c;
                    st <= S_V_BLT2;
                end
                S_V_BLT2: begin
                    bl2_r <= bl_c;
                    tp1_r <= (t1_r == 0) ? NEG_E : (e1v_r + EW'(bl1_r));
                    tp2_r <= (t2_r == 0) ? NEG_E : (e2v_r + EW'(bl_c));
                    st <= S_V_BLT2X;
                end
                S_V_BLT2X: begin
                    logic signed [EW-1:0] topv, ecv, eh, el;
                    logic hiv, zerv;
                    topv = (tp1_r >= tp2_r) ? tp1_r : tp2_r;
                    zerv = (topv == NEG_E);
                    hiv = (tp1_r >= tp2_r);
                    ecv = zerv ? '0 : (topv - EW'(60));
                    if (hiv) begin
                        th_r <= t1_r; tl_r <= t2_r;
                        eh = (t1_r == 0) ? NEG_E : e1v_r;
                        el = e2v_r;
                    end else begin
                        th_r <= t2_r; tl_r <= t1_r;
                        eh = e2v_r;
                        el = (t1_r == 0) ? NEG_E : e1v_r;
                    end
                    ecv_r <= ecv; hi_r <= hiv; zero_r <= zerv; eh_r <= eh; el_r <= el;
                    s1_r <= 9'(clipv(eh - ecv));
                    s2_r <= 9'(clipv(el - ecv));
                    st <= S_V_SH1;
                end
                S_V_SH1: begin
                    sh_v <= th_r; sh_s <= s1_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_V_SH1W; st <= S_SHWAIT;
                end
                S_V_SH1W: begin
                    tmp_r <= (zero_r || th_r == 0) ? 64'sd0 : sh_q;
                    sh_v <= tl_r; sh_s <= s2_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_V_SH2W; st <= S_SHWAIT;
                end
                S_V_SH2W: begin
                    sum_r <= v_sum_now;
                    bl1_r <= bl_c;
                    sh_v <= v_sum_now; sh_s <= 9'sd40 - 9'(bl_c); sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_V_NORMW; st <= S_SHWAIT;
                end
                S_V_NORMW: begin
                    if (sum_r == 64'sd0) begin
                        vm_w[ei] <= '0; ve_w[ei] <= '0;
                        vm_o[ei] <= '0; ve_o[ei] <= '0;
                    end else begin
                        logic carry;
                        logic [63:0] vmo;
                        carry = (sh_q >= V_ONE);
                        vmo = carry ? (64'($unsigned(sh_q)) >> 1) : $unsigned(sh_q);
                        vm_w[ei] <= VW'(vmo);
                        ve_w[ei] <= ecv_r + EW'(bl1_r) - EW'(40) + EW'(carry);
                        vm_o[ei] <= VW'(vmo);
                        ve_o[ei] <= ecv_r + EW'(bl1_r) - EW'(40) + EW'(carry);
                    end
                    if (ei == 4'(N-1)) st <= S_LG_INIT;
                    else begin ei <= ei + 4'd1; st <= S_V_A; end
                end
                S_LG_INIT: begin
                    lg_idx_q <= 5'd0;
                    lg_pv <= 8'd0;
                    st <= S_LG_RUN;
                end
                S_LG_RUN: begin
                    for (int k = 7; k > 0; k--) begin
                        lg_pv[k] <= lg_pv[k-1];
                        lg_pi[k] <= lg_pi[k-1];
                    end
                    lg_pv[0] <= (lg_idx_q < 5'(N));
                    lg_pi[0] <= lg_idx_q[3:0];
                    if (lg_idx_q < 5'(N)) lg_idx_q <= lg_idx_q + 5'd1;
                    if (lg_pv[7]) lg_mem[lg_pi[7]] <= lg_y;
                    if ((lg_idx_q == 5'(N)) && (lg_pv == 8'd0)) st <= S_A_INIT;
                end

                // ================================================================ adam_delta
                S_A_INIT: begin
                    ebmax_r <= -11'sd512;
                    ei <= '0;
                    st <= S_A_BLS;
                end
                S_A_BLS: begin
                    logic lv, ht;
                    lv = (S_w[ei] != 0) && (vm_w[ei] != '0);
                    ht = lv && ((((-$signed(ve_w[ei])) - 11'sd39) >>> 1) >= 11'sd24);
                    live_r <= lv;
                    hot_r <= ht;
                    if (ht) hot_cnt <= hot_cnt + 5'd1;
                    k1_r <= (bl_c > 7'd32) ? (bl_c - 7'd32) : 7'd0;
                    vph_sign <= 1'b0; vph_inj <= 1'b0;
                    st <= S_VPH_L24;
                end
                S_VPH_L24: begin
                    logic signed [39:0] l24v, yhv, iocv, fracv;
                    logic [31:0] expkv;
                    l24v = $signed(40'(lg_mem[ei])) + $signed(40'(ve_w[ei]) <<< 24);
                    yhv = vph_sign ? $signed(l24v >>> 1) : $signed((-l24v) >>> 1);
                    iocv = $signed(yhv >>> 24);
                    fracv = $signed(yhv - $signed(iocv <<< 24));
                    expkv = 32'((40'd1 << 24) - fracv) >> 8;
                    L24_r <= l24v;
                    yh_r <= yhv;
                    ioct_r <= iocv;
                    frac_r <= fracv;
                    e_whole_r <= expkv[31:16];
                    e_hi_r <= expkv[15:8];
                    e_w_r <= expkv[7:0];
                    re_r <= EW'(iocv) - 11'sd29;
                    st <= S_VPH_ROM;
                end
                S_VPH_ROM: begin
                    et0_r <= rom0;
                    et1_r <= rom1;
                    w_r <= e_w_r;
                    diff_r <= $signed({1'b0, rom1}) - $signed({1'b0, rom0});
                    st <= S_VPH_MUL;
                end
                S_VPH_MUL: begin
                    mul_mcand <= {{31{diff_r[32]}}, diff_r};
                    mul_mplier <= {56'd0, w_r};
                    ret_st <= S_VPH_SHIFT;
                    st <= S_MULW;
                end
                S_VPH_SHIFT: begin
                    logic [30:0] interp_v, mantv;
                    interp_v = et0_r + 31'($signed(mul_p) >>> 8);
                    mantv = (e_whole_r > 16'd32) ? 31'd0 : 31'({31'd0, interp_v} >> e_whole_r[5:0]);
                    vph_mant_r <= mantv;
                    if (vph_inj) begin
                        sq_r <= $signed({1'b0, mantv});
                        mul_mcand <= $unsigned(en_r);
                        mul_mplier <= 64'({1'b0, mantv});
                        ret_st <= S_INJ_SH24;
                        st <= S_MULW;
                    end else begin
                        rm_r <= $signed({1'b0, mantv});
                        ct2_r <= $signed({52'd0, ct_r[31:20]});
                        sh_v <= S_w[ei]; sh_s <= -9'(signed'(k1_r)); sh_mode <= 2'd0;
                        sh_start_q <= 1'b1; ret_st <= S_A_SHRM; st <= S_SHWAIT;
                    end
                end
                S_A_SHRM: begin
                    mn2_r <= sh_q;
                    rm2_r <= hot_r ? sr24(64'sd1073741824) : sr24(rm_r);
                    re_use_r <= hot_r ? (11'sd24 - 11'sd30) : re_r;
                    st <= S_A_MUL1;
                end
                S_A_MUL1: begin
                    mul_mcand <= $unsigned(mn2_r);
                    mul_mplier <= $unsigned(rm2_r);
                    ret_st <= S_A_MUL2;
                    st <= S_MULW;
                end
                S_A_MUL2: begin
                    comb_r <= mul_p;
                    mul_mcand <= $unsigned(mul_p);
                    mul_mplier <= $unsigned(ct2_r);
                    ret_st <= S_A_MUL2D;
                    st <= S_MULW;
                end
                S_A_MUL2D: begin
                    logic signed [EW-1:0] e2v, e2cl, ebn;
                    e2v = ec_r + EW'(k1_r) + re_use_r + EW'(4);
                    if (live_r && ((e2v < E2_MIN) || (e2v > E2_MAX))) clip_cnt <= clip_cnt + 6'd1;
                    e2cl = (e2v < E2_MIN) ? E2_MIN : ((e2v > E2_MAX) ? E2_MAX : e2v);
                    W_w[ei] <= mul_p;
                    e2a_w[ei] <= e2cl;
                    livea_w[ei] <= live_r;
                    e2c_r <= e2cl;
                    ebn = ebmax_r;
                    if (e2cl > ebn) ebn = e2cl;
                    ebmax_r <= ebn;
                    if (ei == 4'(N-1)) begin
                        shstep_r <= 9'(ebn) + 9'sd68 - 9'(P_r);
                        ei <= '0;
                        st <= S_A_P2SH;
                    end else begin
                        ei <= ei + 4'd1;
                        st <= S_A_BLS;
                    end
                end
                S_A_P2SH: begin
                    sh_v <= W_w[ei]; sh_s <= -(ebmax_r - e2a_w[ei]); sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_A_P2SHW; st <= S_SHWAIT;
                end
                S_A_P2SHW: begin
                    sd_r <= livea_w[ei] ? sh_q : 64'sd0;
                    sh_v <= livea_w[ei] ? sh_q : 64'sd0; sh_s <= shstep_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_A_P2DWW; st <= S_SHWAIT;
                end
                S_A_P2DWW: begin
                    dw_f[ei] <= sh_q; dw_o[ei] <= sh_q;
                    if (ei == 4'(N-1)) begin
                        if (BIAS) st <= S_B_INIT;
                        else begin ei <= '0; st <= S_SP_INIT; end
                    end else begin ei <= ei + 4'd1; st <= S_A_P2SH; end
                end

                // ================================================================ store_project (weight)
                S_SP_INIT: begin
                    ei <= '0;
                    amax48_r <= '0;
                    st <= S_SP_DECSH;
                end
                S_SP_DECSH: begin
                    sh_v <= 64'(dec_n_old); sh_s <= dec_sh_w; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_SP_DECTGT; st <= S_SHWAIT;
                end
                S_SP_DECTGT: begin
                    logic signed [47:0] dsel;
                    logic signed [48:0] t;
                    dsel = wc_w[ei][3] ? $signed(48'(-sh_q)) : $signed(48'(sh_q));
                    t = $signed({dsel[47], dsel}) - $signed({dw_f[ei][47], dw_f[ei][47:0]});
                    TGT_w[ei] <= clamp49(t);
                    st <= S_SP_AMAX;
                end
                S_SP_AMAX: begin
                    logic [47:0] mg;
                    mg = mag48w(TGT_w[ei]);
                    if (mg > amax48_r) amax48_r <= mg;
                    if (ei == 4'(N-1)) st <= S_SP_ENCGO;
                    else begin ei <= ei + 4'd1; st <= S_SP_DECSH; end
                end
                S_SP_ENCGO: begin
                    st <= S_SP_ENCW;
                end
                S_SP_ENCW: begin
                    if (enc_done_w) begin
                        for (int i = 0; i < N; i++) wc_w[i] <= enc_p_w[i];
                        ws_new_r <= enc_scale_w[WW-1:0];
                        enc_clip_r <= enc_clip_w;
                        ei <= '0;
                        st <= S_SP_NEWSH;
                    end
                end
                S_SP_NEWSH: begin
                    sh_v <= 64'(dec_n_new); sh_s <= dec_sh_new; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_SP_NEWTGT; st <= S_SHWAIT;
                end
                S_SP_NEWTGT: begin
                    logic signed [47:0] dsel, errv;
                    logic signed [48:0] t;
                    dsel = wc_w[ei][3] ? $signed(48'(-sh_q)) : $signed(48'(sh_q));
                    t = $signed({TGT_w[ei][47], TGT_w[ei]}) - $signed({dsel[47], dsel});
                    errv = clamp49(t);
                    E_w[ei] <= sx48(errv);
                    err_o[ei] <= sx48(errv);
                    if (ei == 4'(N-1)) begin
                        ei <= '0;
                        st <= S_INJ_INIT;
                    end else begin
                        ei <= ei + 4'd1;
                        st <= S_SP_NEWSH;
                    end
                end

                // ================================================================ inject (weight)
                S_INJ_INIT: begin
                    ei <= '0;
                    topmax_r <= NEG_E;
                    sh_v <= 64'(2 + ws_new_r[1:0]);
                    sh_s <= 9'(ws_new_r >> 2) + 9'sd34 - 9'(P_r);
                    sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_INJ_PLW; st <= S_SHWAIT;
                end
                S_INJ_PLW: begin
                    a_r <= sh_q;
                    bnd_r <= sh_q <<< 6;
                    nbnd_r <= -(sh_q <<< 6);
                    st <= S_INJ_PL;
                end
                S_INJ_PL: begin
                    logic signed [63:0] evc;
                    logic [6:0] snn;
                    evc = E_w[ei];
                    if (evc > bnd_r) begin
                        evc = bnd_r;
                        E_w[ei] <= bnd_r;
                        inj_cnt <= inj_cnt + 5'd1;
                    end else if (evc < nbnd_r) begin
                        evc = nbnd_r;
                        E_w[ei] <= nbnd_r;
                        inj_cnt <= inj_cnt + 5'd1;
                    end
                    snn = (bl_c > 7'd24) ? (bl_c - 7'd24) : 7'd0;
                    sn_r <= snn;
                    sh_v <= evc; sh_s <= -9'(signed'(snn)); sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_INJ_ENW; st <= S_SHWAIT;
                end
                S_INJ_ENW: begin
                    en_r <= {{38{sh_q[25]}}, sh_q[25:0]};
                    e2p_r <= EW'(P_r) - EW'(68) + EW'(sn_r) + EW'(4);
                    vph_sign <= 1'b1; vph_inj <= 1'b1;
                    st <= S_VPH_L24;
                end
                S_INJ_SH24: begin
                    logic signed [63:0] tv;
                    tv = sr24(mul_p);
                    tmp_r <= tv;
                    mul_mcand <= $unsigned(tv);
                    mul_mplier <= $unsigned(sx48(at_r[47:0]));
                    ret_st <= S_INJ_TOP2;
                    st <= S_MULW;
                end
                S_INJ_TOP2: begin
                    P2_w[ei] <= ((vm_w[ei] != '0) && (E_w[ei] != 64'sd0)) ? $signed(mul_p) : 64'sd0;
                    e2p_w[ei] <= e2p_r + re_r;
                    bl1_r <= bl_c;
                    st <= S_INJ_TOPP;
                end
                S_INJ_TOPP: begin
                    logic signed [EW-1:0] t1, t2, tm;
                    bl2_r <= bl_c;
                    t1 = (S_w[ei] == 0) ? NEG_E : (ec_r + EW'(bl1_r));
                    t2 = (P2_w[ei] == 0) ? NEG_E : (e2p_w[ei] + EW'(bl_c));
                    tm = topmax_r;
                    if (t1 > tm) tm = t1;
                    if (t2 > tm) tm = t2;
                    topmax_r <= tm;
                    if (ei == 4'(N-1)) begin
                        logic signed [EW-1:0] ec2n;
                        ec2n = (tm == NEG_E) ? '0 : (tm - EW'(60));
                        ec2_r <= ec2n;
                        ei <= '0;
                        sh_v <= S_w[0]; sh_s <= ec_r - ec2n; sh_mode <= 2'd0;
                        sh_start_q <= 1'b1; ret_st <= S_INJ_SH1W; st <= S_SHWAIT;
                    end else begin
                        ei <= ei + 4'd1;
                        st <= S_INJ_PL;
                    end
                end
                S_INJ_SH1W: begin
                    tmp_r <= (S_w[ei] == 0) ? 64'sd0 : sh_q;
                    sh_v <= P2_w[ei]; sh_s <= e2p_w[ei] - ec2_r; sh_mode <= 2'd0;
                    sh_start_q <= 1'b1; ret_st <= S_INJ_SH2W; st <= S_SHWAIT;
                end
                S_INJ_SH2W: begin
                    S_w[ei] <= tmp_r + ((P2_w[ei] == 0) ? 64'sd0 : sh_q);
                    if (ei == 4'(N-1)) begin
                        ec_r <= ec2_r;
                        ebmax_r <= NEG_E;
                        ei <= '0;
                        st <= S_B_INIT;
                    end else begin
                        ei <= ei + 4'd1;
                        sh_v <= S_w[4'(ei + 4'd1)]; sh_s <= ec_r - ec2_r; sh_mode <= 2'd0;
                        sh_start_q <= 1'b1; ret_st <= S_INJ_SH1W; st <= S_SHWAIT;
                    end
                end

                // ================================================================ bfp_round
                S_B_INIT: begin
                    amax64_r <= 64'd0;
                    ei <= '0;
                    st <= S_B_BLA;
                end
                S_B_BLA: begin
                    logic [63:0] av;
                    av = S_w[ei][63] ? (~$unsigned(S_w[ei]) + 64'd1) : $unsigned(S_w[ei]);
                    abs64_r <= av;
                    if (av > amax64_r) amax64_r <= av;
                    if (ei == 4'(N-1)) st <= S_B_BLAMAX;
                    else begin ei <= ei + 4'd1; st <= S_B_BLA; end
                end
                S_B_BLAMAX: begin
                    logic [6:0] s0n;
                    s0n = (bl_c > 7'(MBITS-1)) ? (bl_c - 7'(MBITS-1)) : 7'd0;
                    s0_r <= s0n;
                    over_r <= 1'b0;
                    ei <= '0;
                    sh_v <= S_w[0]; sh_s <= 9'(signed'(s0n)); sh_mode <= 2'd1;
                    sh_start_q <= 1'b1; ret_st <= S_B_Q0W; st <= S_SHWAIT;
                end
                S_B_Q0W: begin
                    logic [63:0] q0a, cap;
                    q0a = sh_q[63] ? (~$unsigned(sh_q) + 64'd1) : $unsigned(sh_q);
                    cap = (64'd1 << (MBITS-1)) - 64'd1;
                    if (q0a > cap) over_r <= 1'b1;
                    if (ei == 4'(N-1)) begin
                        st <= S_B_S1B;
                    end else begin
                        ei <= ei + 4'd1;
                        sh_v <= S_w[4'(ei + 4'd1)]; sh_s <= 9'(signed'(s0_r)); sh_mode <= 2'd1;
                        sh_start_q <= 1'b1; ret_st <= S_B_Q0W; st <= S_SHWAIT;
                    end
                end
                S_B_S1B: begin
                    logic [6:0] s1n;
                    s1n = s0_r + (over_r ? 7'd1 : 7'd0);
                    s1b_r <= s1n;
                    ei <= '0;
                    sh_v <= S_w[0]; sh_s <= 9'(signed'(s1n)); sh_mode <= 2'd1;
                    sh_start_q <= 1'b1; ret_st <= S_B_Q1W; st <= S_SHWAIT;
                end
                S_B_Q1W: begin
                    mm_o[ei] <= MW'(sh_q);
                    if (ei == 4'(N-1)) begin
                        me_res <= ec_r + EW'(s1b_r);
                        if (BIAS || !R6) begin
                            st <= S_DONE;
                        end else begin
                            ei <= '0;
                            st <= S_R_INIT;
                        end
                    end else begin
                        ei <= ei + 4'd1;
                        sh_v <= S_w[4'(ei + 4'd1)]; sh_s <= 9'(signed'(s1b_r)); sh_mode <= 2'd1;
                        sh_start_q <= 1'b1; ret_st <= S_B_Q1W; st <= S_SHWAIT;
                    end
                end

                // ================================================================ v_store_r6
                S_R_INIT: begin
                    flmin_r <= 11'sd1023;
                    ei <= '0;
                    st <= S_R_BLVM;
                end
                S_R_BLVM: begin
                    logic signed [EW-1:0] fl;
                    r_bl[ei] <= bl_c;
                    if (vm_w[ei] == '0) begin
                        if (11'sd1023 < flmin_r) flmin_r <= 11'sd1023;
                    end else begin
                        fl = $signed(ve_w[ei]) + EW'(bl_c - 7'd1);
                        if (fl < flmin_r) flmin_r <= fl;
                    end
                    if (ei == 4'(N-1)) st <= S_R_MIN;
                    else begin ei <= ei + 4'd1; st <= S_R_BLVM; end
                end
                S_R_MIN: begin
                    logic signed [EW-1:0] twoe;
                    logic signed [8:0] sst0;
                    twoe = -($signed(flmin_r) >>> 1) - ($signed(flmin_r) >>> 1);
                    cap_r <= EW'(62) - twoe;
                    sst0 = (r_bl[0] > 7'd0) ? (9'sd62 - 9'(r_bl[0] - 7'd1)) : 9'sd62;
                    ei <= '0;
                    bl1_r <= r_bl[0];
                    shstep_r <= sst0;
                    sh_v <= $signed(64'(SQRT2_Q62)); sh_s <= sst0; sh_mode <= 2'd2;
                    sh_start_q <= 1'b1; ret_st <= S_R_OUTW; st <= S_SHWAIT;
                end
                S_R_OUTW: begin
                    logic signed [EW-1:0] flv;
                    logic gv;
                    flv = $signed(ve_w[ei]) + EW'(bl1_r - 7'd1);
                    gv = ($unsigned(vm_w[ei]) > $unsigned(sh_q));
                    vm_cur_r <= vm_w[ei];
                    ve_cur_r <= ve_w[ei];
                    thr_r <= sh_q;
                    fl_r <= flv;
                    ge_r <= gv;
                    if (vm_w[ei] == 64'd0) begin
                        vm_o[ei] <= '0; ve_o[ei] <= '0;
                    end else begin
                        logic signed [EW-1:0] Lv, Lq;
                        Lv = flv + EW'(gv);
                        Lq = (Lv < cap_r) ? Lv : cap_r;
                        vm_o[ei] <= VW'(1) << (VW - 1);
                        ve_o[ei] <= Lq - EW'(VW - 1);
                    end
                    if (ei == 4'(N-1)) begin
                        st <= S_DONE;
                    end else begin
                        logic signed [8:0] sstn;
                        sstn = (r_bl[4'(ei + 4'd1)] > 7'd0) ?
                               (9'sd62 - 9'(r_bl[4'(ei + 4'd1)] - 7'd1)) : 9'sd62;
                        ei <= ei + 4'd1;
                        bl1_r <= r_bl[4'(ei + 4'd1)];
                        shstep_r <= sstn;
                        sh_v <= $signed(64'(SQRT2_Q62)); sh_s <= sstn; sh_mode <= 2'd2;
                        sh_start_q <= 1'b1; ret_st <= S_R_OUTW; st <= S_SHWAIT;
                    end
                end

                // ================================================================ advance element index
                S_ROT: begin
                    st <= ret_st;
                end


                // ================================================================ shared shift wait
                S_SHWAIT: begin
                    if (sh_done) st <= ret_st;
                end

                // ================================================================ shared multiplier
                S_MULW: begin
                    if (mul_done) begin
                        mul_launched <= 1'b0;
                        st <= ret_st;
                    end else if (!mul_launched) begin
                        mul_launched <= 1'b1;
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
    assign ws_o = BIAS ? ws_r : ws_new_r;
    assign hot_o = hot_cnt;
    assign clip_o = clip_cnt;
    assign inj_o = inj_cnt;
    assign enc_clip_o = enc_clip_r;
    generate
        for (genvar gi = 0; gi < N; gi++) begin : g_out
            assign wc_o[gi] = wc_w[gi];
        end
    endgenerate

endmodule
