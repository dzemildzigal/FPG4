`timescale 1ns/1ps

// softmax_compact: one 16-class masked softmax row, bit-exact with the aux microcode row unit.
//
// The row is a hardwired sequencer around one shared 64-bit one-bit shifter, one shared radix-2
// shift-add multiplier and a radix-16 restoring divider. Logits and exponentials share one 16 x 48
// block RAM; probabilities and gradients share one 16 x 64 result block RAM whose half is selected
// by sm_ridx[4]. The host register map matches the softmax half of aux_engine (0x37C..0x3A4).
//
// Arithmetic follows python/fixp_softmax.py and the aux microcode exactly:
//   shift_rn on the logits with saturation count, max over valid classes, exp2_neg via the
//   shared aux_tables ROM, one log2 per row sum and target exponential, and floor division
//   p = (e << 30) / sum via a 16-bit-per-step restoring divider over the low 32 quotient bits.
module softmax_compact #(
    parameter int unsigned Q = 30
)(
    input  logic        clk,
    input  logic        clr,
    input  logic        tw_we,
    input  logic [11:0] aw_addr,
    input  logic [31:0] w_data,
    input  logic [11:0] ar_addr,
    output logic [31:0] aux_rdata,
    output logic        aux_sel
);

    localparam int N = 16;

    // ------------------------------------------------------------------ host registers
    logic [15:0] mask_q;
    logic signed [7:0] shift_q;
    logic [7:0] frac_q, target_q;
    logic [4:0] bshift_q;
    logic [3:0] sm_widx_q;
    logic [4:0] sm_ridx_q;
    logic [31:0] sm_lo_q;
    logic go_q;

    // 16 x 48 logits; after the exponential pass the same words hold the Q30 exponentials.
    // A simple dual-port BRAM holds the vector: the engine reads port A and the host or the
    // engine writes port B. A second BRAM holds the 16 result words {dz, p}.
    logic signed [47:0] z_mem [0:15];
    logic signed [47:0] z_rdata;
    logic [3:0] z_rd_addr, z_waddr;
    logic z_we;
    logic signed [47:0] z_wdata;
    logic [63:0] res_mem [0:15];
    logic [63:0] res_rdata;
    logic res_we;
    logic [3:0] res_waddr;
    logic [63:0] res_wdata;

    always_ff @(posedge clk) begin
        z_rdata <= z_mem[z_rd_addr];
    end
    always_ff @(posedge clk) begin
        if (z_we) z_mem[z_waddr] <= z_wdata;
    end
    always_ff @(posedge clk) begin
        if (res_we) res_mem[res_waddr] <= res_wdata;
    end
    always_ff @(posedge clk) begin
        res_rdata <= res_mem[sm_ridx_q[3:0]];
    end

    // ------------------------------------------------------------------ row state
    logic busy_q, done_q, dead_q, tiny_q;
    logic [4:0] satcnt_q;
    logic [31:0] loss_q;
    logic [3:0] idx_q;
    logic signed [47:0] max_q, shres_q, cur_q;
    logic shsat_q;
    logic [63:0] r_q;
    logic [47:0] lim_q;
    logic [5:0] su_q, n_q;

    logic [34:0] ssum_q;
    logic [30:0] etgt_q, e_final_q;
    logic [22:0] k_q;
    logic signed [48:0] mul_a_q;
    logic [63:0] mul_mc_q, mul_acc_q;
    logic [23:0] mul_b_q, mul_mp_q;
    logic [31:0] exp_t0_q;
    logic [34:0] log_x_q;
    logic [31:0] ls_q;
    logic [24:0] log_lo_q;
    logic [7:0] log_idx_q, log_w_q;
    logic log_is_ef_q;

    logic [31:0] pval_c;
    logic signed [31:0] dz_base_c;
    logic [31:0] log_res_q;
    logic [5:0] log_b_c, log_b_q;
    logic [63:0] sh_acc_q;
    logic [5:0] sh_cnt_q;
    logic sh_left_q, sh_fill_q;
    logic [63:0] sh_step_c;
    logic [63:0] exp_r_shift, log_r_shift, loss_shift;
    logic [34:0] div_r_q;
    logic [31:0] div_q_q;
    logic [4:0] div_cnt_q;

    // ------------------------------------------------------------------ state machine
    typedef enum logic [5:0] {
        S_IDLE,
        S_SH_RD, S_SH_DEC, S_SH_LIM, S_SH_LIM_DONE, S_SH_CMP,
        S_SH_HALF, S_SH_HALF_DONE, S_SH_RSH, S_SH_RSH_DONE, S_SH_WR,
        S_EXP_INIT, S_EXP_RD, S_EXP_DEC, S_EXP_D, S_MUL_START, S_MUL_LOOP,
        S_EXP_K, S_EXP_K_DONE, S_EXP_HI, S_EXP_HI_W, S_EXP_LO_W,
        S_EXP_R, S_EXP_SH, S_EXP_SH_DONE, S_EXP_FIN,
        S_LOSS_PREP, S_LOG_M, S_LOG_M2, S_LOG_M_DONE,
        S_LOG_T0, S_LOG_T0W, S_LOG_T1W, S_LOG_R, S_LOG_R1, S_LOG_R2,
        S_LOSS_SH,
        S_DZ_INIT, S_DZ_RD, S_DZ_DEC, S_DIV_STEP, S_DZ_CALC, S_DZ_WR, S_DZ_NEXT,
        S_SHIFT, S_FINISH
    } st_e;
    st_e st, mul_ret_q, sh_ret_q;

    // ------------------------------------------------------------------ shared one-bit shifter
    // One 64-bit shifter advances one bit per clock. A left shift moves zero into the low bit;
    // a right shift moves sh_fill_q into the high bit. The engine is shared by every variable
    // shift and returns to sh_ret_q after sh_cnt_q steps.
    always_comb begin
        if (sh_left_q)      sh_step_c = {sh_acc_q[62:0], 1'b0};
        else if (sh_fill_q) sh_step_c = {sh_acc_q[63], sh_acc_q[63:1]};
        else                sh_step_c = {1'b0, sh_acc_q[63:1]};
    end

    // Fixed eight-bit and 24-bit shifts are wiring.
    assign exp_r_shift = {{8{mul_acc_q[63]}}, mul_acc_q[63:8]};
    assign log_r_shift = {{8{mul_acc_q[63]}}, mul_acc_q[63:8]};
    assign loss_shift  = {24'd0, mul_acc_q[63:24]};

    // ------------------------------------------------------------------ shared multiplier addend
    logic [63:0] mul_addend;
    always_comb begin
        mul_addend = mul_mp_q[0] ? mul_mc_q : 64'd0;
    end

    // ------------------------------------------------------------------ shared r adder operand
    // SH_HALF adds the rounding half to the logit magnitude; EXP_R adds the interpolated residual
    // to the table value. Both write r_q and share one 64-bit adder.
    logic [63:0] r_add_a, r_add_b, r_add_y;
    always_comb begin
        if (st == S_SH_HALF_DONE) begin
            r_add_a = {16'd0, (cur_q[47] ? -cur_q : cur_q)};
            r_add_b = sh_acc_q;
        end else if (st == S_LOG_R) begin
            r_add_a = {32'd0, ({26'd0, log_b_q} << 24)};
            r_add_b = {39'd0, log_lo_q};
        end else if (st == S_LOG_R1) begin
            r_add_a = {32'd0, log_res_q};
            r_add_b = {32'd0, log_r_shift[31:0]};
        end else begin
            r_add_a = {32'd0, exp_t0_q};
            r_add_b = exp_r_shift;
        end
    end
    assign r_add_y = r_add_a + r_add_b;

    // ------------------------------------------------------------------ top-bit encoder for log2
    function automatic logic [5:0] topbit64(input logic [63:0] x);
        logic g32, g16, g8, g4, g2, g1;
        logic [31:0] w1;
        logic [15:0] w2;
        logic [7:0]  w3;
        logic [3:0]  w4;
        logic [1:0]  w5;
        g32 = |x[63:32]; w1 = g32 ? x[63:32] : x[31:0];
        g16 = |w1[31:16]; w2 = g16 ? w1[31:16] : w1[15:0];
        g8  = |w2[15:8];  w3 = g8  ? w2[15:8]  : w2[7:0];
        g4  = |w3[7:4];   w4 = g4  ? w3[7:4]   : w3[3:0];
        g2  = |w4[3:2];   w5 = g2  ? w4[3:2]   : w4[1:0];
        g1  = w5[1];
        topbit64 = (g32 ? 6'd32 : 6'd0) + (g16 ? 6'd16 : 6'd0) + (g8 ? 6'd8 : 6'd0) +
                   (g4 ? 6'd4 : 6'd0) + (g2 ? 6'd2 : 6'd0) + (g1 ? 6'd1 : 6'd0);
    endfunction

    // ------------------------------------------------------------------ shared table ROM
    logic [8:0]  tab_idx;
    logic [30:0] tab_exp;
    logic [24:0] tab_log;
    aux_tables u_tab (.clk(clk), .i(tab_idx), .exp_q(tab_exp), .log_q(tab_log));
    always_comb begin
        tab_idx = 9'd0;
        case (st)
            S_EXP_HI:   tab_idx = {1'b0, k_q[15:8]};
            S_EXP_HI_W: tab_idx = {1'b0, k_q[15:8]} + 9'd1;
            S_LOG_T0:   tab_idx = {1'b0, log_idx_q};
            S_LOG_T0W:  tab_idx = {1'b0, log_idx_q} + 9'd1;
            default:    tab_idx = 9'd0;
        endcase
    end

    logic [35:0] div_dd_c;
    always_comb begin
        div_dd_c = dead_q ? 36'd1 : {1'b0, ssum_q};
        if (div_dd_c == 36'd0) div_dd_c = 36'd1;
    end

    // ------------------------------------------------------------------ shared multiply-operand subtractor
    // max-cur needs 49 signed bits; the interpolated table differences and the loss log
    // difference need at most 32 signed bits. One 49-bit subtractor serves all four.
    logic signed [48:0] sub_a, sub_b, sub_y;
    always_comb begin
        sub_a = 49'sd0;
        sub_b = 49'sd0;
        case (st)
            S_EXP_D: begin
                sub_a = $signed({max_q[47], max_q});
                sub_b = $signed({cur_q[47], cur_q});
            end
            S_EXP_LO_W: begin
                sub_a = {16'd0, 1'b0, 1'b0, tab_exp};
                sub_b = {17'd0, exp_t0_q};
            end
            S_LOG_T1W: begin
                sub_a = {24'd0, tab_log};
                sub_b = {24'd0, log_lo_q};
            end
            S_LOG_R2: begin
                sub_a = {17'd0, ls_q};
                sub_b = {17'd0, log_res_q};
            end
            S_DZ_DEC, S_DIV_STEP: begin
                if (st == S_DZ_DEC) sub_a = {13'd0, 5'd0, z_rdata[30:0]};
                else                sub_a = {13'd0, div_r_q[34:0], 1'b0};
                sub_b = {13'd0, div_dd_c};
            end
            default: ;
        endcase
    end
    assign sub_y = sub_a - sub_b;

    // ------------------------------------------------------------------ radix-2 divider step
    // The shared subtractor forms quotient bit 30 in S_DZ_DEC and the thirty fractional bits
    // 29..0 in S_DIV_STEP: p = floor((e << 30) / sum).
    logic [34:0] div_rem_c;
    logic        div_ge_c;
    always_comb begin
        div_ge_c  = !sub_y[48];
        div_rem_c = div_ge_c ? sub_y[34:0] : sub_a[34:0];
    end

    logic [8:0] shift_neg_mag_c;
    assign shift_neg_mag_c = 9'(-$signed({shift_q[7], shift_q}));

    // ------------------------------------------------------------------ log helpers
    assign log_b_c   = topbit64({29'd0, log_x_q});

    // ------------------------------------------------------------------ host read mux
    assign aux_sel = (ar_addr >= 12'h37C) && (ar_addr < 12'h3A8);
    always_comb begin
        aux_rdata = 32'd0;
        case (ar_addr)
            12'h37C: aux_rdata = {16'd0, mask_q};
            12'h394: aux_rdata = {28'd0, tiny_q, dead_q, done_q, busy_q};
            12'h39C: aux_rdata = sm_ridx_q[4] ? res_rdata[63:32] : res_rdata[31:0];
            12'h3A0: aux_rdata = {27'd0, satcnt_q};
            12'h3A4: aux_rdata = loss_q;
            default: aux_rdata = 32'd0;
        endcase
    end

    // ------------------------------------------------------------------ probability echo
    always_comb begin
        pval_c = {1'b0, div_q_q[30:0]};
        if (idx_q == target_q[3:0])
            dz_base_c = $signed({1'b0, div_q_q[30:0]}) - 32'sh4000_0000;
        else
            dz_base_c = $signed({1'b0, div_q_q[30:0]});
    end

    // ------------------------------------------------------------------ BRAM port control
    // Read addresses follow only the class counter and the state. Writes follow the state, except
    // the host write to the logit word at 0x38C which happens only while the sequencer is idle.
    always_comb begin
        z_rd_addr = idx_q;
        z_we      = 1'b0;
        z_waddr   = idx_q;
        z_wdata   = 48'sd0;
        res_we    = 1'b0;
        res_waddr = idx_q;
        res_wdata = 64'd0;
        case (st)
            S_SH_WR: begin
                z_we    = 1'b1;
                z_waddr = idx_q;
                z_wdata = shres_q;
            end
            S_EXP_DEC: begin
                if (!mask_q[idx_q]) begin
                    z_we    = 1'b1;
                    z_waddr = idx_q;
                    z_wdata = 48'sd0;
                end
            end
            S_EXP_FIN: begin
                z_we    = 1'b1;
                z_waddr = idx_q;
                z_wdata = {17'd0, e_final_q};
            end
            S_DZ_DEC: begin
                if (!mask_q[idx_q]) begin
                    res_we    = 1'b1;
                    res_waddr = idx_q;
                    res_wdata = 64'd0;
                end
            end
            S_DZ_WR: begin
                res_we    = 1'b1;
                res_waddr = idx_q;
                res_wdata = {sh_acc_q[31:0], pval_c};
            end
            default: ;
        endcase
        if (tw_we && (aw_addr == 12'h38C)) begin
            z_we    = 1'b1;
            z_waddr = sm_widx_q;
            z_wdata = $signed({w_data[15:0], sm_lo_q});
        end
    end

    // ------------------------------------------------------------------ the row sequencer
    always_ff @(posedge clk) begin
        if (clr) begin
            mask_q <= 16'hFFFF;
            shift_q <= 8'sd0;
            frac_q <= 8'd0;
            target_q <= 8'd0;
            bshift_q <= 5'd0;
            sm_widx_q <= 4'd0;
            sm_ridx_q <= 5'd0;
            sm_lo_q <= 32'd0;
            go_q <= 1'b0;
            busy_q <= 1'b0; done_q <= 1'b0; dead_q <= 1'b0; tiny_q <= 1'b0;
            satcnt_q <= 5'd0; loss_q <= 32'd0;
            idx_q <= 4'd0;
            max_q <= 48'sd0; cur_q <= 48'sd0; shres_q <= 48'sd0; lim_q <= 48'd0;
            r_q <= 64'd0;
            su_q <= 6'd0; n_q <= 6'd0; shsat_q <= 1'b0;
            ssum_q <= 35'd0; etgt_q <= 31'd0; e_final_q <= 31'd0;
            k_q <= 23'd0; mul_a_q <= 49'sd0; mul_b_q <= 24'd0;
            mul_mc_q <= 64'd0; mul_mp_q <= 24'd0; mul_acc_q <= 64'd0;
            exp_t0_q <= 32'd0;
            log_x_q <= 35'd0; ls_q <= 32'd0;
            log_lo_q <= 25'd0;
            log_idx_q <= 8'd0; log_w_q <= 8'd0; log_is_ef_q <= 1'b0;
            log_b_q <= 6'd0; log_res_q <= 32'd0;
            div_r_q <= 35'd0; div_q_q <= 32'd0; div_cnt_q <= 5'd0;
            sh_acc_q <= 64'd0; sh_cnt_q <= 6'd0; sh_left_q <= 1'b0; sh_fill_q <= 1'b0;
            mul_ret_q <= S_IDLE; sh_ret_q <= S_IDLE;
            st <= S_IDLE;
        end else begin
            // ---------------- host writes
            if (tw_we) begin
                case (aw_addr)
                    12'h37C: mask_q <= w_data[15:0];
                    12'h380: begin
                        shift_q  <= $signed(w_data[7:0]);
                        frac_q   <= w_data[15:8];
                        target_q <= w_data[23:16];
                        bshift_q <= w_data[28:24];
                    end
                    12'h384: sm_widx_q <= w_data[3:0];
                    12'h388: sm_lo_q <= w_data;
                    12'h38C: begin
                        if (sm_widx_q != 4'd15) sm_widx_q <= sm_widx_q + 4'd1;
                    end
                    12'h390: if (w_data[0]) begin
                        go_q <= 1'b1;
                        busy_q <= 1'b0;
                        done_q <= 1'b0;
                        dead_q <= 1'b0;
                        tiny_q <= 1'b0;
                    end
                    12'h398: sm_ridx_q <= w_data[4:0];
                    default: ;
                endcase
            end

            // ---------------- sequencer
            case (st)
                S_IDLE: begin
                    if (go_q) begin
                        go_q <= 1'b0;
                        busy_q <= 1'b1;
                        done_q <= 1'b0;
                        dead_q <= 1'b0;
                        tiny_q <= 1'b0;
                        satcnt_q <= 5'd0;
                        loss_q <= 32'd0;
                        idx_q <= 4'd0;
                        max_q <= 48'sh8000_0000_0000;
                        st <= S_SH_RD;
                    end
                end

                // ---------------- logit shift, saturation count, max
                S_SH_RD: begin
                    st <= S_SH_DEC;
                end
                S_SH_DEC: begin
                    if (!mask_q[idx_q]) begin
                        if (idx_q == 4'd15) begin
                            st <= S_EXP_INIT;
                        end else begin
                            idx_q <= idx_q + 4'd1;
                            st <= S_SH_RD;
                        end
                    end else begin
                        cur_q <= z_rdata;
                        if (shift_q >= 8'sd0) begin
                            if (z_rdata == 48'sd0) begin
                                shres_q <= 48'sd0;
                                shsat_q <= 1'b0;
                                st <= S_SH_WR;
                            end else begin
                                su_q <= (shift_q > 8'sd47) ? 6'd47 : shift_q[5:0];
                                st <= S_SH_LIM;
                            end
                        end else begin
                            // n = -shift, clamped to 62 when -shift >= 63
                            n_q <= (shift_neg_mag_c >= 9'd63) ? 6'd62 : shift_neg_mag_c[5:0];
                            st <= S_SH_HALF;
                        end
                    end
                end
                S_SH_LIM: begin
                    sh_acc_q  <= cur_q[47] ? (64'd1 << 47) : ((64'd1 << 47) - 64'd1);
                    sh_cnt_q  <= su_q;
                    sh_left_q <= 1'b0;
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_SH_LIM_DONE;
                    st <= S_SHIFT;
                end
                S_SH_LIM_DONE: begin
                    lim_q     <= sh_acc_q[47:0];
                    sh_acc_q  <= {{16{cur_q[47]}}, cur_q};
                    sh_cnt_q  <= su_q;
                    sh_left_q <= 1'b1;
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_SH_CMP;
                    st <= S_SHIFT;
                end
                S_SH_CMP: begin
                    if (!cur_q[47]) begin
                        if ($unsigned(cur_q) > $unsigned(lim_q)) begin
                            shres_q <= 48'sh7FFF_FFFF_FFFF;
                            shsat_q <= 1'b1;
                        end else begin
                            shres_q <= sh_acc_q[47:0];
                            shsat_q <= 1'b0;
                        end
                    end else begin
                        if ($unsigned(-cur_q) > $unsigned(lim_q)) begin
                            shres_q <= 48'sh8000_0000_0000;
                            shsat_q <= 1'b1;
                        end else begin
                            shres_q <= sh_acc_q[47:0];
                            shsat_q <= 1'b0;
                        end
                    end
                    st <= S_SH_WR;
                end
                S_SH_HALF: begin
                    sh_acc_q  <= 64'd1;
                    sh_cnt_q  <= n_q - 6'd1;
                    sh_left_q <= 1'b1;
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_SH_HALF_DONE;
                    st <= S_SHIFT;
                end
                S_SH_HALF_DONE: begin
                    r_q <= r_add_y;
                    st <= S_SH_RSH;
                end
                S_SH_RSH: begin
                    sh_acc_q  <= r_q;
                    sh_cnt_q  <= n_q;
                    sh_left_q <= 1'b0;
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_SH_RSH_DONE;
                    st <= S_SHIFT;
                end
                S_SH_RSH_DONE: begin
                    shres_q <= cur_q[47] ? -$signed(sh_acc_q[47:0]) : sh_acc_q[47:0];
                    st <= S_SH_WR;
                end
                S_SH_WR: begin
                    if ($signed(shres_q) > $signed(max_q)) max_q <= shres_q;
                    satcnt_q <= satcnt_q + {4'd0, shsat_q};
                    if (idx_q == 4'd15) begin
                        st <= S_EXP_INIT;
                    end else begin
                        idx_q <= idx_q + 4'd1;
                        st <= S_SH_RD;
                    end
                end

                // ---------------- exponentials and row sum
                S_EXP_INIT: begin
                    idx_q <= 4'd0;
                    ssum_q <= 35'd0;
                    etgt_q <= 31'd0;
                    tiny_q <= 1'b0;
                    st <= S_EXP_RD;
                end
                S_EXP_RD: begin
                    st <= S_EXP_DEC;
                end
                S_EXP_DEC: begin
                    if (!mask_q[idx_q]) begin
                        if (idx_q == 4'd15) begin
                            dead_q <= (ssum_q == 35'd0);
                            st <= S_LOSS_PREP;
                        end else begin
                            idx_q <= idx_q + 4'd1;
                            st <= S_EXP_RD;
                        end
                    end else begin
                        cur_q <= z_rdata;
                        st <= S_EXP_D;
                    end
                end
                S_EXP_D: begin
                    mul_a_q <= sub_y;
                    mul_b_q <= 24'd94548;
                    mul_ret_q <= S_EXP_K;
                    st <= S_MUL_START;
                end
                S_MUL_START: begin
                    mul_mc_q <= {{15{mul_a_q[48]}}, mul_a_q};
                    mul_mp_q <= mul_b_q;
                    mul_acc_q <= 64'd0;
                    st <= S_MUL_LOOP;
                end
                S_MUL_LOOP: begin
                    if (mul_mp_q[0]) mul_acc_q <= mul_acc_q + mul_addend;
                    mul_mc_q <= mul_mc_q << 1;
                    mul_mp_q <= mul_mp_q >> 1;
                    if ((mul_mp_q >> 1) == 24'd0) st <= mul_ret_q;
                end
                S_EXP_K: begin
                    sh_acc_q  <= mul_acc_q;
                    sh_cnt_q  <= frac_q[5:0];
                    sh_left_q <= 1'b0;
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_EXP_K_DONE;
                    st <= S_SHIFT;
                end
                S_EXP_K_DONE: begin
                    if ($signed(sh_acc_q) > 64'sd4194304) k_q <= 23'd4194304;
                    else                               k_q <= sh_acc_q[22:0];
                    st <= S_EXP_HI;
                end
                S_EXP_HI: begin
                    // combinational table address takes hi
                    st <= S_EXP_HI_W;
                end
                S_EXP_HI_W: begin
                    exp_t0_q <= {1'b0, tab_exp};
                    st <= S_EXP_LO_W;
                end
                S_EXP_LO_W: begin
                    mul_a_q <= sub_y;
                    mul_b_q <= {16'd0, k_q[7:0]};
                    mul_ret_q <= S_EXP_R;
                    st <= S_MUL_START;
                end
                S_EXP_R: begin
                    r_q <= r_add_y;
                    st <= S_EXP_SH;
                end
                S_EXP_SH: begin
                    if (k_q[22:16] > 7'd32) begin
                        e_final_q <= 31'd0;
                        st <= S_EXP_FIN;
                    end else begin
                        sh_acc_q  <= r_q;
                        sh_cnt_q  <= k_q[21:16];
                        sh_left_q <= 1'b0;
                        sh_fill_q <= 1'b0;
                        sh_ret_q  <= S_EXP_SH_DONE;
                        st <= S_SHIFT;
                    end
                end
                S_EXP_SH_DONE: begin
                    e_final_q <= sh_acc_q[30:0];
                    st <= S_EXP_FIN;
                end
                S_EXP_FIN: begin
                    ssum_q <= ssum_q + {4'd0, e_final_q};
                    if (idx_q == target_q[3:0]) begin
                        etgt_q <= e_final_q;
                        tiny_q <= (e_final_q == 31'd0);
                    end
                    if (idx_q == 4'd15) begin
                        dead_q <= ((ssum_q + {4'd0, e_final_q}) == 35'd0);
                        st <= S_LOSS_PREP;
                    end else begin
                        idx_q <= idx_q + 4'd1;
                        st <= S_EXP_RD;
                    end
                end

                // ---------------- log2 and loss
                S_LOSS_PREP: begin
                    ls_q <= 32'd0;
                    log_x_q <= dead_q ? 35'd1 : ssum_q;
                    log_is_ef_q <= 1'b0;
                    st <= S_LOG_M;
                end
                S_LOG_M: begin
                    log_b_q   <= log_b_c;
                    sh_acc_q  <= {29'd0, log_x_q};
                    st <= S_LOG_M2;
                end
                S_LOG_M2: begin
                    sh_cnt_q  <= (log_b_q >= 6'd24) ? (log_b_q - 6'd24) : (6'd24 - log_b_q);
                    sh_left_q <= (log_b_q < 6'd24);
                    sh_fill_q <= 1'b0;
                    sh_ret_q  <= S_LOG_M_DONE;
                    st <= S_SHIFT;
                end
                S_LOG_M_DONE: begin
                    log_idx_q <= sh_acc_q[23:16];
                    log_w_q   <= sh_acc_q[15:8];
                    st <= S_LOG_T0;
                end
                S_LOG_T0: begin
                    st <= S_LOG_T0W;
                end
                S_LOG_T0W: begin
                    log_lo_q <= tab_log;
                    st <= S_LOG_T1W;
                end
                S_LOG_T1W: begin
                    mul_a_q <= sub_y;
                    mul_b_q <= {16'd0, log_w_q};
                    mul_ret_q <= S_LOG_R;
                    st <= S_MUL_START;
                end
                S_LOG_R: begin
                    log_res_q <= r_add_y;
                    st <= S_LOG_R1;
                end
                S_LOG_R1: begin
                    log_res_q <= r_add_y;
                    st <= S_LOG_R2;
                end
                S_LOG_R2: begin
                    if (!log_is_ef_q) begin
                        ls_q <= log_res_q;
                        log_x_q <= (etgt_q == 31'd0) ? 35'd1 : {4'd0, etgt_q};
                        log_is_ef_q <= 1'b1;
                        st <= S_LOG_M;
                    end else begin
                        mul_a_q <= sub_y;
                        mul_b_q <= 24'd11629080;
                        mul_ret_q <= S_LOSS_SH;
                        st <= S_MUL_START;
                    end
                end
                S_LOSS_SH: begin
                    loss_q <= dead_q ? 32'd0 : loss_shift[31:0];
                    st <= S_DZ_INIT;
                end

                // ---------------- probabilities and gradients
                S_DZ_INIT: begin
                    idx_q <= 4'd0;
                    st <= S_DZ_RD;
                end
                S_DZ_RD: begin
                    st <= S_DZ_DEC;
                end
                S_DZ_DEC: begin
                    if (!mask_q[idx_q]) begin
                        st <= S_DZ_NEXT;
                    end else begin
                        div_r_q   <= div_rem_c;
                        div_q_q   <= {31'd0, div_ge_c};
                        div_cnt_q <= 5'd30;
                        st <= S_DIV_STEP;
                    end
                end
                S_DIV_STEP: begin
                    div_r_q <= div_rem_c;
                    div_q_q <= {div_q_q[30:0], div_ge_c};
                    if (div_cnt_q == 5'd1) begin
                        st <= S_DZ_CALC;
                    end else begin
                        div_cnt_q <= div_cnt_q - 5'd1;
                    end
                end
                S_DZ_CALC: begin
                    sh_acc_q  <= {{32{dz_base_c[31]}}, dz_base_c};
                    sh_cnt_q  <= {1'b0, bshift_q};
                    sh_left_q <= 1'b0;
                    sh_fill_q <= dz_base_c[31];
                    sh_ret_q  <= S_DZ_WR;
                    st <= S_SHIFT;
                end
                S_DZ_WR: begin
                    st <= S_DZ_NEXT;
                end
                S_DZ_NEXT: begin
                    if (idx_q == 4'd15) begin
                        st <= S_FINISH;
                    end else begin
                        idx_q <= idx_q + 4'd1;
                        st <= S_DZ_RD;
                    end
                end

                S_SHIFT: begin
                    if (sh_cnt_q == 6'd0) begin
                        st <= sh_ret_q;
                    end else begin
                        sh_acc_q <= sh_step_c;
                        sh_cnt_q <= sh_cnt_q - 6'd1;
                        if (sh_cnt_q == 6'd1) st <= sh_ret_q;
                    end
                end

                S_FINISH: begin
                    busy_q <= 1'b0;
                    done_q <= 1'b1;
                    st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
