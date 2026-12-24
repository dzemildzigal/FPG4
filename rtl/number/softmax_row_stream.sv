`timescale 1ns/1ps

// softmax_row_stream: one masked softmax row per clock, fixed latency, no internal stall.
//
// The arithmetic matches `softmax_row` one step at a time:
//   1  max over the valid logits
//   2  k = ((max - z) * 94548) >> frac, saturated at 2^22
//   3  e = exp_neg(k) through a bank of `exp2_neg_pipe`
//   4  s = sum of the valid e values; p = (e << 30) / s through one restoring divider per class
//   5  dz = (p - onehot(target)) >>> batch_shift
//   6  loss = (log2(max(s,1)) - log2(max(e_target,1))) * ln(2), Q24, with the reference's shift-add product
//
// Fixed latency is 62 clocks from the input edge to the output edge. The block accepts one row on every
// clock; `out_valid` is the input valid delayed by 62 clocks.

module softmax_row_stream
  import fpg4_pkg::*;
#(
    parameter int N  = 10,
    parameter int ZW = 48,
    parameter int Q  = 30
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    in_valid,
    output logic                    in_ready,
    input  logic signed [ZW-1:0]    z[N],
    input  logic [7:0]              target,
    input  logic [7:0]              frac,
    input  logic [7:0]              batch_shift,
    input  logic [N-1:0]            valid,
    output logic                    out_valid,
    output logic [Q:0]              p[N],
    output logic signed [Q+1:0]     dz[N],
    output logic                    dead,
    output logic                    tiny_true,
    output logic [31:0]             loss_q24,
    output logic [63:0]             loss_sum,
    output logic [31:0]             rows,
    output logic [31:0]             dead_rows,
    output logic [31:0]             tiny_rows
);

    localparam int NP   = 16;
    localparam int S_W  = 36;
    localparam int M_W  = S_W + 1;
    localparam int MDL  = 64;
    localparam int LAST = 60;

    localparam logic signed [ZW-1:0] ZMIN = {1'b1, {(ZW-1){1'b0}}};

    assign in_ready = 1'b1;

    typedef struct packed {
        logic [7:0]   target;
        logic [7:0]   frac;
        logic [7:0]   batch_shift;
        logic [N-1:0] valid;
    } meta_t;

    meta_t          md [0:MDL];
    logic [MDL:0]   vp;

    logic tiny_v [0:LAST];
    logic dead_v [0:LAST];

    // ------------------------------------------------------------------ input and maximum tree
    logic signed [ZW-1:0] z_s [0:4][0:NP-1];
    logic signed [ZW-1:0] mx1 [0:7];
    logic signed [ZW-1:0] mx2 [0:3];
    logic signed [ZW-1:0] mx3 [0:1];
    logic signed [ZW-1:0] mx4;

    logic [NP-1:0] valid0_ext;
    logic signed [ZW-1:0] val0 [0:NP-1];
    always_comb begin
        valid0_ext = '0;
        for (int i = 0; i < N; i++) valid0_ext[i] = md[0].valid[i];
        for (int i = 0; i < NP; i++)
            val0[i] = valid0_ext[i] ? z_s[0][i] : ZMIN;
    end

    // ------------------------------------------------------------------ step 2: k
    logic [ZW-1:0] d_q [0:N-1];
    logic [64:0]   k_s1 [0:3][0:N-1];
    logic [64:0]   k_s2 [0:1][0:N-1];
    logic [64:0]   prod_q [0:N-1];
    logic [64:0]   sh1_q [0:N-1];
    logic [64:0]   sh2_q [0:N-1];
    logic [64:0]   sh3_q [0:N-1];
    logic          k_over [0:N-1];
    logic [31:0]   k_low [0:N-1];
    logic [31:0]   k_q [0:N-1];

    logic [64:0] d65 [0:N-1];
    always_comb for (int i = 0; i < N; i++) d65[i] = {17'd0, d_q[i]};

    // ------------------------------------------------------------------ step 3: exponentials
    logic [30:0] exp_e [0:N-1];
    for (genvar i = 0; i < N; i++) begin : g_exp
        exp2_neg_pipe u_exp (
            .clk(clk), .clr(clr), .k(k_q[i]), .e(exp_e[i]));
    end

    // ------------------------------------------------------------------ step 4: row sum and divider
    logic [30:0] e_m [0:NP-1];
    always_comb begin
        for (int i = 0; i < N; i++)
            e_m[i] = md[23].valid[i] ? exp_e[i] : 31'd0;
        for (int i = N; i < NP; i++)
            e_m[i] = 31'd0;
    end

    logic [30:0] e_raw24 [0:N-1];
    logic        e_zero24 [0:N-1];
    logic [30:0] e_tgt_sel_c;
    logic        tiny_sel_c;
    always_comb begin
        e_tgt_sel_c = 31'd0;
        tiny_sel_c  = 1'b0;
        for (int i = 0; i < N; i++) begin
            if (md[24].target == 8'(i)) begin
                e_tgt_sel_c = e_raw24[i];
                tiny_sel_c  = e_zero24[i];
            end
        end
    end

    logic [30:0] em24 [0:N-1];
    logic [30:0] em25 [0:N-1];
    logic [30:0] em26 [0:N-1];
    logic [30:0] em27 [0:N-1];
    logic [30:0] etgt25, etgt26, etgt27;
    logic [S_W-1:0] sum1 [0:7];
    logic [S_W-1:0] sum2 [0:3];
    logic [S_W-1:0] sum3 [0:1];
    logic [S_W-1:0] s_q;

    logic [30:0] div_e [0:N-1];
    logic [M_W-1:0] rem_d [0:30][0:N-1];
    logic [30:0]    q_d   [0:30][0:N-1];
    logic [M_W-1:0] den_d [0:30];

    function automatic logic [M_W:0] div_step(
        input logic [M_W-1:0] r,
        input logic           bi,
        input logic [M_W-1:0] d);
        logic [M_W-1:0] sh;
        logic [M_W:0]   df;
        begin
            sh = {r[M_W-2:0], bi};
            df = {1'b0, sh} - {1'b0, d};
            if (df[M_W]) div_step = {1'b0, sh};
            else         div_step = {1'b1, df[M_W-1:0]};
        end
    endfunction

    logic [M_W:0] ds0 [0:N-1];
    logic [M_W:0] ds  [1:30][0:N-1];
    always_comb begin
        for (int i = 0; i < N; i++)
            ds0[i] = div_step({7'd0, div_e[i][30:1]}, div_e[i][0], den_d[0]);
        for (int d = 1; d <= 30; d++)
            for (int i = 0; i < N; i++)
                ds[d][i] = div_step(rem_d[d-1][i], 1'b0, den_d[d]);
    end

    // ------------------------------------------------------------------ step 6: loss
    logic [63:0] log_s_in, log_e_in;
    logic [31:0] log_s_y, log_e_y;

    log2_q24 u_log_s (.clk(clk), .x(log_s_in), .y(log_s_y));
    log2_q24 u_log_e (.clk(clk), .x(log_e_in), .y(log_e_y));

    logic [31:0] diff_q;
    logic [55:0] mul_s0, mul_s1, mul_s2, mul_s3, mul_s4, mul_t0, mul_t1;
    logic [31:0] loss_prod;
    logic [31:0] loss_d [0:18];

    function automatic logic [55:0] shl56(input logic [31:0] d, input int n);
        shl56 = {24'd0, d} << n;
    endfunction

    // ------------------------------------------------------------------ output registers
    logic [Q:0]          p_m [0:N-1];
    logic signed [Q+1:0] pdz_m [0:N-1];
    logic [7:0]          batch_m;
    logic [Q:0]          p_next [0:N-1];
    logic signed [Q+1:0] pdz_next [0:N-1];
    logic [31:0]         loss_m;
    logic                dead_m, tiny_m, valid_m;
    logic [Q:0]          p_r [0:N-1];
    logic signed [Q+1:0] dz_r [0:N-1];
    logic                out_valid_r, dead_r, tiny_r;
    logic [31:0]         loss_r;
    logic [63:0]         loss_sum_q;
    logic [31:0]         rows_q, dead_rows_q, tiny_rows_q;

    always_comb begin
        for (int i = 0; i < N; i++) begin
            p_next[i] = dead_v[59] ? '0 : q_d[30][i][Q:0];
            pdz_next[i] = $signed({1'b0, p_next[i]});
            if (md[59].target == 8'(i))
                pdz_next[i] = pdz_next[i] - $signed((Q+2)'(1 << Q));
        end
    end

    // ------------------------------------------------------------------ data pipeline, updated every clock
    always_ff @(posedge clk) begin
        // stage 0: input capture
        for (int i = 0; i < N; i++) z_s[0][i] <= z[i];
        for (int i = N; i < NP; i++) z_s[0][i] <= ZMIN;
        for (int i = 0; i < NP; i++) begin
            z_s[1][i] <= z_s[0][i];
            z_s[2][i] <= z_s[1][i];
            z_s[3][i] <= z_s[2][i];
            z_s[4][i] <= z_s[3][i];
        end
        // stage 1: pair maximum over valid leaves
        for (int k = 0; k < 8; k++)
            mx1[k] <= (val0[2*k] > val0[2*k+1]) ? val0[2*k] : val0[2*k+1];
        // stage 2
        for (int k = 0; k < 4; k++)
            mx2[k] <= (mx1[2*k] > mx1[2*k+1]) ? mx1[2*k] : mx1[2*k+1];
        // stage 3
        mx3[0] <= (mx2[0] > mx2[1]) ? mx2[0] : mx2[1];
        mx3[1] <= (mx2[2] > mx2[3]) ? mx2[2] : mx2[3];
        // stage 4
        mx4 <= (mx3[0] > mx3[1]) ? mx3[0] : mx3[1];

        // stage 5: unsigned distance from the maximum
        for (int i = 0; i < N; i++)
            d_q[i] <= md[4].valid[i] ? ($unsigned(mx4) - $unsigned(z_s[4][i])) : '0;

        // stage 6: first constant-product pairs, 94548 = 2^16+2^14+2^13+2^12+2^8+2^6+2^4+2^2
        for (int i = 0; i < N; i++) begin
            k_s1[0][i] <= (d65[i] << 16) + (d65[i] << 14);
            k_s1[1][i] <= (d65[i] << 13) + (d65[i] << 12);
            k_s1[2][i] <= (d65[i] << 8)  + (d65[i] << 6);
            k_s1[3][i] <= (d65[i] << 4)  + (d65[i] << 2);
        end
        // stage 7
        for (int i = 0; i < N; i++) begin
            k_s2[0][i] <= k_s1[0][i] + k_s1[1][i];
            k_s2[1][i] <= k_s1[2][i] + k_s1[3][i];
        end
        // stage 8
        for (int i = 0; i < N; i++) prod_q[i] <= k_s2[0][i] + k_s2[1][i];

        // stage 9..11: right shift by frac (0..31 split into three small stages)
        for (int i = 0; i < N; i++) sh1_q[i] <= prod_q[i] >> md[8].frac[1:0];
        for (int i = 0; i < N; i++) sh2_q[i] <= sh1_q[i] >> {md[9].frac[3:2], 2'b00};
        for (int i = 0; i < N; i++) sh3_q[i] <= sh2_q[i] >> (md[10].frac[4] ? 6'd16 : 6'd0);

        // stage 12: saturation decision in parallel with the low bits
        for (int i = 0; i < N; i++) begin
            k_over[i] <= (|sh3_q[i][64:23]) || (sh3_q[i][22] && (|sh3_q[i][21:0]));
            k_low[i]  <= sh3_q[i][31:0];
        end
        // stage 13: saturation select
        for (int i = 0; i < N; i++)
            k_q[i] <= k_over[i] ? 32'd4194304 : k_low[i];

        // stages 24..27: valid-masked e, row sum, raw target value, zero flags
        for (int i = 0; i < N; i++) begin
            em24[i]    <= e_m[i];
            e_raw24[i] <= exp_e[i];
            e_zero24[i] <= (exp_e[i] == 31'd0);
        end
        for (int k = 0; k < 8; k++)
            sum1[k] <= S_W'(e_m[2*k]) + S_W'(e_m[2*k+1]);
        for (int i = 0; i < N; i++) em25[i] <= em24[i];
        etgt25 <= e_tgt_sel_c;
        for (int k = 0; k < 4; k++)
            sum2[k] <= sum1[2*k] + sum1[2*k+1];
        for (int i = 0; i < N; i++) em26[i] <= em25[i];
        etgt26 <= etgt25;
        sum3[0] <= sum2[0] + sum2[1];
        sum3[1] <= sum2[2] + sum2[3];
        for (int i = 0; i < N; i++) em27[i] <= em26[i];
        s_q <= sum3[0] + sum3[1];
        etgt27 <= etgt26;

        // stage 28: registered logarithm inputs and divider pre-stage
        log_s_in <= (s_q == '0) ? 64'd1 : 64'(s_q);
        log_e_in <= (etgt27 == '0) ? 64'd1 : 64'(etgt27);
        for (int i = 0; i < N; i++) div_e[i] <= em27[i];
        den_d[0] <= {1'b0, s_q};
        for (int d = 1; d <= 30; d++) den_d[d] <= den_d[d-1];

        // stage 29..59: restoring division, 31 quotient bits per class
        for (int i = 0; i < N; i++) begin
            rem_d[0][i] <= ds0[i][M_W-1:0];
            q_d[0][i]   <= {30'd0, ds0[i][M_W]};
        end
        for (int d = 1; d <= 30; d++)
            for (int i = 0; i < N; i++) begin
                rem_d[d][i] <= ds[d][i][M_W-1:0];
                q_d[d][i]   <= {q_d[d-1][i][29:0], ds[d][i][M_W]};
            end

        // stage 37..40: loss difference, shift-add product, truncation
        diff_q <= log_s_y - log_e_y;
        mul_s0 <= shl56(diff_q, 24) + shl56(diff_q, 17);
        mul_s1 <= shl56(diff_q,  9) + shl56(diff_q,  5);
        mul_s2 <= shl56(diff_q, 22) + shl56(diff_q, 20);
        mul_s3 <= shl56(diff_q, 15) + shl56(diff_q, 12);
        mul_s4 <= shl56(diff_q,  3);
        mul_t0 <= mul_s0 + mul_s1;
        mul_t1 <= mul_s2 + mul_s3 + mul_s4;
        loss_prod <= 32'((mul_t0 - mul_t1) >> 24);

        // delay the loss from stage 40 to stage 60
        loss_d[0] <= loss_prod;
        for (int k = 1; k <= 18; k++) loss_d[k] <= loss_d[k-1];

        // stage 60: probabilities and target-subtracted gradients
        for (int i = 0; i < N; i++) begin
            p_m[i]   <= p_next[i];
            pdz_m[i] <= pdz_next[i];
        end
        loss_m  <= dead_v[59] ? 32'd0 : loss_d[18];
        dead_m  <= dead_v[59];
        tiny_m  <= tiny_v[59];
        valid_m <= vp[59];
    end

    // ------------------------------------------------------------------ control and output stage
    always_ff @(posedge clk) begin
        if (clr) begin
            vp <= '0;
            out_valid_r <= 1'b0;
            loss_sum_q  <= 64'd0;
            rows_q      <= 32'd0;
            dead_rows_q <= 32'd0;
            tiny_rows_q <= 32'd0;
            loss_r      <= 32'd0;
            dead_r      <= 1'b0;
            tiny_r      <= 1'b0;
            batch_m     <= 8'd0;
            for (int i = 0; i < N; i++) begin
                p_r[i]  <= '0;
                dz_r[i] <= '0;
            end
            for (int k = 0; k <= LAST; k++) begin
                tiny_v[k] <= 1'b0;
                dead_v[k] <= 1'b0;
            end
        end else begin
            md[0].target      <= target;
            md[0].frac        <= frac;
            md[0].batch_shift <= batch_shift;
            md[0].valid       <= valid;
            for (int k = 1; k <= MDL; k++) md[k] <= md[k-1];
            vp[0] <= in_valid;
            for (int k = 1; k <= MDL; k++) vp[k] <= vp[k-1];

            tiny_v[0] <= 1'b0;
            dead_v[0] <= 1'b0;
            for (int k = 1; k <= LAST; k++) begin
                if (k == 25) tiny_v[k] <= tiny_sel_c;
                else         tiny_v[k] <= tiny_v[k-1];
                if (k == 28) dead_v[k] <= (s_q == '0);
                else         dead_v[k] <= dead_v[k-1];
            end

            out_valid_r <= valid_m;
            batch_m <= md[59].batch_shift;
            for (int i = 0; i < N; i++) begin
                p_r[i]  <= p_m[i];
                dz_r[i] <= pdz_m[i] >>> batch_m[4:0];
            end
            loss_r <= loss_m;
            dead_r <= dead_m;
            tiny_r <= tiny_m;
            if (valid_m) begin
                rows_q      <= rows_q + 32'd1;
                loss_sum_q  <= loss_sum_q + 64'(loss_m);
                dead_rows_q <= dead_rows_q + (dead_m ? 32'd1 : 32'd0);
                tiny_rows_q <= tiny_rows_q + (tiny_m ? 32'd1 : 32'd0);
            end
        end
    end

    assign out_valid = out_valid_r;
    always_comb for (int i = 0; i < N; i++) begin
        p[i]  = p_r[i];
        dz[i] = dz_r[i];
    end
    assign dead      = dead_r;
    assign tiny_true = tiny_r;
    assign loss_q24  = loss_r;
    assign loss_sum  = loss_sum_q;
    assign rows      = rows_q;
    assign dead_rows = dead_rows_q;
    assign tiny_rows = tiny_rows_q;

endmodule
