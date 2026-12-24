`timescale 1ns/1ps

// opt_vpow_dual: one stream of paired v_pow_half requests, one per clock.
//
// The optimizer needs both v^(-1/2) and v^(+1/2) for the same (vm, ve) value. The logarithm
// is identical for both signs, so this block computes log2 once and runs two exp2_neg_pipe
// units in parallel. Both outputs match two opt_vpow instances with sign 0 and sign 1 exactly.
//
// Pipeline (fixed latency, one request every clock):
//   input copy          one clock
//   log2_q24 (PIPE12)   twelve clocks
//   Q24 log + exp       one clock
//   half-power log      one clock
//   exp2 key + re       one clock
//   exp2_neg_pipe       ten clocks
// The result exponent, tag, and valid flag shift beside the two exponential paths.

module opt_vpow_dual
  import fpg4_pkg::*;
(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     in_valid,
    input  logic [39:0]              in_vm,
    input  logic signed [10:0]       in_ve,
    input  logic [3:0]               in_tag,
    output logic                     out_valid,
    output logic [30:0]              out_mant_inv,
    output logic signed [10:0]       out_re_inv,
    output logic [30:0]              out_mant_sq,
    output logic signed [10:0]       out_re_sq,
    output logic [3:0]               out_tag
);

    localparam int unsigned LOG_LAT = 12;
    localparam int unsigned EXP_LAT = 10;

    // Input copy register: keeps the context fanout off the logarithm input logic.
    logic [39:0]        in_vm_q;
    logic signed [10:0] in_ve_q;
    logic [3:0]         in_tag_q;
    logic               in_valid_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            in_vm_q    <= 40'd0;
            in_ve_q    <= 11'sd0;
            in_tag_q   <= 4'd0;
            in_valid_q <= 1'b0;
        end else begin
            in_vm_q    <= in_vm;
            in_ve_q    <= in_ve;
            in_tag_q   <= in_tag;
            in_valid_q <= in_valid;
        end
    end

    logic [63:0] x;
    logic [31:0] L0;
    logic [39:0] xw;
    always_comb begin
        xw = in_vm_q;
        if (!(|in_vm_q)) xw[0] = 1'b1;
    end
    always_comb x = {24'd0, xw};

    log2_q24 #(.PIPE12(1'b1)) u_log (.clk(clk), .x(x), .y(L0));

    logic               v_d   [0:LOG_LAT-1];
    logic signed [10:0] ve_d  [0:LOG_LAT-1];
    logic [3:0]         tag_d [0:LOG_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < LOG_LAT; k++) begin
                v_d[k]   <= 1'b0;
                ve_d[k]  <= 11'sd0;
                tag_d[k] <= 4'd0;
            end
        end else begin
            v_d[0]   <= in_valid_q;
            ve_d[0]  <= in_ve_q;
            tag_d[0] <= in_tag_q;
            for (int k = 1; k < LOG_LAT; k++) begin
                v_d[k]   <= v_d[k-1];
                ve_d[k]  <= ve_d[k-1];
                tag_d[k] <= tag_d[k-1];
            end
        end
    end

    // ------------------------------------------------------------------ register the Q24 logarithm plus exponent
    logic signed [39:0] L24_c;
    always_comb begin
        L24_c = 40'(L0) + (40'(ve_d[LOG_LAT-1]) <<< 24);
    end

    logic signed [39:0] L24_q;
    logic               v6_q;
    logic [3:0]         tag6_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            L24_q  <= 40'sd0;
            v6_q   <= 1'b0;
            tag6_q <= 4'd0;
        end else begin
            L24_q  <= L24_c;
            v6_q   <= v_d[LOG_LAT-1];
            tag6_q <= tag_d[LOG_LAT-1];
        end
    end

    // ------------------------------------------------------------------ stage 7a: half-power signed shift
    logic signed [39:0] yh_inv_q, yh_sq_q;
    logic               v7a_q;
    logic [3:0]         tag7a_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            yh_inv_q <= 40'sd0;
            yh_sq_q  <= 40'sd0;
            v7a_q    <= 1'b0;
            tag7a_q  <= 4'd0;
        end else begin
            yh_inv_q <= (-L24_q) >>> 1;
            yh_sq_q  <= L24_q >>> 1;
            v7a_q    <= v6_q;
            tag7a_q  <= tag6_q;
        end
    end

    // ------------------------------------------------------------------ stage 7b: exp2 key and result exponent
    logic signed [39:0] ioct_inv_c, ioct_sq_c;
    logic [39:0]        frac_inv_c, frac_sq_c;
    logic [31:0]        kk_inv_c, kk_sq_c;
    logic signed [10:0] re_inv_c, re_sq_c;
    always_comb begin
        ioct_inv_c = yh_inv_q >>> 24;
        ioct_sq_c  = yh_sq_q >>> 24;
        frac_inv_c = 40'(yh_inv_q - (ioct_inv_c <<< 24));
        frac_sq_c  = 40'(yh_sq_q - (ioct_sq_c <<< 24));
        kk_inv_c   = 32'((40'd1 << 24) - frac_inv_c) >> 8;
        kk_sq_c    = 32'((40'd1 << 24) - frac_sq_c) >> 8;
        re_inv_c   = 11'(ioct_inv_c) - 11'sd29;
        re_sq_c    = 11'(ioct_sq_c) - 11'sd29;
    end

    logic [31:0]        kk_inv_q, kk_sq_q;
    logic signed [10:0] re_inv_q, re_sq_q;
    logic               v7_q;
    logic [3:0]         tag7_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            kk_inv_q <= 32'd0;
            kk_sq_q  <= 32'd0;
            re_inv_q <= 11'sd0;
            re_sq_q  <= 11'sd0;
            v7_q     <= 1'b0;
            tag7_q   <= 4'd0;
        end else begin
            kk_inv_q <= kk_inv_c;
            kk_sq_q  <= kk_sq_c;
            re_inv_q <= re_inv_c;
            re_sq_q  <= re_sq_c;
            v7_q     <= v7a_q;
            tag7_q   <= tag7a_q;
        end
    end

    logic [30:0] mant_inv_w, mant_sq_w;
    exp2_neg_pipe u_exp_inv (.clk(clk), .clr(clr), .k(kk_inv_q), .e(mant_inv_w));
    exp2_neg_pipe u_exp_sq  (.clk(clk), .clr(clr), .k(kk_sq_q),  .e(mant_sq_w));

    // ------------------------------------------------------------------ output alignment for both exp pipes
    logic signed [10:0] re_inv_d [0:EXP_LAT-1];
    logic signed [10:0] re_sq_d  [0:EXP_LAT-1];
    logic [3:0]         tag_d_o  [0:EXP_LAT-1];
    logic               v_d_o    [0:EXP_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < EXP_LAT; k++) begin
                re_inv_d[k] <= 11'sd0;
                re_sq_d[k]  <= 11'sd0;
                tag_d_o[k]  <= 4'd0;
                v_d_o[k]    <= 1'b0;
            end
        end else begin
            re_inv_d[0] <= re_inv_q;
            re_sq_d[0]  <= re_sq_q;
            tag_d_o[0]  <= tag7_q;
            v_d_o[0]    <= v7_q;
            for (int k = 1; k < EXP_LAT; k++) begin
                re_inv_d[k] <= re_inv_d[k-1];
                re_sq_d[k]  <= re_sq_d[k-1];
                tag_d_o[k]  <= tag_d_o[k-1];
                v_d_o[k]    <= v_d_o[k-1];
            end
        end
    end

    assign out_valid    = v_d_o[EXP_LAT-1];
    assign out_mant_inv = mant_inv_w;
    assign out_mant_sq  = mant_sq_w;
    assign out_re_inv   = re_inv_d[EXP_LAT-1];
    assign out_re_sq    = re_sq_d[EXP_LAT-1];
    assign out_tag      = tag_d_o[EXP_LAT-1];

endmodule
