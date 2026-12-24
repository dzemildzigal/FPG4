`timescale 1ns/1ps

// opt_vpow_pipe: one stream of v_pow_half requests, one per clock, with a pipelined
// exponential. Same arithmetic and same bits as opt_vpow, but the exponential runs in
// exp2_neg_pipe instead of the combinational exp2_neg.
//
// Pipeline:
//   input register one clock
//   log2_q24       eight clocks
//   Q24 log + exp  one clock
//   half-power log one clock
//   exp2 key + re  one clock
//   exp2_neg_pipe  ten clocks
// Total fixed latency: twenty two clocks.
// The result exponent, tag, and valid flag shift beside the exponential.
// `in_vm` must be non-zero. The caller maps a zero value to 1 before the request.

module opt_vpow_pipe
  import fpg4_pkg::*;
(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     in_valid,
    input  logic                     in_sign,
    input  logic [39:0]              in_vm,
    input  logic signed [10:0]       in_ve,
    input  logic [3:0]               in_tag,
    output logic                     out_valid,
    output logic [30:0]              out_mant,
    output logic signed [10:0]       out_re,
    output logic [3:0]               out_tag
);

    localparam int unsigned LOG_LAT = 8;
    localparam int unsigned EXP_LAT = 10;

    logic               in_valid_q;
    logic               in_sign_q;
    logic signed [10:0] in_ve_q;
    logic [3:0]         in_tag_q;
    logic [63:0]        x_q;
    logic [31:0]        L0;

    always_ff @(posedge clk) begin
        if (clr) begin
            in_valid_q <= 1'b0;
            in_sign_q  <= 1'b0;
            in_ve_q    <= 11'sd0;
            in_tag_q   <= 4'd0;
            x_q        <= 64'd1;
        end else begin
            in_valid_q <= in_valid;
            in_sign_q  <= in_sign;
            in_ve_q    <= in_ve;
            in_tag_q   <= in_tag;
            x_q        <= {24'd0, 40'(in_vm)};
        end
    end

    log2_q24 u_log (.clk(clk), .x(x_q), .y(L0));

    logic               sg_d  [0:LOG_LAT-1];
    logic               v_d   [0:LOG_LAT-1];
    logic signed [10:0] ve_d  [0:LOG_LAT-1];
    logic [3:0]         tag_d [0:LOG_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < LOG_LAT; k++) begin
                sg_d[k]  <= 1'b0;
                v_d[k]   <= 1'b0;
                ve_d[k]  <= 11'sd0;
                tag_d[k] <= 4'd0;
            end
        end else begin
            sg_d[0]  <= in_sign_q;
            v_d[0]   <= in_valid_q;
            ve_d[0]  <= in_ve_q;
            tag_d[0] <= in_tag_q;
            for (int k = 1; k < LOG_LAT; k++) begin
                sg_d[k]  <= sg_d[k-1];
                v_d[k]   <= v_d[k-1];
                ve_d[k]  <= ve_d[k-1];
                tag_d[k] <= tag_d[k-1];
            end
        end
    end

    // Stage A: register the Q24 logarithm plus exponent.
    logic signed [39:0] L24_q;
    logic               sg_q;
    logic               v_a_q;
    logic [3:0]         tag_a_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            L24_q   <= 40'sd0;
            sg_q    <= 1'b0;
            v_a_q   <= 1'b0;
            tag_a_q <= 4'd0;
        end else begin
            L24_q   <= 40'(L0) + (40'(ve_d[LOG_LAT-1]) <<< 24);
            sg_q    <= sg_d[LOG_LAT-1];
            v_a_q   <= v_d[LOG_LAT-1];
            tag_a_q <= tag_d[LOG_LAT-1];
        end
    end

    // Stage B: half-power signed shift.
    logic signed [39:0] yh_q;
    logic               v_b_q;
    logic [3:0]         tag_b_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            yh_q    <= 40'sd0;
            v_b_q   <= 1'b0;
            tag_b_q <= 4'd0;
        end else begin
            yh_q    <= sg_q ? (L24_q >>> 1) : ((-L24_q) >>> 1);
            v_b_q   <= v_a_q;
            tag_b_q <= tag_a_q;
        end
    end

    // Stage C: exp2 key and result exponent.
    logic signed [39:0] ioct_c;
    logic [39:0]        frac_c;
    logic [31:0]        kk_c;
    logic signed [10:0] re_c;
    always_comb begin
        ioct_c = yh_q >>> 24;
        frac_c = 40'(yh_q - (ioct_c <<< 24));
        kk_c   = 32'((40'd1 << 24) - frac_c) >> 8;
        re_c   = 11'(ioct_c) - 11'sd29;
    end

    logic [31:0]        kk_q;
    logic signed [10:0] re_q;
    logic               v_c_q;
    logic [3:0]         tag_c_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            kk_q    <= 32'd0;
            re_q    <= 11'sd0;
            v_c_q   <= 1'b0;
            tag_c_q <= 4'd0;
        end else begin
            kk_q    <= kk_c;
            re_q    <= re_c;
            v_c_q   <= v_b_q;
            tag_c_q <= tag_b_q;
        end
    end

    logic [30:0] mant_w;
    exp2_neg_pipe u_exp (.clk(clk), .clr(clr), .k(kk_q), .e(mant_w));

    // Output alignment for the exponential pipe.
    logic signed [10:0] re_d [0:EXP_LAT-1];
    logic [3:0]         tag_d_o [0:EXP_LAT-1];
    logic               v_d_o   [0:EXP_LAT-1];
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < EXP_LAT; k++) begin
                re_d[k]    <= 11'sd0;
                tag_d_o[k] <= 4'd0;
                v_d_o[k]   <= 1'b0;
            end
        end else begin
            re_d[0]    <= re_q;
            tag_d_o[0] <= tag_c_q;
            v_d_o[0]   <= v_c_q;
            for (int k = 1; k < EXP_LAT; k++) begin
                re_d[k]    <= re_d[k-1];
                tag_d_o[k] <= tag_d_o[k-1];
                v_d_o[k]   <= v_d_o[k-1];
            end
        end
    end

    assign out_valid = v_d_o[EXP_LAT-1];
    assign out_mant  = mant_w;
    assign out_re    = re_d[EXP_LAT-1];
    assign out_tag   = tag_d_o[EXP_LAT-1];

endmodule
