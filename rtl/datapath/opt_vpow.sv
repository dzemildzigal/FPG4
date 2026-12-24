`timescale 1ns/1ps

// opt_vpow: one stream of v_pow_half requests, one per clock.
//
// This is v_pow_half with N=1 and a tag pipeline. It uses one log2_q24 and one exp2_neg. The
// tables and arithmetic are the same as v_pow_half: sign=0 gives r = 1/sqrt(v), sign=1 gives
// sqrt(v). The mantissa and exponent leave together with the tag one clock after the log pipeline.

module opt_vpow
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

    logic [63:0] x;
    logic [31:0] L0;
    always_comb x = (in_vm == '0) ? 64'd1 : 64'(in_vm);

    log2_q24 u_log (.clk(clk), .x(x), .y(L0));

    logic              sg_d [0:LOG_LAT-1];
    logic              v_d  [0:LOG_LAT-1];
    logic signed [10:0] ve_d [0:LOG_LAT-1];
    logic [3:0]        tag_d[0:LOG_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < LOG_LAT; k++) begin
                sg_d[k]  <= 1'b0;
                v_d[k]   <= 1'b0;
                ve_d[k]  <= 11'sd0;
                tag_d[k] <= 4'd0;
            end
        end else begin
            sg_d[0]  <= in_sign;
            v_d[0]   <= in_valid;
            ve_d[0]  <= in_ve;
            tag_d[0] <= in_tag;
            for (int k = 1; k < LOG_LAT; k++) begin
                sg_d[k]  <= sg_d[k-1];
                v_d[k]   <= v_d[k-1];
                ve_d[k]  <= ve_d[k-1];
                tag_d[k] <= tag_d[k-1];
            end
        end
    end

    logic signed [39:0] L24_c, yh_c, ioct_c;
    logic [39:0]        frac_c;
    logic [31:0]        kk_c;
    logic [30:0]        mant_c;
    logic signed [10:0] re_c;

    always_comb begin
        L24_c  = 40'(L0) + (40'(ve_d[LOG_LAT-1]) <<< 24);
        yh_c   = sg_d[LOG_LAT-1] ? (L24_c >>> 1) : ((-L24_c) >>> 1);
        ioct_c = yh_c >>> 24;
        frac_c = 40'(yh_c - (ioct_c <<< 24));
        kk_c   = 32'((40'd1 << 24) - frac_c) >> 8;
        re_c   = 11'(ioct_c) - 11'sd29;
    end

    exp2_neg u_exp (.k(kk_c), .e(mant_c));

    always_ff @(posedge clk) begin
        if (clr) begin
            out_valid <= 1'b0;
            out_mant  <= 31'd0;
            out_re    <= 11'sd0;
            out_tag   <= 4'd0;
        end else begin
            out_valid <= v_d[LOG_LAT-1];
            if (v_d[LOG_LAT-1]) begin
                out_mant <= mant_c;
                out_re   <= re_c;
                out_tag  <= tag_d[LOG_LAT-1];
            end
        end
    end

endmodule
