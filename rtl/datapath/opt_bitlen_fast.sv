`timescale 1ns/1ps
// opt_bitlen_fast: bit_length of a signed 64-bit integer in one clock.
// Same contract as opt_bitlen: done pulses when the result is valid.
// The result is 0 for zero, otherwise the position of the top set bit of the magnitude plus one.
module opt_bitlen_fast (
    input  logic               clk,
    input  logic               clr,
    input  logic               start,
    input  logic signed [63:0] v,
    output logic [6:0]         len,
    output logic               busy,
    output logic               done
);

    function automatic logic [6:0] bl64(input logic signed [63:0] x);
        logic [63:0] a;
        logic g32, g16, g8, g4, g2, g1;
        logic [31:0] w1;
        logic [15:0] w2;
        logic [7:0]  w3;
        logic [3:0]  w4;
        logic [1:0]  w5;
        a = x[63] ? (~$unsigned(x) + 64'd1) : $unsigned(x);
        g32 = |a[63:32]; w1 = g32 ? a[63:32] : a[31:0];
        g16 = |w1[31:16]; w2 = g16 ? w1[31:16] : w1[15:0];
        g8  = |w2[15:8];  w3 = g8  ? w2[15:8]  : w2[7:0];
        g4  = |w3[7:4];   w4 = g4  ? w3[7:4]   : w3[3:0];
        g2  = |w4[3:2];   w5 = g2  ? w4[3:2]   : w4[1:0];
        g1  = w5[1];
        if (a == 64'd0) bl64 = 7'd0;
        else bl64 = 7'd1 + (g32 ? 7'd32 : 7'd0) + (g16 ? 7'd16 : 7'd0)
                           + (g8  ? 7'd8  : 7'd0) + (g4  ? 7'd4  : 7'd0)
                           + (g2  ? 7'd2  : 7'd0) + (g1  ? 7'd1  : 7'd0);
    endfunction

    logic vld_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            len <= 7'd0;
            vld_q <= 1'b0;
        end else begin
            vld_q <= start;
            if (start) len <= bl64(v);
        end
    end
    assign done = vld_q;
    assign busy = start;
endmodule
