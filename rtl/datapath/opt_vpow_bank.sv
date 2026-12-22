`timescale 1ns/1ps

// opt_vpow_bank: LANES independent paired half-power requests per clock.
//
// A vector optimizer stream carries several (vm, ve) pairs each clock. Each bank lane
// owns one opt_vpow_dual pipeline, so the bank accepts one vector every clock with fixed
// latency and no internal stall. With LANES=6 the result stream is 6 * 84 = 504 bits per
// clock, 15.750 GB/s at 250 MHz.

module opt_vpow_bank
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 6
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     in_valid,
    input  logic [39:0]              in_vm [LANES],
    input  logic signed [10:0]       in_ve [LANES],
    input  logic [3:0]               in_tag [LANES],
    output logic                     out_valid,
    output logic [30:0]              out_mant_inv [LANES],
    output logic signed [10:0]       out_re_inv [LANES],
    output logic [30:0]              out_mant_sq [LANES],
    output logic signed [10:0]       out_re_sq [LANES],
    output logic [3:0]               out_tag [LANES]
);

    logic lane_valid [LANES];

    generate
        for (genvar g = 0; g < LANES; g++) begin : g_lane
            opt_vpow_dual u_dual (
                .clk(clk), .clr(clr),
                .in_valid(in_valid),
                .in_vm(in_vm[g]),
                .in_ve(in_ve[g]),
                .in_tag(in_tag[g]),
                .out_valid(lane_valid[g]),
                .out_mant_inv(out_mant_inv[g]),
                .out_re_inv(out_re_inv[g]),
                .out_mant_sq(out_mant_sq[g]),
                .out_re_sq(out_re_sq[g]),
                .out_tag(out_tag[g]));
        end
    endgenerate

    assign out_valid = lane_valid[0];

endmodule
