`timescale 1ns/1ps
// opt_shift_bank: LANES independent shift pipelines on one shared valid.
// Each lane runs one opt_shift_pipe. All lanes sample and return together, so one
// request vector per clock returns one result vector per clock after the fixed pipeline latency.
module opt_shift_bank #(
    parameter int unsigned LANES = 8
)(
    input  logic               clk,
    input  logic               clr,
    input  logic               in_valid,
    input  logic [1:0]         in_mode [LANES],
    input  logic signed [63:0] in_v    [LANES],
    input  logic signed [8:0]  in_s    [LANES],
    input  logic [3:0]         in_tag  [LANES],
    output logic               out_valid,
    output logic signed [63:0] out_q   [LANES],
    output logic [3:0]         out_tag [LANES]
);
    logic lane_valid [LANES];
    genvar g;
    generate
        for (g = 0; g < LANES; g++) begin : g_lane
            opt_shift_pipe u_shift (
                .clk       (clk),
                .clr       (clr),
                .in_valid  (in_valid),
                .in_mode   (in_mode[g]),
                .in_v      (in_v[g]),
                .in_s      (in_s[g]),
                .in_tag    (in_tag[g]),
                .out_valid (lane_valid[g]),
                .out_q     (out_q[g]),
                .out_tag   (out_tag[g])
            );
        end
    endgenerate
    assign out_valid = lane_valid[0];
endmodule
