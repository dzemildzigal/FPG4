// out_path_row64.sv
//
// THE 64-LANE READ-OUT IN ONE CLOCK. One request produces all sixty-four bias-plus-
// accumulator sums on the same clock, with the row address and the rectifier flag.
//
// The block readout `out_path64` time-shares sixteen adders over four clocks, one
// 16-value block per clock. The wide row path keeps the raw 49-bit sums before
// activation so `collector_row64` can apply its own saturation and rectifier rule.
// One request every clock is legal; the pipeline has a fixed latency of one clock.
`timescale 1ns/1ps

module out_path_row64
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 8,
    parameter int unsigned LANES = 64
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    relu_en,
    input  logic                    req,
    input  logic [AW-1:0]           req_addr,
    input  logic signed [ACC_W-1:0] bias[LANES],
    input  logic signed [ACC_W-1:0] acc[LANES],
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr,
    output logic                    o_relu,
    output logic signed [ACC_W:0]   o_sum[LANES]
);

    logic signed [ACC_W:0] sum_c[LANES];
    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            sum_c[k] = {acc[k][ACC_W-1], acc[k]} + {bias[k][ACC_W-1], bias[k]};
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            o_valid <= 1'b0;
            o_addr  <= '0;
            o_relu  <= 1'b0;
            for (int k = 0; k < LANES; k++) o_sum[k] <= '0;
        end else begin
            o_valid <= req;
            if (req) begin
                o_addr <= req_addr;
                o_relu <= relu_en;
                for (int k = 0; k < LANES; k++) o_sum[k] <= sum_c[k];
            end
        end
    end

endmodule
