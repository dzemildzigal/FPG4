// out_path64.sv
//
// THE 64-LANE READ-OUT. One request produces all 64 activated answers.
//
// Input: 64 accumulators and 64 biases, all valid on the request clock.
// Output: 64 answers after two pipeline clocks (sum register, then saturate + ReLU register).
// Throughput: one full 64-lane row every clock.
//
// Arithmetic is the existing `do_lane` rule: 49-bit signed add, saturate on overflow, optional ReLU.
// This block has no shared arithmetic and no serial group counter.
`timescale 1ns/1ps

module out_path64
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
    output logic signed [ACC_W-1:0] o_data[LANES]
);

    function automatic logic signed [ACC_W:0] add_lane(
        input logic signed [ACC_W-1:0] a,
        input logic signed [ACC_W-1:0] b
    );
        add_lane = {a[ACC_W-1], a} + {b[ACC_W-1], b};
    endfunction

    function automatic logic signed [ACC_W-1:0] act_lane(
        input logic signed [ACC_W:0] sum,
        input logic relu
    );
        logic signed [ACC_W-1:0] sat;
        logic ovf, neg;
        ovf = sum[ACC_W] ^ sum[ACC_W-1];
        if (ovf) sat = {sum[ACC_W], {(ACC_W-1){~sum[ACC_W]}}};
        else     sat = sum[ACC_W-1:0];
        neg = relu && sat[ACC_W-1];
        act_lane = sat & {ACC_W{~neg}};
    endfunction

    // Stage one: 64 parallel 49-bit sums.
    logic                    v1;
    logic [AW-1:0]           a1;
    logic                    r1;
    logic signed [ACC_W:0]   sum1[LANES];
    // Stage two: saturate and activate from the registered sums.
    always_ff @(posedge clk) begin
        if (clr) begin
            v1 <= 1'b0;
            a1 <= '0;
            r1 <= 1'b0;
            o_valid <= 1'b0;
            o_addr  <= '0;
            for (int k = 0; k < LANES; k++) begin
                sum1[k] <= '0;
                o_data[k] <= '0;
            end
        end else begin
            v1 <= req;
            if (req) begin
                a1 <= req_addr;
                r1 <= relu_en;
                for (int k = 0; k < LANES; k++) sum1[k] <= add_lane(acc[k], bias[k]);
            end

            o_valid <= v1;
            if (v1) begin
                o_addr <= a1;
                for (int k = 0; k < LANES; k++) o_data[k] <= act_lane(sum1[k], r1);
            end
        end
    end

endmodule
