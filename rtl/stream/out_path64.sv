// out_path64.sv
//
// THE 64-LANE READ-OUT, TIME-SHARED BY BLOCK. One request produces four 16-lane blocks of raw
// bias-plus-accumulator sums, one block per clock.
//
// Input: 64 accumulators and 64 biases, all valid on the request clock.
// Output: 16 signed 49-bit sums per clock, with the block number and the ReLU choice.
// Throughput: one full 64-lane row every four clocks (one block per clock), which is the rate
// the collector's block encoder consumes. The row is latched first, so a later request cannot
// change the values that are still being streamed.
//
// Saturation and ReLU are NOT applied here. The consumers apply `act_sat` or `act_low32` on
// their own narrow slice.
`timescale 1ns/1ps

module out_path64
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 8,
    parameter int unsigned LANES = 64,
    parameter int unsigned BLOCK = 16
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    relu_en,
    input  logic                    req,
    input  logic [AW-1:0]           req_addr,
    input  logic signed [ACC_W-1:0] bias[LANES],
    input  logic signed [ACC_W-1:0] acc[LANES],
    output logic                    o_valid,
    output logic [1:0]              o_block,
    output logic [AW-1:0]           o_addr,
    output logic                    o_relu,
    output logic signed [ACC_W:0]   o_sum[BLOCK]
);

    localparam int unsigned NBLK = LANES / BLOCK;

    function automatic logic signed [ACC_W:0] add_lane(
        input logic signed [ACC_W-1:0] a,
        input logic signed [ACC_W-1:0] b
    );
        add_lane = {a[ACC_W-1], a} + {b[ACC_W-1], b};
    endfunction

    logic                              active;
    logic [1:0]                        blk_q;
    logic [AW-1:0]                     addr_q;
    logic                              relu_q;
    logic signed [ACC_W-1:0]           acc_q[LANES];
    logic signed [ACC_W-1:0]           acc_sel[BLOCK];
    logic signed [ACC_W-1:0]           bias_sel[BLOCK];
    logic signed [ACC_W:0]             sum_c[BLOCK];

    always_comb begin
        unique case (blk_q)
            2'd0: for (int i = 0; i < BLOCK; i++) begin
                acc_sel[i]  = acc_q[i];
                bias_sel[i] = bias[i];
            end
            2'd1: for (int i = 0; i < BLOCK; i++) begin
                acc_sel[i]  = acc_q[BLOCK + i];
                bias_sel[i] = bias[BLOCK + i];
            end
            2'd2: for (int i = 0; i < BLOCK; i++) begin
                acc_sel[i]  = acc_q[2*BLOCK + i];
                bias_sel[i] = bias[2*BLOCK + i];
            end
            default: for (int i = 0; i < BLOCK; i++) begin
                acc_sel[i]  = acc_q[3*BLOCK + i];
                bias_sel[i] = bias[3*BLOCK + i];
            end
        endcase
        for (int i = 0; i < BLOCK; i++) sum_c[i] = add_lane(acc_sel[i], bias_sel[i]);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            active  <= 1'b0;
            blk_q   <= 2'd0;
            addr_q  <= '0;
            relu_q  <= 1'b0;
            o_valid <= 1'b0;
            o_block <= 2'd0;
            o_addr  <= '0;
            o_relu  <= 1'b0;
            for (int i = 0; i < BLOCK; i++) o_sum[i] <= '0;
            for (int k = 0; k < LANES; k++) acc_q[k] <= '0;
        end else begin
            o_valid <= active;
            if (active) begin
                o_block <= blk_q;
                o_addr  <= addr_q;
                o_relu  <= relu_q;
                for (int i = 0; i < BLOCK; i++) o_sum[i] <= sum_c[i];
                if (blk_q == 2'(NBLK - 1)) begin
                    active <= 1'b0;
                    blk_q  <= 2'd0;
                end else begin
                    blk_q <= blk_q + 2'd1;
                end
            end
            if (req) begin
                active <= 1'b1;
                blk_q  <= 2'd0;
                addr_q <= req_addr;
                relu_q <= relu_en;
                for (int k = 0; k < LANES; k++) acc_q[k] <= acc[k];
            end
        end
    end

endmodule
