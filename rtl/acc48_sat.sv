// acc48_sat.sv  (a measured variant, not the shipped block)
//
// The same accumulator, with saturate instead of wrap. Spec section 11 lists saturate-and-count as the
// recommendation for the open overflow decision, so this file exists to put a number on what that decision
// costs: one 48-bit mux plus a comparator, and nothing else changes.
`timescale 1ns/1ps

module acc48_sat
  import fpg4_pkg::*;
(
    input  logic                    clk,
    input  logic                    rst,
    input  logic                    clr,
    input  logic                    en,
    input  logic signed [ACC_W-1:0] a,
    output logic signed [ACC_W-1:0] acc,
    output logic                    ovf
);

    logic signed [ACC_W:0] sum;
    logic signed [ACC_W-1:0] next_acc;
    logic [ACC_W-1:0]        acc_max;
    logic [ACC_W-1:0]        acc_min;

    assign sum     = {{1{acc[ACC_W-1]}}, acc} + {{1{a[ACC_W-1]}}, a};
    assign ovf     = sum[ACC_W] ^ sum[ACC_W-1];
    assign acc_max = {1'b0, {(ACC_W-1){1'b1}}};            // the largest positive value, 2^47 - 1
    assign acc_min = {1'b1, {(ACC_W-1){1'b0}}};            // the most negative value, -2^47

    // On an overflow the sum is replaced by the rail in the direction of the sign of the sum. Without an
    // overflow the sum is taken as it is, so a non-overflowing add is unchanged.
    assign next_acc = !ovf        ? sum[ACC_W-1:0] :
                      (sum[ACC_W] ? acc_min : acc_max);

    always_ff @(posedge clk or posedge rst) begin
        if (rst)       acc <= '0;
        else if (clr)  acc <= '0;
        else if (en)   acc <= next_acc;
    end

endmodule
