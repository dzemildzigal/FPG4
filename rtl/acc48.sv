// acc48.sv
//
// One building block: the layer accumulator. It adds ONE aligned term into a 48-bit register every cycle,
// so it is the only block so far with a clock. It has no multiplier, no DSP and no divider.
//
// WHERE IT SITS. `align_shift` brings one term to the point of the layer. This block sums those terms. One
// output element of a layer is built from as many terms as there are blocks along K, which is 49 for layer 1
// of the 784-wide input, so a 49-cycle accumulate is one output element.
//
// WHY 48 BITS AND A FIXED POINT. Spec section 5.7: one width for the whole engine, one binary point per
// layer, so the rounds happen once per output value and not once per add. Adding N terms in a fixed point
// costs no rounding at all. A float accumulator would round N times.
//
// THE OVERFLOW QUESTION, AND WHY THIS FILE DOES NOT ANSWER IT. Spec section 5.6 leaves overflow undefined
// and section 11 lists saturate-and-count as the recommendation, which is not a decision yet. So this block
// does the plain 48-bit sum, which wraps, and it EXPORTS the overflow as a flag on every add. Nothing is
// hidden and nothing is decided. When the decision lands, saturating is one mux, and acc48_sat.sv already
// holds that version and its measured cost.
//
// WHERE THE OVERFLOW COMES FROM. The sum is formed in 49 bits with both addends sign extended. A correct sum
// fits in 49 bits with bit 48 equal to bit 47, so bit 48 differing from bit 47 IS the overflow.
`timescale 1ns/1ps

module acc48
  import fpg4_pkg::*;
(
    input  logic                    clk,    // the only clock in the datapath so far
    input  logic                    rst,    // asynchronous reset of the register
    input  logic                    clr,    // start a new output element, so the sum begins at zero
    input  logic                    en,     // accumulate this term, 0 leaves the register alone
    input  logic signed [ACC_W-1:0] a,      // the aligned term from align_shift
    output logic signed [ACC_W-1:0] acc,    // the running sum
    output logic                    ovf     // 1 means the last add wrapped
);

    logic signed [ACC_W:0] sum;

    assign sum = {{1{acc[ACC_W-1]}}, acc} + {{1{a[ACC_W-1]}}, a};
    assign ovf = sum[ACC_W] ^ sum[ACC_W-1];

    always_ff @(posedge clk or posedge rst) begin
        if (rst)       acc <= '0;
        else if (clr)  acc <= '0;
        else if (en)   acc <= sum[ACC_W-1:0];
    end

endmodule
