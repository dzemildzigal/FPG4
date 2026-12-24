`timescale 1ns/1ps

// opt_pair_buf: delay one half-block beat stream by two clocks and hold the first half.
//
// The optimizer block has sixteen elements. This stream carries eight elements per beat, so one
// block is two consecutive beats: ph = 0 is elements 0..7 and ph = 1 is elements 8..15.
// `pair_a` is the stored first half while `pair_v` marks the second half, so a reduction stage
// can combine both halves and register one block value. `dout` is the same beat stream delayed
// by two clocks, so the block value and both beats arrive at the next stage together.
module opt_pair_buf #(
    parameter int unsigned W = 1
)(
    input  logic         clk,
    input  logic         clr,
    input  logic         valid,
    input  logic         ph,
    input  logic [W-1:0] din,
    output logic [W-1:0] dout,
    output logic         dout_valid,
    output logic         dout_ph,
    output logic         pair_v,
    output logic [W-1:0] pair_a
);

    logic [W-1:0] slot0;
    logic [W-1:0] slot1;
    logic         v1, v2;
    logic         p1, p2;

    always_ff @(posedge clk) begin
        if (clr) begin
            v1 <= 1'b0;
            v2 <= 1'b0;
            p1 <= 1'b0;
            p2 <= 1'b0;
        end else begin
            v1 <= valid;
            v2 <= v1;
            p1 <= ph;
            p2 <= p1;
        end
    end

    always_ff @(posedge clk) begin
        if (valid && !ph) slot0 <= din;
        if (valid &&  ph) slot1 <= din;
    end

    assign pair_v     = valid && ph;
    assign pair_a     = slot0;
    assign dout_valid = v2;
    assign dout_ph    = p2;
    assign dout       = p2 ? slot1 : slot0;

endmodule
