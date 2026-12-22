`timescale 1ns/1ps

// opt_shift_pipe: one-request-per-clock wrapper around opt_shift_fast with valid and tag.
//
// opt_shift_fast updates q three clocks after it samples start. This wrapper delays the valid and tag
// by four registers so out_valid, out_q and out_tag line up during the same cycle. Requests can be
// issued every clock; responses return every clock after the fixed pipeline latency.

module opt_shift_pipe (
    input  logic               clk,
    input  logic               clr,
    input  logic               in_valid,
    input  logic [1:0]         in_mode,
    input  logic signed [63:0] in_v,
    input  logic signed [8:0]  in_s,
    input  logic [3:0]         in_tag,
    output logic               out_valid,
    output logic signed [63:0] out_q,
    output logic [3:0]         out_tag
);

    logic signed [63:0] sh_q;
    logic               sh_busy, sh_done;

    opt_shift_fast u_sh (
        .clk(clk), .clr(clr), .start(in_valid), .mode(in_mode),
        .v(in_v), .s(in_s), .q(sh_q), .busy(sh_busy), .done(sh_done));

    logic       v1_q, v2_q, v3_q, v4_q;
    logic [3:0] t1_q, t2_q, t3_q, t4_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            v1_q <= 1'b0;
            v2_q <= 1'b0;
            v3_q <= 1'b0;
            v4_q <= 1'b0;
            t1_q <= 4'd0;
            t2_q <= 4'd0;
            t3_q <= 4'd0;
            t4_q <= 4'd0;
        end else begin
            v1_q <= in_valid;
            v2_q <= v1_q;
            v3_q <= v2_q;
            v4_q <= v3_q;
            t1_q <= in_tag;
            t2_q <= t1_q;
            t3_q <= t2_q;
            t4_q <= t3_q;
        end
    end

    assign out_valid = v4_q;
    assign out_q     = sh_q;
    assign out_tag   = t4_q;

endmodule
