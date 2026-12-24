`timescale 1ns/1ps

// opt_shift_pipe: one-request-per-clock wrapper around opt_shift_fast with valid and tag.
//
// One input register stage separates the caller's request mux from the stage A barrel shifter and
// sticky logic. opt_shift_fast updates q six clocks after it samples start. The wrapper delays the
// valid and tag by seven registers total so out_valid, out_q and out_tag line up during the same
// cycle. Requests can be issued every clock; responses return every clock after the fixed latency.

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

    // Input register stage: break the caller request mux path before the barrel shifter.
    logic               in_valid_q;
    logic [1:0]         in_mode_q;
    logic signed [63:0] in_v_q;
    logic signed [8:0]  in_s_q;
    logic [3:0]         in_tag_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            in_valid_q <= 1'b0;
            in_mode_q  <= 2'd0;
            in_v_q     <= 64'sd0;
            in_s_q     <= 9'sd0;
            in_tag_q   <= 4'd0;
        end else begin
            in_valid_q <= in_valid;
            in_mode_q  <= in_mode;
            in_v_q     <= in_v;
            in_s_q     <= in_s;
            in_tag_q   <= in_tag;
        end
    end

    opt_shift_fast u_sh (
        .clk(clk), .clr(clr), .start(in_valid_q), .mode(in_mode_q),
        .v(in_v_q), .s(in_s_q), .q(sh_q), .busy(sh_busy), .done(sh_done));

    logic       v1_q, v2_q, v3_q, v4_q, v5_q, v6_q;
    logic [3:0] t1_q, t2_q, t3_q, t4_q, t5_q, t6_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            v1_q <= 1'b0;
            v2_q <= 1'b0;
            v3_q <= 1'b0;
            v4_q <= 1'b0;
            v5_q <= 1'b0;
            v6_q <= 1'b0;
            t1_q <= 4'd0;
            t2_q <= 4'd0;
            t3_q <= 4'd0;
            t4_q <= 4'd0;
            t5_q <= 4'd0;
            t6_q <= 4'd0;
        end else begin
            v1_q <= in_valid_q;
            v2_q <= v1_q;
            v3_q <= v2_q;
            v4_q <= v3_q;
            v5_q <= v4_q;
            v6_q <= v5_q;
            t1_q <= in_tag_q;
            t2_q <= t1_q;
            t3_q <= t2_q;
            t4_q <= t3_q;
            t5_q <= t4_q;
            t6_q <= t5_q;
        end
    end

    assign out_valid = v6_q;
    assign out_q     = sh_q;
    assign out_tag   = t6_q;

endmodule
