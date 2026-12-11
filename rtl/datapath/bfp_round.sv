`timescale 1ns/1ps

// bfp_round: a wide block sum stored at `mbits` per value, one power of two per block of sixteen rows.
//
// THIS IS NOT A BLOCK FLOATING POINT POINT LIKE THE ENCODER'S. The encoder finds its block maximum and takes the
// nearest scale; this one takes a POWER OF TWO step, so the block's maximum lands somewhere between 2^(mbits-2) and
// 2^(mbits-1) and not exactly at the top. That is what the reference's `quant_state` does, and the reference keeps it
// because a power of two needs no division and no reciprocal.
//
// THE ROUNDING IS HALF TO EVEN, `rhe_shift64`, and not the half-away rule the rest of the datapath uses. The two differ
// on the half cases only, which is one value in 2^s; the reference uses half to even here because `np.rint` does, and
// a formatter with the other rule would move one unit per half case.
//
// TWO PASSES. The first shift is by `bit_length(A) - (mbits-1)` where A is the block's largest magnitude. Rounding can
// carry a value past the top, so the reference re-tests the block maximum and shifts one more if it did: without that
// second test a stored `m` of all +32767 could wrap. The fixture has no such block, so the bench drives one.

module bfp_round
  import fpg4_pkg::*;
#(
    parameter int unsigned N  = 16,
    parameter int unsigned EW = 11,
    parameter int unsigned MW = 40          // the widest a stored mantissa gets: 16 for a weight, 40 for a bias
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 en,
    input  logic [6:0]           mbits,       // 16 for a weight, 40 for a bias
    input  logic signed [EW-1:0] ec,
    input  logic signed [63:0]   S[N],

    output logic signed [MW-1:0] mm[N],
    output logic signed [EW-1:0] me,
    output logic                 valid
);

    logic signed [63:0]  A;
    logic        [6:0]   s0;
    logic signed [63:0]  q0[N];
    logic                over;
    logic        [6:0]   s1;
    logic signed [63:0]  q1[N];
    logic signed [63:0]  cap;

    always_comb begin
        A = (S[0] < 0) ? -S[0] : S[0];
        for (int i = 1; i < N; i++) if (64'((S[i] < 0) ? -S[i] : S[i]) > 64'(A)) A = (S[i] < 0) ? -S[i] : S[i];
        s0  = (bl64(A) > (7'(mbits) - 7'd1)) ? (bl64(A) - (7'(mbits) - 7'd1)) : 7'd0;
        for (int i = 0; i < N; i++) q0[i] = rhe_shift64(S[i], s0);
        cap  = (64'sd1 << (mbits - 7'd1)) - 64'sd1;
        over = 1'b0;
        for (int i = 0; i < N; i++) if (((q0[i] < 0) ? -q0[i] : q0[i]) > cap) over = 1'b1;
        s1 = s0 + (over ? 7'd1 : 7'd0);
        for (int i = 0; i < N; i++) q1[i] = rhe_shift64(S[i], s1);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid <= 1'b0;
            me    <= '0;
            for (int i = 0; i < N; i++) mm[i] <= '0;
        end else begin
            valid <= en;
            if (en) begin
                me <= ec + EW'(s1);
                for (int i = 0; i < N; i++) mm[i] <= MW'(q1[i]);
            end
        end
    end

endmodule
