`timescale 1ns/1ps

// db_acc: the bias gradient, sixteen exact column sums beside the gradient-down pass.
//
// WHAT IT IS. `db[j]` is the sum of `dZ[image][j]` over the batch. `fixp_train.backward_fp4` computes it as
// `fit_bits(dz.sum(axis=0), pdz)`, the column sum of the UNROUNDED gradient, and `python/db_vectors.py` measures that
// this sum fits forty bits with NO SHIFT at every layer of this model (29, 20 and 21 bits over 128 images). So the
// reference's answer is the exact integer sum, and this block reproduces it bit for bit. Nothing here quantises.
//
// WHY IT COSTS NO MEMORY READ AND NO CLOCK. The gradient-down pass already reads one image's whole class vector, sixteen
// classes at a time, out of the tile store's column port. That single record is both `dA`'s operand and this block's
// next addend, so the bias gradient rides the pass that is already running.
//
// WHY IT SATURATES AND COUNTS. The container is forty bits and the measured widest is twenty nine, so the clamp can
// never fire on this model. A block that cannot fail is a block nobody checks, so the flag and the counter exist for
// the case the model changes, and `tb_db_acc` drives them deliberately in both directions (faults 104 and 105: an
// output that is declared and never read is a port that reads Z for a whole run, and a flag must travel in the
// register that carries the answer it describes).
//
// AND IT COUNTS ITS RECORDS. A run of nought additions and a run of a hundred and twenty eight leave the same sums if
// the caller never started it. `records` is the number that says the run happened at all (fault 118).

module db_acc
  import fpg4_pkg::*;
#(
    parameter int unsigned N = 16,        // one record's values, the tile store's column width
    parameter int unsigned W = 40         // the accumulator's width, signed
)(
    input  logic                        clk,
    input  logic                        clr,

    // ONE RUN: `start` takes the sums and the counters back to nought
    input  logic                        start,

    // ONE ADDEND PER CLOCK
    input  logic                        add_en,
    input  logic signed [W-1:0]         add_vec[N],

    // THE ANSWER, live, and the two things that say whether to believe it
    output logic signed [W-1:0]         sum[N],
    output logic [31:0]                 records,
    output logic [31:0]                 sat
);

    // THE BOUNDS ARE SIGNED PARAMETERS (fault 103). A concatenation is unsigned, so a bound written as `{1'b0, ...}`
    // inside a comparison makes both operands unsigned and the test holds always or never.
    localparam logic signed [W-1:0] ACC_MAX = (1 << (W-1)) - 1;
    localparam logic signed [W-1:0] ACC_MIN = -(1 << (W-1));

    // A SUM IS ONE BIT WIDER THAN ITS CONTAINER. Two W-bit numbers add into W+1 bits, and the clamp happens there, before
    // the answer is narrowed. Each operand goes into a SIGNED wire first, so the addition is signed whatever the
    // caller's expression was (fault 103).
    logic signed [W:0] wide[N];

    // THE SATURATION COUNT IS SUMMED COMBINATIONALLY AND ADDED ONCE. A `sat <= sat + 1` inside the sixteen-iteration
    // loop below reads the same old value sixteen times and the last write wins, so sixteen clamps counted as one. That
    // is fault 98 in `grad_relu` exactly, and this block made the same mistake in the same week.
    logic [4:0] n_sat;

    always_comb begin
        n_sat = 5'd0;
        for (int i = 0; i < N; i++) begin
            wide[i] = (W+1)'(sum[i]) + (W+1)'(add_vec[i]);
            if (wide[i] > (W+1)'(ACC_MAX) || wide[i] < (W+1)'(ACC_MIN)) n_sat = n_sat + 5'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (clr || start) begin
            for (int i = 0; i < N; i++) sum[i] <= '0;
            records <= 32'd0;
            sat     <= 32'd0;
        end else if (add_en) begin
            records <= records + 32'd1;
            sat     <= sat + 32'(n_sat);
            for (int i = 0; i < N; i++) begin
                if (wide[i] > (W+1)'(ACC_MAX))       sum[i] <= ACC_MAX;
                else if (wide[i] < (W+1)'(ACC_MIN))  sum[i] <= ACC_MIN;
                else                                 sum[i] <= W'(wide[i]);
            end
        end
    end

endmodule
