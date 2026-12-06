`timescale 1ns/1ps

// ReLU: KEEP THE POSITIVE VALUES, ZERO THE REST.
//
// This is the non-linear step that turns a GEMM engine into an MLP engine. It sits after the bias add, so the value
// it looks at is the whole output element `a*x + b`, and not a partial sum.
//
// WHY IT HAS AN ENABLE AND NO PARAMETER. The engine is built once and the user picks the personality at run time,
// the same way the optimizer rules are picked. `docs/vision.md` section 2. With `en` low this block costs nothing
// and the datapath is a plain GEMM, which is what a backward pass and a partial sum reader both need.
//
// WHAT ZERO MEANS HERE. The payload grid has a zero code, and the scale of the block is untouched, so a zero output
// re-encodes to a real zero and not to the smallest payload code. That is why the encoder needs no special case.
//
// COST. One AND gate per bit after the sign is inverted once. Four lanes of forty eight bits is about sixty four
// LUT6 measured in build 58, and not one flip flop, because the register after it already existed.

module relu
  import fpg4_pkg::*;
#(
    parameter int unsigned W = ACC_W
)(
    input  logic                en,     // high: keep positive values only. low: pass the value through
    input  logic signed [W-1:0] d,
    output logic signed [W-1:0] q
);

    // ONE TERM, NOT ONE MUX PER BIT. `neg` is the only thing that decides, so every bit is a plain AND with the same
    // control: `q[i] = d[i] & ~neg`. That is cheaper than a two to one mux per bit and it is the same function.
    logic neg;
    assign neg = en && d[W-1];

    assign q = d & {W{~neg}};

endmodule
