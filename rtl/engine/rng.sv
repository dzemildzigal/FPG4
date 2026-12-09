// rng.sv
//
// One building block: the random number generator, a sixteen bit linear feedback shift register.
//
// WHERE IT SITS. `payload_quant` needs a random draw to round a value up instead of to the nearest code, which
// is stochastic rounding, the mechanism of ADR-034 for the backward pass. This block produces one new sixteen
// bit number per enable, and the same sequence in every power on and every simulation.
//
// WHAT A LINEAR FEEDBACK SHIFT REGISTER IS. A register that shifts left by one place per clock, where the bit
// that enters at the bottom is an exclusive or of four of the existing bits. With the right four bits the
// sequence of states visits every non zero value before it repeats, which is 65535 states here, and the
// polynomial of this one is x^16 + x^14 + x^13 + x^11 + 1, a maximal polynomial of degree sixteen.
//
// THE ONE TRAP. An exclusive or shift register can never leave the all zero state, because zero xor zero stays
// zero. A register that powers up at zero would therefore produce zero for ever, and the quantizer would round
// up never. Two defences: the clear value is not zero, and a state of zero is reloaded on the next enable.
//
// COST: sixteen flip flops and three LUT6.
`timescale 1ns/1ps

module rng
  import fpg4_pkg::*;
#(
    // THE SEED IS A PARAMETER, NOT A CONSTANT, AND THAT IS WHAT MAKES BIT IDENTITY POSSIBLE. Python derives two
    // streams from the run seed: `[seed, 1]` for the backward pass and `[seed, 9]` for the weight store, and both go
    // through the same mixing in `python/bitsrng.py`. The host computes the same two 16 bit values and writes them
    // into two registers, and each run latches one. Without a seed on this module the two sides cannot agree on a
    // sequence, and a training step on the fabric could not be compared with a training step in Python.
    //
    // THE DEFAULT IS THE OLD CONSTANT, so a build that does not override it behaves exactly as before.
    parameter logic [15:0] SEED = 16'hACE1,
    // HOW MANY STATES THE REGISTER ADVANCES PER DRAW. One is what Python models; four leaves a lag-1 correlation of
    // 0.0625 between consecutive draws instead of 0.50, and costs three more exclusive-or levels in one clock. The
    // draws of one block are compared once each, so the lag is the only property that moves, and four is the value
    // the L10 measurement supports.
    parameter int          STEP = 1
)(
    input  logic        clk,
    input  logic        clr,    // 1 reloads the seed, one clock, synchronous
    // THE SEED IS A PORT SO THE HOST CAN SET IT. Python derives `[seed, 1]` for the backward pass and `[seed, 9]` for
    // the weight store; the host computes the same two values and writes them into two registers, and the run latches
    // one. A zero seed falls back to the constant, because a register at zero can never leave it.
    input  logic [15:0] seed,
    input  logic        en,     // 1 advances the sequence by STEP states
    output logic [15:0] q       // the current draw
);



    // STEP STATES IN ONE CLOCK, which is a chain of STEP exclusive-ors and no extra state. The generate keeps STEP=1
    // falling back to exactly the line that was here before, so a build that does not ask for more pays nothing.
    function automatic logic [15:0] advance(input logic [15:0] x);
        logic fb;
        fb = x[15] ^ x[13] ^ x[12] ^ x[10];
        return {x[14:0], fb};
    endfunction

    logic [15:0] s0, s1, s2, s3, nxt;

    assign s0 = advance(q);
    assign s1 = advance(s0);
    assign s2 = advance(s1);
    assign s3 = advance(s2);

    always_comb begin
        unique case (STEP)
            1:       nxt = s0;
            2:       nxt = s1;
            4:       nxt = s3;
            default: nxt = s3;
        endcase
    end

    logic [15:0] seed_load;
    assign seed_load = (seed == 16'd0) ? SEED : seed;

    always_ff @(posedge clk) begin
        if (clr)             q <= seed_load;
        else if (en) begin
            if (q == 16'd0)  q <= seed_load;    // the lock up guard
            else             q <= nxt;
        end
    end

endmodule
