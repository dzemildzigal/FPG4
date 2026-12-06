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
(
    input  logic        clk,
    input  logic        clr,    // 1 reloads the seed, one clock, synchronous
    input  logic        en,     // 1 advances the sequence by one state
    output logic [15:0] q       // the current draw
);

    localparam logic [15:0] SEED = 16'hACE1;    // any non zero value will do, this one is a tradition

    logic fb;
    assign fb = q[15] ^ q[13] ^ q[12] ^ q[10];

    always_ff @(posedge clk) begin
        if (clr)             q <= SEED;
        else if (en) begin
            if (q == 16'd0)  q <= SEED;         // the lock up guard
            else             q <= {q[14:0], fb};
        end
    end

endmodule
