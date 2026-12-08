// acc48.sv
//
// One building block: the layer accumulator. It adds ONE aligned term into a 48-bit register every cycle.
// It is the only block with a clock, it has no multiplier and no DSP slice.
//
// WHERE IT SITS. `align_shift` brings one term to the point of the layer. This block sums those terms. One
// output element of a layer is built from as many terms as there are blocks along K, which is 49 for layer 1
// of the 784-wide input, so a 49-cycle accumulate is one output element.
//
// WHY 48 BITS AND A FIXED POINT. Spec section 5.7: one width for the whole engine and one binary point per
// layer, so rounding happens once per output value and not once per add. Adding in a fixed point costs no
// rounding at all.
//
// TWO SIMPLIFICATIONS AGAINST THE FIRST VERSION OF THIS FILE, both from Dzemo.
//   1. THERE IS NO ASYNCHRONOUS RESET. An FPGA flip flop powers up at zero by the global set and reset that
//      the configuration applies, so the register needs no reset port at all for power up.
//   2. THERE IS ONE CLEAR, NOT A RESET AND A CLEAR. Both did the same thing to this register, so they are now
//      one signal, and it drives the flip flop's own synchronous reset input, which costs no LUT.
//      The register also uses the flip flop's own clock enable, so `en` costs no LUT either.
//
// SATURATION, WHICH IS THE RULE THE SPEC RECOMMENDS (section 11). An add that leaves the 48-bit range holds
// the rail instead of wrapping. The rail is chosen by the sign of the term, because an overflow can only
// happen when both addends carry the same sign.
//
// WHY THE OVERFLOW IS TWO LUT6 AND NOT AN EXTRA ADDER BIT. A sum that needs 49 bits has a bit 48 that differs
// from bit 47. Computing that bit costs one extra position on the carry chain. The same condition read from
// the operand signs costs two LUT6: the addends agree in sign, and the result does not.
`timescale 1ns/1ps

module acc48
  import fpg4_pkg::*;
(
    input  logic                    clk,  // the clock of the datapath
    input  logic                    clr,  // clear the register, so a new output element starts at zero
    input  logic                    en,   // accumulate this term, 0 holds the register
    input  logic signed [ACC_W-1:0] a,    // the aligned term from align_shift
    output logic signed [ACC_W-1:0] acc,  // the running sum
    output logic                    ovf   // 1 means the add now on the input is being clamped
);

    logic signed [ACC_W-1:0] sum;
    logic        [ACC_W-1:0] rail;
    logic        [ACC_W-1:0] d_in;

    assign sum  = acc + a;
    assign ovf  = (acc[ACC_W-1] == a[ACC_W-1]) && (sum[ACC_W-1] != a[ACC_W-1]);
    assign rail = a[ACC_W-1] ? {1'b1, {(ACC_W-1){1'b0}}} :   // the most negative value
                               {1'b0, {(ACC_W-1){1'b1}}};   // the largest positive value

    // A CLEAR AND A TERM ON THE SAME CLOCK MEANS "THROW AWAY THE SUM AND KEEP THE TERM". Until build 96 that could not
    // happen: the walk left one dead clock between the last block of an output element and the first block of the next,
    // so the clear always had a clock of its own. Removing that clock puts the next element's first block on the very
    // clock the register clears, and a clear that wins throws that block away: measured on silicon's own benches, every
    // output element after the first came out one block short, which is why element nought was right and all the rest
    // were low.
    //
    // The fix costs no LUT and no depth. `ovf ? rail : sum` was one LUT per bit; `clear ? a : (ovf ? rail : sum)` has six
    // inputs (a, rail, sum, ovf, clr, en) so it is still ONE LUT6 per bit, and the clear that arrives on its own still
    // drives the flip flop's own reset, which costs nothing at all.
    assign d_in = (clr && en) ? a : (ovf ? rail : sum);

    always_ff @(posedge clk) begin
        if (clr && !en)   acc <= '0;
        else if (en)      acc <= d_in;
    end

endmodule
