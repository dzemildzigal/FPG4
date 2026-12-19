// mag48.sv
//
// One building block: the magnitude of a signed 48 bit value. No clock, 48 LUT6.
//
// WHY IT EXISTS. Two blocks need the magnitude and only the magnitude: `payload_quant` quantizes a value and the
// sign goes into the payload code separately, and `amax16` takes the largest magnitude of a block. Writing the
// negation twice would let the two copies drift apart, so it lives here once.
//
// HOW THE NEGATION IS DONE. Two's complement of a negative number is `~v + 1`. On a fabric the `+1` is a carry
// chain of 48 cells, about 16 LUT6, and it is the whole cost of this block. `v = -2^47` has no positive
// counterpart, and it comes out as 2^47, which is the correct magnitude modulo the register.
`timescale 1ns/1ps

module mag48
  import fpg4_pkg::*;
(
    input  logic signed [ACC_W-1:0] v,      // a value at the point of its layer
    output logic        [ACC_W-1:0] mag     // |v|, unsigned
);

    // One conditional flip plus one carry-in: the sign bit flips every input bit and enters as the +1.
    logic [ACC_W-1:0] vx;
    assign vx  = ACC_W'(v) ^ {ACC_W{v[ACC_W-1]}};
    assign mag = vx + {{(ACC_W-1){1'b0}}, v[ACC_W-1]};

endmodule
