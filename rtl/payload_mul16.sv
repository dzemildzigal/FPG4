// payload_mul16.sv
//
// THE LANE NO LONGER IMPORTS THIS BLOCK, as of 2026-11-29. It is the straightforward form of the same job and
// it stays as the reference that `payload_carry16` is measured against. Its own gate still runs.
//
// A bigger block that imports the smaller one. Sixteen payload pairs of one block go in, sixteen products
// come out. It has no logic of its own: it is sixteen copies of payload_mul, one per element of the block.
//
// Why sixteen: the block is the block of the format. The dot product of one weight block and one activation
// block is sixteen products that a later block adds together.
//
// Area: sixteen copies of ten LUT6. Nothing is shared, because sixteen pairs are multiplied at the same
// time.
`timescale 1ns/1ps

module payload_mul16
    import fpg4_pkg::*;
(
    input  payload_t a[BLOCK],   // the magnitude fields of sixteen payloads , all 4-bit values
    input  payload_t b[BLOCK],   // the magnitude field of other 16 payloads , all 4-bit values
    output prod_t    p[BLOCK]    // sixteen products, each 0 to 144,           all 8-bit values
);
    // make BLOCK instances of the payload_mul Module
    // slice the a and b because they are 4-bit payload_t into
    for (genvar i = 0; i < BLOCK; i++) begin : g_mul
        payload_mul u_mul (
            .a (a[i]),   // THE WHOLE 4-BIT CODE. payload_mul needs bit 3 for the sign
            .b (b[i]),
            .p (p[i])    // the signed product, 9 bits
        );
    end

endmodule
