// scale_prod.sv
//
// One building block: it turns TWO 8-bit block scales into ONE scale product P. It has no clock, no DSP and
// no divider.
//
// WHY THIS IS NOT A MULTIPLIER. A scale is (1 + m/2^M) * 2^(e - bias). The product of two scales is
// therefore a product of two significands and a SUM of two exponents. The significands are tiny numbers:
//   UE6M2: m is 2 bits, so the significand is (4 + m) / 4, and (4+m) is at most 7
//   UE5M3: m is 3 bits, so the significand is (8 + m) / 8, and (8+m) is at most 15
// So the whole block is one 4-bit by 4-bit product plus one 6-bit add. Both live in LUT6 slices. There is
// nothing here for a DSP48E1 to do, and none is inferred.
//
// WHAT THE TWO OUTPUT FIELDS MEAN
//   x = (K + mA) * (K + mB), where K is 4 for UE6M2 and 8 for UE5M3. It is the significand of P, scaled by
//       K squared, so x is exact and needs no rounding.
//   y = eA + eB. It is the exponent of P before the format constant K0 is added, so it is a position and
//       not a value. Nothing shifts here. The shift happens where the term is aligned.
//
// THE NaN CODE. Code 255 means NaN in both formats and no legal scale is 255. A NaN on either side sets the
// nan output. The block does not invent a number for it, because the datapath above has to decide.
`timescale 1ns/1ps

module scale_prod
  import fpg4_pkg::*;
(
    input  scale_fmt_e fmt,     // which package the two codes follow
    input  scale_t     a,       // the scale code of the block of A
    input  scale_t     b,       // the scale code of the block of B
    output p_t         p,       // x is the significand product, y is the exponent sum
    output logic       nan      // 1 means one of the two codes was the NaN code
);

    logic [5:0] ea, eb;         // the exponent fields, widened to 6 bits so both formats fit
    logic [2:0] ma, mb;         // the mantissa fields, widened to 3 bits so both formats fit
    logic [3:0] ka, kb;         // K + mantissa, at most 15
    logic [3:0] k;              // K itself: 4 for UE6M2, 8 for UE5M3

    // WHERE THE BITS SIT. This is the only place in the datapath that knows the byte layout of the two
    // formats. UE6M2 puts 6 exponent bits above 2 mantissa bits, UE5M3 puts 5 above 3.
    always_comb begin
        unique case (fmt)
            SCALE_UE6M2: begin
                ea = a[7:2];
                ma = {1'b0, a[1:0]};
                eb = b[7:2];
                mb = {1'b0, b[1:0]};
                k  = 4'd4;
            end
            default: begin
                ea = {1'b0, a[7:3]};
                ma = a[2:0];
                eb = {1'b0, b[7:3]};
                mb = b[2:0];
                k  = 4'd8;
            end
        endcase
    end

    // THE TWO PARTS. One small product for the significand, one add for the exponent.
    assign ka    = k + {1'b0, ma};
    assign kb    = k + {1'b0, mb};
    assign p.x   = ka * kb;                  // at most 15 * 15 = 225, which is 8 bits
    assign p.y   = {1'b0, ea} + {1'b0, eb};  // at most 63 + 63 = 126, which is 7 bits
    assign nan   = (a == SCALE_NAN) || (b == SCALE_NAN);

endmodule
