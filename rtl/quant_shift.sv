// quant_shift.sv
//
// One building block: the scale code of a block and the layer point go in, the shift amount comes out. No clock, no
// register, three carry chains.
//
// WHY IT EXISTS. `payload_quant` needs one number before it can touch a value: how far to shift the magnitude so that
// the payload grid becomes whole numbers. That number is
//
//     sh = e + SH0 - p_exp        with e = code >> M and SH0 = off - bias - M - 2
//
// `e` is the same for every value in a block, because a block has one scale code. `p_exp` is the same for every value
// in a layer, because the layer has one point. So `sh` is ONE number per block, and the encoder was computing it once
// per quantiser. This block computes it once and the quantisers share it.
//
// WHY IT IS A FILE AND NOT FOUR LINES IN THE ENCODER. The sum and the clamp are three carry chains in a row. They sat
// at the head of the worst path in the whole design: 9.258 ns over 10 levels with 0.425 ns of slack, from the register
// file to the quantiser. See `docs/rtl-plan.md` section 5.55. Registering this block's answer splits that path in two,
// and computing it once instead of once per quantiser is what makes the register cheap.
//
// WHY THE SHIFT IS CLAMPED. `norm_window` takes a seven bit shift. `sh` is twelve bits because the exponent window is
// -96 to +80, and a twelve bit value does not fit seven. Every legal layer lands inside seven bits, so the clamp never
// fires on a real layer. It exists so that a point the PS writes by mistake produces a saturated shift and not a
// wrapped one, because a wrapped shift would encode a block against the wrong scale and the answer would look valid.
//
// THE TWO FORMATS. UE6M2 carries six exponent bits and a two bit mantissa, UE5M3 five and three. `SH0` folds the
// format offset, the bias, M and the two room bits of the window into one constant, so the sum is one addition.
`timescale 1ns/1ps

module quant_shift
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT = SCALE_UE6M2
)(
    input  logic signed [8:0]  p_exp,   // the layer point, one value per layer
    input  scale_t             code,    // the scale code of one block, one value per block
    output logic signed [6:0]  sft      // how far to shift the magnitude, clamped to seven bits
);

    localparam int unsigned M   = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int signed  SH0  = (FMT == SCALE_UE6M2) ? 33 : 18;

    logic signed [11:0] sh;                 // the shift before the clamp, and it can be negative
    assign sh = signed'({6'd0, (12'(code) >> M)}) + signed'(SH0 - p_exp);

    assign sft = (sh > 12'sd63) ? 7'sd63 : (sh < -12'sd63) ? -7'sd63 : 7'(sh);

endmodule
