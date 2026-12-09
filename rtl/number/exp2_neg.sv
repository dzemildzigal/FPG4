`timescale 1ns/1ps

// exp2_neg: `2^(-k/65536)` in Q30, the exponential of the softmax. One building block of `docs/rtl-plan.md` 5.84d.
//
// WHAT IT IS. Softmax needs `exp(z - max z)` for every class of a row. Multiplying by log2(e) turns that into a power
// of two, and a power of two is a table lookup plus a shift:
//
//     k     = (-d) * log2(e), in units of 1/65536 of an octave, non negative
//     e     = 2^(-k/65536)
//     whole = k >> 16                  the octave, an integer
//     frac  = k & 0xFFFF               the fraction of an octave
//     hi    = frac >> 8                index into a table that spans one octave in 256 steps
//     w     = frac & 0xFF              the interpolation weight inside that step
//     e     = (EXP2[hi] + ((EXP2[hi+1] - EXP2[hi]) * w >> 8)) >> whole
//
// THE TABLE DECREASES, so the interpolation runs DOWN: `EXP2[hi+1]` is below `EXP2[hi]` and the difference is
// negative. `python/fixp_softmax.py` records a version of this table that increased and answered `2^(+x)` where the
// caller asked for `2^(-x)`. The subtraction is written as a signed difference for that reason and not as an add of a
// magnitude.
//
// IT TRUNCATES, IT DOES NOT ROUND. `>> 8` in the reference is an arithmetic shift of a negative number, which floors,
// and an explicit `>>>` on a signed value does the same. The gate compares every interpolation weight, and a version
// that rounded moved the answer by one unit at some weights and not at others.
//
// THE LIMIT. A value more than `OCTAVE_LIMIT` octaves below the row maximum is exactly zero, because Q30 has no room
// for it. The reference drops it at the same place. Saturating the shift instead would leave one unit where the
// reference has none, and a row sum built on that is wrong in its last bits, which is the sort of error a training
// loop hides for a hundred steps and then reports as a mystery.
//
// COST. One 257 by 31 ROM, which is about one BRAM36 and maps as LUTRAM on a small index; one 8 by 31 signed
// multiply, which is LUTs and not a DSP; and a barrel shift. It takes one clock because the ROM read and the
// interpolate fit in one clock at 100 MHz: an index, a table, a subtract, a small multiply and an add.

module exp2_neg
#(
    parameter int unsigned OCTAVE_LIMIT = 32
)(
    input  logic [31:0] k,      // the count of 1/65536 of an octave, non negative
    output logic [30:0] e       // 2^(-k/65536) in Q30, zero below the limit
);

    logic [15:0] whole;
    logic [7:0]  hi, w;
    logic [8:0]  hi1;
    logic [30:0] t0, t1;
    logic signed [32:0] diff;
    logic signed [41:0] prod;
    logic signed [32:0] interp_s;
    logic [30:0] interp;

    assign whole = k[31:16];
    assign hi    = k[15:8];
    assign w     = k[7:0];
    // `hi + 1` at `hi = 255` reads entry 256, which is why the ROM carries 257 entries and why this index is nine
    // bits. An eight bit index would wrap to entry zero and answer `2^0` where the truth is `2^-1`.
    assign hi1   = {1'b0, hi} + 9'd1;

    exp2_rom u_lo (.i({1'b0, hi}), .q(t0));
    exp2_rom u_hi (.i(hi1),        .q(t1));

    // THE DIFFERENCE IS NEGATIVE AND MUST STAY SIGNED THROUGH THE SHIFT. The table decreases, so `t1 - t0` is at
    // most zero. An unsigned subtract would wrap to almost 2^31 and the interpolation would answer garbage for every
    // weight above zero.
    assign diff  = $signed({1'b0, t1}) - $signed({1'b0, t0});
    assign prod  = diff * $signed({1'b0, w});
    // An arithmetic shift of a signed value floors, which is what the reference does.
    assign interp_s = prod >>> 8;
    assign interp   = t0 + interp_s[30:0];

    // THE OCTAVE SHIFT, and the limit. `whole` above OCTAVE_LIMIT is exactly zero and not one unit.
    //
    // THE CONTAINER IS WIDER THAN THE RESULT, and the count is six bits. The first version shifted the thirty one bit
    // `interp` by `whole[4:0]`: at `whole = 32` that slice holds ZERO, because thirty two is not representable in
    // five bits, so the largest legal shift became a shift by nothing and every vector at the limit returned the
    // unshifted value. A shift count must be wide enough for every value the guard admits.
    logic [61:0] shifted;
    always_comb begin
        shifted = {31'd0, interp} >> whole[5:0];
        if (whole > OCTAVE_LIMIT[15:0]) e = 31'd0;
        else                            e = shifted[30:0];
    end

endmodule
