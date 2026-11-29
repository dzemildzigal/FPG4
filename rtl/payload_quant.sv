// payload_quant.sv
//
// One building block: ONE value and the scale code of its block go in, and the 4 bit payload code comes out.
// No clock, no multiplier, no division.
//
// WHERE IT SITS. This is the quantizer of spec 4.4 step 7. A block of sixteen values becomes one 8 bit scale
// code and sixteen 4 bit payload codes, and this block does one element of that. Sixteen of them in parallel
// quantize a whole block in one clock; one of them running sixteen clocks does the same block for less area.
//
// THE ONE COMPARISON, exactly. Let `S` be the scale in accumulator units, `S = N << sh` with `N = 2^M + m` and
// `sh = e + SH0 - P_EXP`, and let the payload grid be the eight values h/2 for h in {0,1,2,3,4,6,8,12}. The
// nearest grid point to |v| minimises `|2|v| - h * S|`. That is the whole rule. `python/fixp.py` computes the
// same minimum in integers, and it is the reference of this block.
//
// WHY THERE IS A SHIFTER AND NO DIVIDER. Dividing by `S` would need a divider. Instead the DATA moves, into a
// window with TWO bits of room below it:
//
//     w = |v| >> (sh - 2)        r = the OR of every bit that fell below the window
//
// Then the eight grid points become the integers `4 * h * N`, which are at most 4 * 12 * 15 = 720, and the
// midpoint between two neighbours is the integer `2 * N * (h_lo + h_hi)`. Because the remainder r is strictly
// smaller than one unit of this window, no midpoint can fall between two integers, so
//
//     the higher neighbour wins  <=>  w > midpoint,  or  w == midpoint and r is not zero
//
// is EXACT. One bit of room is not enough: at one bit a midpoint can sit strictly between two integers and the
// decision then needs a third of the remainder, which is a bug I wrote and the gate caught on 2026-11-29.
//
// THE STICKY BIT r. It must be the OR of ALL the bits below the window and not just the next one, because a value
// one unit above a midpoint must round up and only the full OR tells that apart from an exact tie. The forty
// eight bits are ORed in eight groups of six and the groups below the window are selected, which is a few LUT6
// instead of the barrel shifter that a full width flag would need.
`timescale 1ns/1ps

module payload_quant
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,   // the scale format of the layer
    parameter logic signed [8:0] P_EXP = 9'sd62         // the raw exponent sum of the layer point
)(
    input  logic signed [ACC_W-1:0] v,      // the value at the point of its layer
    input  scale_t                  code,   // the 8 bit scale code of its block
    output payload_t                p,      // the 4 bit payload code, sign in bit 3
    output logic                    clip,   // 1 means the magnitude is above 6 scale units
    output logic                    nan     // 1 means the scale code is the NaN code
);

    // bias + M - 1, which is three less than SH0 of the spec because the window has three bits of room below it,
// so that the two bits of 2|v| and the remainder all fit inside one unit of the window.
    localparam int unsigned M   = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int unsigned SHB = (FMT == SCALE_UE6M2) ? 32 : 17;

    assign nan = (code == SCALE_NAN);

    // ---------------------------------------------------------------- the magnitude
    logic [ACC_W-1:0] mag;
    assign mag = v[ACC_W-1] ? (ACC_W'(~v) + 1'b1) : ACC_W'(v);

    // ---------------------------------------------------------------- where the window starts
    logic signed [11:0] sh;                        // sh = e + SHB - P_EXP, and it can be negative
    assign sh = signed'({6'd0, (12'(code) >> M)}) + signed'(SHB - P_EXP);

    logic [5:0] d;                                 // the right shift, 0 to 48
    logic       left;                              // 1 when the scale sits below a quarter of a unit
    assign left = (sh < 0);
    // The clamp is written with both operands at twelve bits. `sh > 6'sd47` gave TRUE for a sh of zero in xsim on
    // 2026-11-29, which sent every value through the clamp and made the whole block answer zero. I do not know
    // why that mixed width comparison behaved that way, and I do not need to: the same width works.
    assign d    = left ? 6'd0 : (sh > 12'sd47) ? 6'd47 : 6'(sh);

    // ---------------------------------------------------------------- the window w = mag >> d
    // Two levels, so the window costs tens of LUT6 and not a hundred. The top two bits of d pick a slice of
    // THIRTY TWO bits of the magnitude and the low four bits of d shift inside that slice. A window of eleven
    // bits that starts anywhere in the slice always fits, because the low four bits reach fifteen.
    logic [31:0] sel;
    always_comb begin
        unique case (d[5:4])
            2'd0:    sel = mag[31:0];
            2'd1:    sel = mag[47:16];
            2'd2:    sel = {16'd0, mag[47:32]};
            default: sel = 32'd0;
        endcase
    end

    logic [31:0] ss[5];
    logic        st[5];                            // the sticky bit of each stage
    assign ss[0] = sel;
    assign st[0] = 1'b0;

    for (genvar i = 0; i < 4; i++) begin : g_shift
        assign ss[i+1] = d[i] ? (ss[i] >>> (1 << i)) : ss[i];
        assign st[i+1] = st[i] | (d[i] & (|ss[i][(1 << i) - 1:0]));
    end

    // The whole slices under the one that was selected are also below the window.
    logic below;
    always_comb begin
        below = 1'b0;
        for (int k = 0; k < 3; k++) begin
            if (k < int'(d[5:4])) below = below | (|mag[16*k +: 16]);
        end
    end

    logic [10:0] wr;
    logic        rr;
    assign wr = ss[4][10:0];
    assign rr = st[4] | below;

    // ---------------------------------------------------------------- the scale below one quarter unit
    // When the window would start below bit zero, the scale is smaller than a quarter of one accumulator unit.
    // Then the ratio |v| / S is at least four times the magnitude, so any magnitude above 180 clips and every
    // magnitude below it is representable. The left shift saturates at the top of the window, and that is the
    // correct answer in both cases.
    logic [10:0] wl;
    logic [5:0]  dh;                               // how far left, 0 to 47
    logic        sat;                              // 1 when a set bit would leave the window
    logic [5:0]  k;

    assign dh  = (sh == 12'sd0) ? 6'd0 : 6'(-sh);
    assign k   = (dh >= 6'd11) ? 6'd0 : 6'(6'd11 - dh);
    assign sat = |(mag >> k);                      // any bit at or above position 11 - dh
    assign wl  = sat ? 11'd2047 : 11'(mag << dh);

    logic [10:0] w;
    assign w = left ? wl : wr;

    // ---------------------------------------------------------------- the eight grid points, in this window
    logic [4:0] n;                                 // N = 2^M + mantissa, 4 to 7 or 8 to 15
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: n = 5'd4 + 5'(code[1:0]);
            SCALE_UE5M3: n = 5'd8 + 5'(code[2:0]);
        endcase
    end

    logic [9:0] thr[8];                            // 4 * h * N, the eight grid points of this window
    always_comb begin
        thr[0] = 10'd0;
        thr[1] = {3'd0, n, 2'b00};                 //  4 N
        thr[2] = {2'd0, n, 3'b000};                //  8 N
        thr[3] = {4'd0, n} * 10'd12;               // 12 N
        thr[4] = {1'd0, n, 4'b0000};               // 16 N
        thr[5] = {4'd0, n} * 10'd24;               // 24 N
        thr[6] = {5'd0, n, 5'b00000};              // 32 N
        thr[7] = {4'd0, n} * 10'd48;               // 48 N
    end

    logic [2:0] lo;                                // the largest h with thr[h] <= w
    always_comb begin
        lo = 3'd0;
        for (int h = 1; h < 8; h++) begin
            if (w >= thr[h]) lo = 3'(h);
        end
    end

    logic [2:0] hi;
    logic [9:0] mid;                               // the midpoint between the two neighbours, in this window
    always_comb begin
        hi  = (lo == 3'd7) ? 3'd7 : 3'(lo + 3'd1);
        // Half of the two thresholds. They are multiples of 4N and N >= 4, so the sum is even and the shift
        // loses nothing. My first version wrote 2 * N * (index_lo + index_hi), which is only the same value
        // when the two neighbours are adjacent in the HALVES table, and they are not between index 4 and 5.
        mid = 10'((thr[lo] + thr[hi]) >> 1);
    end

    logic up;
    assign up = (w > mid) | ((w == mid) & rr);

    logic [2:0] idx;
    assign idx = up ? hi : lo;

    // Strictly above the top grid point, so a value exactly on it is not a clip. `fixp.py` does the same.
    assign clip = (w > thr[7]) | ((w == thr[7]) & rr);

    assign p = {v[ACC_W-1], idx};

endmodule
