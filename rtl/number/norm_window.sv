// norm_window.sv
//
// One building block: a 48 bit unsigned value and a shift go in, and the eleven bits that sit at that position
// come out, together with two flags that say what fell off. No clock, no multiplier.
//
// WHAT IT IS FOR. Two blocks need the same thing. `payload_quant` needs `|v| >> sh`, the value divided by the
// scale of its block. `scale_snap` needs the mantissa of `amax`, that is `amax` shifted down until its top bit
// sits at a known place. Both are the same operation, so the shift lives here once and both blocks use it. That
// is the whole reason this file exists: one normaliser, two users, one gate.
//
// THE OUTPUTS, exactly. For a shift `sft` of zero or more:
//
//     win    = bits [sft+10 : sft] of x        the eleven bits at the window
//     sticky = 1 when ANY bit below sft is set  so a caller can tell a value just above a decision point from a
//                                               value exactly on it, which a rounding rule needs
//     high   = 1 when ANY bit above sft+10 is set, that is, the value does not fit in the window at all
//
// A negative `sft` shifts the value UP instead, win = the low eleven bits of `x << |sft|`, sticky is zero because
// nothing falls off the bottom, and `high` says whether anything left the top. `payload_quant` needs this when
// the scale of a block sits below one accumulator unit, which does happen on real blocks.
//
// WHY A CONVERGING BARREL AND NOT A PLAIN ONE. A plain barrel keeps all forty eight bits through all six stages,
// which costs 6 * 48 = 288 LUT6. Only eleven bits are needed at the end, so each stage keeps only what the later
// stages could still bring into the window: eleven bits plus the largest shift the later stages can apply. The
// widths are 42, 26, 18, 14, 12 and 11, which is 123 LUT6 for the six stages, less than half the plain barrel.
// The bits a stage drops from the TOP are above the window whatever the later stages do, so they feed `high` and
// are never lost. The bits it drops from the BOTTOM feed `sticky`.
//
// COST, measured out of context on xc7z020clg400-1 with -max_dsp 0: see docs/rtl-plan.md section 5.11.
`timescale 1ns/1ps

module norm_window
  import fpg4_pkg::*;
#(
    parameter int unsigned WIN_W   = 11,    // bits kept at the window; scale_snap uses 11, payload_quant uses 8
    parameter bit          PRE_CTL = 1'b0    // 1 = decoded shift controls arrive on the pre_* ports
)(
    input  logic        [ACC_W-1:0] x,      // the value to look at, unsigned
    input  logic signed [6:0]       sft,    // the shift, -63 to 63, negative means shift up
    input  logic                    pre_left,
    input  logic        [5:0]       pre_d,
    input  logic        [5:0]       pre_dl,
    input  logic                    pre_big,
    output logic        [WIN_W-1:0] win,    // the bits at the window
    output logic                    sticky, // 1 when a bit fell off the bottom
    output logic                    high    // 1 when a bit fell off the top, that is, the window overflows
);

    localparam int unsigned ACC = ACC_W;    // 48
    localparam int unsigned W   = WIN_W;

    // ---------------------------------------------------------------- the shift, split into its two halves
    logic       left;                       // 1 means shift up
    logic [5:0] d;                          // the shift down, 0 to 63
    logic [5:0] dl;                         // the size of the shift up, 0 to 63
    logic       big;                        // 1 when the shift up is sixteen or more
    generate
        if (PRE_CTL) begin : g_pre_ctl
            assign left = pre_left;
            assign d    = pre_d;
            assign dl   = pre_dl;
            assign big  = pre_big;
        end else begin : g_own_ctl
            assign left = sft[6];
            assign d    = left ? 6'd0 : sft[5:0];
            assign dl   = 6'(-sft);
            assign big  = |dl[5:4];
        end
    endgenerate

    // ---------------------------------------------------------------- shift down, six stages
    logic [ACC-1:0] w0;                     // 48 bits, nothing dropped yet
    logic [W+30:0]  w1;                     // W + 31
    logic [W+14:0]  w2;                     // W + 15
    logic [W+6:0]   w3;                     // W + 7
    logic [W+2:0]   w4;                     // W + 3
    logic [W:0]     w5;                     // W + 1
    logic [W-1:0]   w6;                     // W, the window

    assign w0 = x;

    assign w1 = d[5] ? {{(W+15){1'b0}}, w0[47:32]} : w0[W+30:0];
    assign w2 = d[4] ? w1[W+30:16] : w1[W+14:0];
    assign w3 = d[3] ? w2[W+14:8]  : w2[W+6:0];
    assign w4 = d[2] ? w3[W+6:4]   : w3[W+2:0];
    assign w5 = d[1] ? w4[W+2:2]   : w4[W:0];
    assign w6 = d[0] ? w5[W:1]     : w5[W-1:0];

    // The bottom drops. When a stage shifts, the bits that leave the bottom go into the sticky flag.
    logic dr0, dr1, dr2, dr3, dr4, dr5;
    assign dr0 = d[0] & w5[0];
    assign dr1 = d[1] & |w4[1:0];
    assign dr2 = d[2] & |w3[3:0];
    assign dr3 = d[3] & |w2[7:0];
    assign dr4 = d[4] & |w1[15:0];
    assign dr5 = d[5] & |w0[31:0];

    // The top drops. They happen only when the stage does NOT shift, because a shifting stage takes those bits
    // into its own word. Either way they end up above the window.
    logic hi0, hi1, hi2, hi3, hi4, hi5;
    assign hi0 = ~d[0] & w5[W];
    assign hi1 = ~d[1] & |w4[W+2:W+1];
    assign hi2 = ~d[2] & |w3[W+6:W+3];
    assign hi3 = ~d[3] & |w2[W+14:W+7];
    assign hi4 = ~d[4] & |w1[W+30:W+15];
    assign hi5 = ~d[5] & |w0[47:W+31];

    // ---------------------------------------------------------------- shift up, at most fifteen
    logic [W-1:0] l0, l1, l2, l3, l4;
    logic        u8, u4, u2, u1;

    assign l0  = x[W-1:0];

    assign l1 = dl[3] ? W'(l0 << 8) : l0;
    assign l2 = dl[2] ? W'(l1 << 4) : l1;
    assign l3 = dl[1] ? W'(l2 << 2) : l2;
    assign l4 = dl[0] ? W'(l3 << 1) : l3;

    assign u8 = dl[3] & |l0[W-1:W-8];
    assign u4 = dl[2] & |l1[W-1:W-4];
    assign u2 = dl[1] & |l2[W-1:W-2];
    assign u1 = dl[0] & l3[W-1];

    logic [W-1:0] win_l;
    logic        high_l;
    assign win_l  = big ? {W{1'b0}} : l4;
    assign high_l = big ? (|x) : (|x[ACC-1:W] | u8 | u4 | u2 | u1);

    // ---------------------------------------------------------------- the answer
    assign win    = left ? win_l : w6;
    assign sticky = left ? 1'b0   : (dr0 | dr1 | dr2 | dr3 | dr4 | dr5);
    assign high   = left ? high_l : (hi0 | hi1 | hi2 | hi3 | hi4 | hi5);

endmodule
