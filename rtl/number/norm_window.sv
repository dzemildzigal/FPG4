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
// THE SHIFT NETWORK. The right shift pairs the six shift bits into three 2-bit selects. Each select picks one
// bit from four slices, and one LUT6 holds four data bits plus two select bits. Each stage keeps only the bits
// that later stages can bring into the window: W+15, W+3 and W bits. The left shift uses the same pairing with
// two stages (the shift is at most fifteen bits). The final stage merges the left and right results and, when
// SAT is set, saturates the window to all ones when `high` is set.
//
// PIPELINE. PIPE = 1 registers the first right-shift stage (and the left-shift inputs) at `clk`; PIPE = 2
// also registers the second right-shift stage and the first left-shift stage. The outputs then arrive PIPE
// clocks after the inputs. PIPE = 0 is the original combinational form, used by the shared normaliser gate.
//
// COST, measured out of context on xc7z020clg400-1 with -max_dsp 0: see docs/rtl-plan.md section 5.11.
`timescale 1ns/1ps

module norm_window
  import fpg4_pkg::*;
#(
    parameter int unsigned WIN_W   = 11,    // bits kept at the window; scale_snap uses 11, payload_quant uses 8
    parameter bit          PRE_CTL = 1'b0,  // 1 = decoded shift controls arrive on the pre_* ports
    parameter int unsigned PIPE    = 0,     // number of internal register stages at clk
    parameter bit          SAT     = 1'b0   // 1 = win is all ones when high is set
)(
    input  logic                    clk,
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
    localparam int unsigned W2  = W + 15;
    localparam int unsigned W4  = W + 3;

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

    // ---------------------------------------------------------------- reduction helpers
    function automatic logic or_above_x(input logic [47:0] v, input int lo);
        or_above_x = 1'b0;
        for (int k = 0; k < 48; k++) if (k >= lo) or_above_x = or_above_x | v[k];
    endfunction

    function automatic logic or_above_w2(input logic [W2-1:0] v, input int lo);
        or_above_w2 = 1'b0;
        for (int k = 0; k < W2; k++) if (k >= lo) or_above_w2 = or_above_w2 | v[k];
    endfunction

    function automatic logic or_above_w4(input logic [W4-1:0] v, input int lo);
        or_above_w4 = 1'b0;
        for (int k = 0; k < W4; k++) if (k >= lo) or_above_w4 = or_above_w4 | v[k];
    endfunction

    // ---------------------------------------------------------------- stage A: first right shift, left inputs
    logic [63:0]   x64;
    logic [W2-1:0] w2_a;
    logic          st1_a, hi1_a;
    logic [W-1:0]  l0_a;
    logic [3:0]    dl_a;
    logic          hitop_a, any_a;

    assign x64    = {16'd0, x};
    assign l0_a   = x[W-1:0];
    assign dl_a   = dl[3:0];
    assign hitop_a = |x[ACC-1:W];
    assign any_a   = |x;

    always_comb begin
        for (int j = 0; j < W2; j++) begin
            case (d[5:4])
                2'd0: w2_a[j] = x64[j];
                2'd1: w2_a[j] = x64[16 + j];
                2'd2: w2_a[j] = x64[32 + j];
                default: w2_a[j] = 1'b0;
            endcase
        end
    end

    logic hi1_0, hi1_1, hi1_2;
    assign hi1_0 = or_above_x(x, W2);
    assign hi1_1 = or_above_x(x, 16 + W2);
    assign hi1_2 = or_above_x(x, 32 + W2);

    always_comb begin
        case (d[5:4])
            2'd0: st1_a = 1'b0;
            2'd1: st1_a = |x64[15:0];
            2'd2: st1_a = |x64[31:0];
            default: st1_a = |x64[47:0];
        endcase
        case (d[5:4])
            2'd0: hi1_a = hi1_0;
            2'd1: hi1_a = hi1_1;
            2'd2: hi1_a = hi1_2;
            default: hi1_a = 1'b0;
        endcase
    end

    // ---------------------------------------------------------------- the stage A register (optional)
    logic [W2-1:0] s_w2;
    logic          s_st1, s_hi1;
    logic [3:0]    s_dlo;
    logic          s_left;
    logic [W-1:0]  s_l0;
    logic [3:0]    s_dl;
    logic          s_big, s_hitop, s_any;

    generate
        if (PIPE != 0) begin : g_pipe
            logic [W2-1:0] r_w2;
            logic          r_st1, r_hi1;
            logic [3:0]    r_dlo;
            logic          r_left;
            logic [W-1:0]  r_l0;
            logic [3:0]    r_dl;
            logic          r_big, r_hitop, r_any;

            always_ff @(posedge clk) begin
                r_w2    <= w2_a;
                r_st1   <= st1_a;
                r_hi1   <= hi1_a;
                r_dlo   <= d[3:0];
                r_left  <= left;
                r_l0    <= l0_a;
                r_dl    <= dl_a;
                r_big   <= big;
                r_hitop <= hitop_a;
                r_any   <= any_a;
            end
            assign s_w2    = r_w2;
            assign s_st1   = r_st1;
            assign s_hi1   = r_hi1;
            assign s_dlo   = r_dlo;
            assign s_left  = r_left;
            assign s_l0    = r_l0;
            assign s_dl    = r_dl;
            assign s_big   = r_big;
            assign s_hitop = r_hitop;
            assign s_any   = r_any;
        end else begin : g_comb
            assign s_w2    = w2_a;
            assign s_st1   = st1_a;
            assign s_hi1   = hi1_a;
            assign s_dlo   = d[3:0];
            assign s_left  = left;
            assign s_l0    = l0_a;
            assign s_dl    = dl_a;
            assign s_big   = big;
            assign s_hitop = hitop_a;
            assign s_any   = any_a;
        end
    endgenerate

    // ---------------------------------------------------------------- stage B1: second right and left stages
    logic [W4-1:0] w4_m;
    logic          st2_m, hi2_m, st12_m, hi12_m;
    logic [W-1:0]  lmid_m;
    logic          ov1_m;
    logic hi2_0, hi2_1, hi2_2, hi2_3;

    assign hi2_0 = or_above_w2(s_w2, W4);
    assign hi2_1 = or_above_w2(s_w2, 4 + W4);
    assign hi2_2 = or_above_w2(s_w2, 8 + W4);
    assign hi2_3 = or_above_w2(s_w2, 12 + W4);

    always_comb begin
        for (int j = 0; j < W4; j++) begin
            case (s_dlo[3:2])
                2'd0: w4_m[j] = s_w2[j];
                2'd1: w4_m[j] = s_w2[4 + j];
                2'd2: w4_m[j] = s_w2[8 + j];
                default: w4_m[j] = s_w2[12 + j];
            endcase
        end
        case (s_dlo[3:2])
            2'd0: st2_m = 1'b0;
            2'd1: st2_m = |s_w2[3:0];
            2'd2: st2_m = |s_w2[7:0];
            default: st2_m = |s_w2[11:0];
        endcase
        case (s_dlo[3:2])
            2'd0: hi2_m = hi2_0;
            2'd1: hi2_m = hi2_1;
            2'd2: hi2_m = hi2_2;
            default: hi2_m = hi2_3;
        endcase
        case (s_dl[3:2])
            2'd0: lmid_m = s_l0;
            2'd1: lmid_m = W'(s_l0 << 4);
            2'd2: lmid_m = W'(s_l0 << 8);
            default: lmid_m = W'(s_l0 << 12);
        endcase
        case (s_dl[3:2])
            2'd0: ov1_m = 1'b0;
            2'd1: ov1_m = |s_l0[W-1:W-4];
            2'd2: ov1_m = |s_l0[W-1:W-8];
            default: ov1_m = |s_l0;
        endcase
        st12_m = s_st1 | st2_m;
        hi12_m = s_hi1 | hi2_m;
    end

    // High flag computed from the pre-register signals, so the post-register
    // path is just the saturation mux (fixes the r_hi12 -> r_win setup path).
    logic hi3_p0, hi3_p1, hi3_p2, hi3_p3, hi3_pre;
    logic ov2_pre;
    logic high_r_pre, high_l_pre, high_pre;
    logic b_high;
    assign hi3_p0 = or_above_w4(w4_m, W);
    assign hi3_p1 = or_above_w4(w4_m, W + 1);
    assign hi3_p2 = or_above_w4(w4_m, W + 2);
    assign hi3_p3 = or_above_w4(w4_m, W + 3);
    always_comb begin
        case (s_dlo[1:0])
            2'd0: hi3_pre = hi3_p0;
            2'd1: hi3_pre = hi3_p1;
            2'd2: hi3_pre = hi3_p2;
            default: hi3_pre = hi3_p3;
        endcase
        case (s_dl[1:0])
            2'd0: ov2_pre = 1'b0;
            2'd1: ov2_pre = lmid_m[W-1];
            2'd2: ov2_pre = |lmid_m[W-1:W-2];
            default: ov2_pre = |lmid_m[W-1:W-3];
        endcase
    end
    assign high_r_pre = hi12_m | hi3_pre;
    assign high_l_pre = s_big ? s_any : (s_hitop | ov1_m | ov2_pre);
    assign high_pre   = s_left ? high_l_pre : high_r_pre;

    // ---------------------------------------------------------------- optional stage B register
    logic [W4-1:0] b_w4;
    logic          b_st12, b_hi12;
    logic [1:0]    b_dlo, b_dl;
    logic          b_left, b_big, b_hitop, b_any;
    logic [W-1:0]  b_lmid;
    logic          b_ov1;

    generate
        if (PIPE >= 2) begin : g_pipe2
            logic [W4-1:0] r_w4;
            logic          r_st12, r_hi12;
            logic          r_high;
            logic [1:0]    r_dlo, r_dl;
            logic          r_left, r_big, r_hitop, r_any;
            logic [W-1:0]  r_lmid;
            logic          r_ov1;
            always_ff @(posedge clk) begin
                r_w4    <= w4_m;
                r_st12  <= st12_m;
                r_hi12  <= hi12_m;
                r_high  <= high_pre;
                r_dlo   <= s_dlo[1:0];
                r_dl    <= s_dl[1:0];
                r_left  <= s_left;
                r_big   <= s_big;
                r_hitop <= s_hitop;
                r_any   <= s_any;
                r_lmid  <= lmid_m;
                r_ov1   <= ov1_m;
            end
            assign b_w4    = r_w4;
            assign b_st12  = r_st12;
            assign b_hi12  = r_hi12;
            assign b_high  = r_high;
            assign b_dlo   = r_dlo;
            assign b_dl    = r_dl;
            assign b_left  = r_left;
            assign b_big   = r_big;
            assign b_hitop = r_hitop;
            assign b_any   = r_any;
            assign b_lmid  = r_lmid;
            assign b_ov1   = r_ov1;
        end else begin : g_comb2
            assign b_w4    = w4_m;
            assign b_st12  = st12_m;
            assign b_hi12  = hi12_m;
            assign b_high  = high_pre;
            assign b_dlo   = s_dlo[1:0];
            assign b_dl    = s_dl[1:0];
            assign b_left  = s_left;
            assign b_big   = s_big;
            assign b_hitop = s_hitop;
            assign b_any   = s_any;
            assign b_lmid  = lmid_m;
            assign b_ov1   = ov1_m;
        end
    endgenerate

    // ---------------------------------------------------------------- stage B2: final right and left stages
    logic [W-1:0] w6, l4v;
    logic         st3, hi3, ov2;
    logic hi3_0, hi3_1, hi3_2, hi3_3;

    assign hi3_0 = or_above_w4(b_w4, W);
    assign hi3_1 = or_above_w4(b_w4, W + 1);
    assign hi3_2 = or_above_w4(b_w4, W + 2);
    assign hi3_3 = or_above_w4(b_w4, W + 3);

    always_comb begin
        for (int j = 0; j < W; j++) begin
            case (b_dlo)
                2'd0: w6[j] = b_w4[j];
                2'd1: w6[j] = b_w4[1 + j];
                2'd2: w6[j] = b_w4[2 + j];
                default: w6[j] = b_w4[3 + j];
            endcase
        end
        case (b_dlo)
            2'd0: st3 = 1'b0;
            2'd1: st3 = b_w4[0];
            2'd2: st3 = |b_w4[1:0];
            default: st3 = |b_w4[2:0];
        endcase
        case (b_dlo)
            2'd0: hi3 = hi3_0;
            2'd1: hi3 = hi3_1;
            2'd2: hi3 = hi3_2;
            default: hi3 = hi3_3;
        endcase
        case (b_dl)
            2'd0: l4v = b_lmid;
            2'd1: l4v = W'(b_lmid << 1);
            2'd2: l4v = W'(b_lmid << 2);
            default: l4v = W'(b_lmid << 3);
        endcase
        case (b_dl)
            2'd0: ov2 = 1'b0;
            2'd1: ov2 = b_lmid[W-1];
            2'd2: ov2 = |b_lmid[W-1:W-2];
            default: ov2 = |b_lmid[W-1:W-3];
        endcase
    end

    logic [W-1:0] win_r;
    logic         sticky_r, high_r;
    assign win_r    = w6;
    assign sticky_r = b_st12 | st3;
    assign high_r   = b_hi12 | hi3;

    logic [W-1:0] win_l;
    logic         high_l;
    assign win_l  = b_big ? {W{1'b0}} : l4v;
    assign high_l = b_big ? b_any : (b_hitop | b_ov1 | ov2);

    // ---------------------------------------------------------------- the answer
    generate
        if (SAT) begin : g_sat
            assign win = high ? {W{1'b1}} : (b_left ? win_l : win_r);
        end else begin : g_raw
            assign win = b_left ? win_l : win_r;
        end
    endgenerate
    assign sticky = b_left ? 1'b0 : sticky_r;
    assign high   = b_high;

endmodule
