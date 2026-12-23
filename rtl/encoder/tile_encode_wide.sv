// tile_encode_wide.sv
//
// Streaming integer-to-TILE16 encoder. One 4-record group of a tile enters and leaves every clock.
//
// Input beat: four columns of one 16 by 16 tile. Column j (0..3), image r (0..15) sits at
//   in_vals[(j*16 + r)*DW +: DW].
// A tile has four beats: beat 0 carries columns 0..3, beat 1 columns 4..7, beat 2 columns 8..11 and
// beat 3 columns 12..15. The beat stream must be continuous from the first beat after clr release.
//
// Output beat: four records of sixteen payload codes. Record j, image r sits at
//   out_payload[j*64 + r*4 +: 4].
// Each record has sixteen rectifier mask bits at out_msk[j*16 + r], and one clip bit at out_clip[j].
// out_scale is the tile's scale code, repeated on all four beats of the tile.
//
// Arithmetic rule:
//   amax  = maximum |value| over the 256 values of the tile
//   scale = scale_snap(amax, p_exp, up, SCALE_UE6M2)
//   sft   = (scale >> 2) + 33 - p_exp, clamped to -63..63
//   B     = N * {1,3,5,7,10,14,20,24}, N = 4 + scale[1:0]
//   T[m]  = B[m] * 2^sft, saturated to a 40-bit threshold
//   code  = 0..7 from three threshold comparisons against T[3], then T[5] or T[1], then T[0/2/4/6]
//   clip  = magnitude > T[7]
//   payload = {sign, code}; mask = (value > 0)
//
// The threshold form is exact for both signs of sft:
//   sft >= 0:  mag > B * 2^sft
//   sft <  0:  mag > floor(B / 2^(-sft))
//
// Pipeline (fixed latency 29 clocks):
//   r0    input register
//   r1    magnitude and sign, 64 values
//   r2..r7  64-value maximum tree, one compare per clock
//   r8    two-group maximum pair
//   r9    four-group tile maximum
//   scale_snap, one shared instance, eight clocks
//   s10a  raw shift register
//   s10   clamped shift
//   s11   threshold low-three-bit shift
//   s12a  threshold high shift pre-register
//   s12   threshold saturation select
//   q1    first decision (7N) and clip (24N)
//   q2    second decision (3N or 14N) and per-record clip OR
//   q3    third decision (1N, 5N, 10N or 20N)
//   q4    output register
//
// Raw magnitudes and signs travel through a 24-clock delay line (BRAM width lanes plus SRL bits)
// to meet the tile scale. No internal stall, no DSP.

`timescale 1ns/1ps

module tile_encode_wide
  import fpg4_pkg::*;
#(
    parameter int unsigned DW = 40,
    parameter scale_fmt_e  FMT = SCALE_UE6M2,
    // Number of 72-bit BRAM36 width lanes in the raw delay line. The remaining bits use a
    // 24-deep shift register (one SRLC32E LUT per bit). NBR36=0 uses no block RAM.
    parameter int unsigned NBR36 = 12
)(
    input  logic                     clk,
    input  logic                     clr,

    input  logic                     in_valid,
    output logic                     in_ready,
    input  logic signed [8:0]        p_exp,
    input  logic                     up,
    input  logic [64*DW-1:0]         in_vals,

    output logic                     out_valid,
    output logic [255:0]             out_payload,
    output logic [63:0]              out_msk,
    output logic [7:0]               out_scale,
    output logic [3:0]               out_clip
);

    localparam int unsigned NVALS = 64;
    localparam int unsigned RAWD  = 24;
    localparam int unsigned TW    = 40;
    localparam int unsigned M     = (FMT == SCALE_UE6M2) ? 2 : 3;
    localparam int signed   SH0   = (FMT == SCALE_UE6M2) ? 33 : 18;
    localparam int          NCODE = (FMT == SCALE_UE6M2) ? 4 : 8;

    assign in_ready = 1'b1;

    function automatic logic [DW-1:0] abs_dw(input logic signed [DW-1:0] v);
        logic [DW-1:0] u;
        begin
            u = DW'(v);
            abs_dw = v[DW-1] ? (DW'(~u) + DW'(1)) : u;
        end
    endfunction

    // ------------------------------------------------------------------ tile beat phase
    logic [1:0] gidx;
    logic       started;
    logic [1:0] gidx_cur;

    assign gidx_cur = started ? gidx : 2'd0;

    always_ff @(posedge clk) begin
        if (clr) begin
            gidx    <= 2'd0;
            started <= 1'b0;
        end else if (in_valid) begin
            if (!started) begin
                started <= 1'b1;
                gidx    <= 2'd1;
            end else begin
                gidx <= gidx + 2'd1;
            end
        end
    end

    // ------------------------------------------------------------------ r0: input register
    logic [DW-1:0]      r0_val [0:NVALS-1];
    logic               r0_v, r0_up;
    logic signed [8:0]  r0_p;
    logic [1:0]         r0_g;

    always_ff @(posedge clk) begin
        if (clr) r0_v <= 1'b0; else r0_v <= in_valid;
        if (in_valid) begin
            r0_p  <= p_exp;
            r0_up <= up;
            r0_g  <= gidx_cur;
            for (int i = 0; i < NVALS; i++) r0_val[i] <= in_vals[i*DW +: DW];
        end
    end

    // ------------------------------------------------------------------ r1: magnitude and sign
    logic [DW-1:0] r1_mag [0:NVALS-1];
    logic          r1_sgn [0:NVALS-1];
    logic          r1_v, r1_up;
    logic signed [8:0] r1_p;
    logic [1:0]    r1_g;

    always_ff @(posedge clk) begin
        if (clr) r1_v <= 1'b0; else r1_v <= r0_v;
        r1_up <= r0_up;
        r1_p  <= r0_p;
        r1_g  <= r0_g;
        for (int i = 0; i < NVALS; i++) begin
            r1_mag[i] <= abs_dw($signed(r0_val[i]));
            r1_sgn[i] <= r0_val[i][DW-1];
        end
    end

    // ------------------------------------------------------------------ r2..r7: 64-value maximum tree
    logic [DW-1:0] r2_m [0:31];
    logic [DW-1:0] r3_m [0:15];
    logic [DW-1:0] r4_m [0:7];
    logic [DW-1:0] r5_m [0:3];
    logic [DW-1:0] r6_m [0:1];
    logic [DW-1:0] r7_gmax;

    logic r2_v, r3_v, r4_v, r5_v, r6_v, r7_v;
    logic r2_up, r3_up, r4_up, r5_up, r6_up, r7_up;
    logic signed [8:0] r2_p, r3_p, r4_p, r5_p, r6_p, r7_p;
    logic [1:0] r2_g, r3_g, r4_g, r5_g, r6_g, r7_g;

    always_ff @(posedge clk) begin
        if (clr) begin
            r2_v <= 1'b0; r3_v <= 1'b0; r4_v <= 1'b0;
            r5_v <= 1'b0; r6_v <= 1'b0; r7_v <= 1'b0;
        end else begin
            r2_v <= r1_v; r3_v <= r2_v; r4_v <= r3_v;
            r5_v <= r4_v; r6_v <= r5_v; r7_v <= r6_v;
        end
        r2_up <= r1_up; r3_up <= r2_up; r4_up <= r3_up; r5_up <= r4_up; r6_up <= r5_up; r7_up <= r6_up;
        r2_p  <= r1_p;  r3_p  <= r2_p;  r4_p  <= r3_p;  r5_p  <= r4_p;  r6_p  <= r5_p;  r7_p  <= r6_p;
        r2_g  <= r1_g;  r3_g  <= r2_g;  r4_g  <= r3_g;  r5_g  <= r4_g;  r6_g  <= r5_g;  r7_g  <= r6_g;

        for (int k = 0; k < 32; k++)
            r2_m[k] <= (r1_mag[2*k] >= r1_mag[2*k+1]) ? r1_mag[2*k] : r1_mag[2*k+1];
        for (int k = 0; k < 16; k++)
            r3_m[k] <= (r2_m[2*k] >= r2_m[2*k+1]) ? r2_m[2*k] : r2_m[2*k+1];
        for (int k = 0; k < 8; k++)
            r4_m[k] <= (r3_m[2*k] >= r3_m[2*k+1]) ? r3_m[2*k] : r3_m[2*k+1];
        for (int k = 0; k < 4; k++)
            r5_m[k] <= (r4_m[2*k] >= r4_m[2*k+1]) ? r4_m[2*k] : r4_m[2*k+1];
        for (int k = 0; k < 2; k++)
            r6_m[k] <= (r5_m[2*k] >= r5_m[2*k+1]) ? r5_m[2*k] : r5_m[2*k+1];
        r7_gmax <= (r6_m[0] >= r6_m[1]) ? r6_m[0] : r6_m[1];
    end

    // ------------------------------------------------------------------ r8: pair of group maximums
    logic [DW-1:0] r7_prev;
    logic [DW-1:0] r8_pair;
    logic          r8_pair_g1;
    logic          r8_v, r8_up;
    logic signed [8:0] r8_p;

    always_ff @(posedge clk) begin
        if (clr) r8_v <= 1'b0;
        else     r8_v <= r7_v && r7_g[0];
        if (r7_v) r7_prev <= r7_gmax;
        if (r7_v && r7_g[0]) begin
            r8_pair    <= (r7_gmax >= r7_prev) ? r7_gmax : r7_prev;
            r8_pair_g1 <= r7_g[1];
            r8_up      <= r7_up;
            r8_p       <= r7_p;
        end
    end

    // ------------------------------------------------------------------ r9: tile maximum
    logic [DW-1:0] pair0_hold;
    logic [DW-1:0] r9_gmax;
    logic          r9_v, r9_up;
    logic signed [8:0] r9_p;

    always_ff @(posedge clk) begin
        if (clr) r9_v <= 1'b0;
        else     r9_v <= r8_v && r8_pair_g1;
        if (r8_v && !r8_pair_g1) pair0_hold <= r8_pair;
        if (r8_v && r8_pair_g1) begin
            r9_gmax <= (r8_pair >= pair0_hold) ? r8_pair : pair0_hold;
            r9_up   <= r8_up;
            r9_p    <= r8_p;
        end
    end

    // ------------------------------------------------------------------ shared scale_snap
    logic signed [8:0] r9p_d [0:7];
    always_ff @(posedge clk) begin
        r9p_d[0] <= r9_p;
        for (int d = 1; d < 8; d++) r9p_d[d] <= r9p_d[d-1];
    end

    scale_t snap_code;
    logic   snap_valid;
    scale_snap #(.FMT(FMT)) u_snap (
        .clk(clk),
        .in_valid(r9_v),
        .p_exp(r9_p),
        .amax(ACC_W'(r9_gmax)),
        .up(r9_up),
        .code(snap_code),
        .out_valid(snap_valid)
    );

    // ------------------------------------------------------------------ s10: clamped shift
    logic [5:0] sexp_c;
    logic signed [11:0] shraw_c;
    logic signed [6:0]  sft_c;

    always_comb begin
        sexp_c = (FMT == SCALE_UE6M2) ? snap_code[7:2] : {1'b0, snap_code[7:3]};
        shraw_c = $signed({6'b0, sexp_c}) + 12'(SH0) - $signed({{3{r9p_d[7][8]}}, r9p_d[7]});
    end

    logic signed [11:0] s10a_raw;
    logic [7:0]         s10a_scale;
    logic               s10a_v;

    always_ff @(posedge clk) begin
        if (clr) s10a_v <= 1'b0; else s10a_v <= snap_valid;
        if (snap_valid) begin
            s10a_raw   <= shraw_c;
            s10a_scale <= snap_code;
        end
    end

    logic signed [6:0] s10_sft;
    logic [7:0]        s10_scale;
    logic              s10_v;

    always_comb begin
        if (s10a_raw > 12'sd63)       sft_c = 7'sd63;
        else if (s10a_raw < -12'sd63) sft_c = -7'sd63;
        else                          sft_c = 7'(s10a_raw);
    end

    always_ff @(posedge clk) begin
        if (clr) s10_v <= 1'b0; else s10_v <= s10a_v;
        if (s10a_v) begin
            s10_sft   <= sft_c;
            s10_scale <= s10a_scale;
        end
    end

    // ------------------------------------------------------------------ s11: low-three-bit threshold shift
    function automatic logic [8:0] bmid(input int idx, input logic [3:0] nt);
        begin
            case (idx)
                0: bmid = 9'(nt) * 9'd1;
                1: bmid = 9'(nt) * 9'd3;
                2: bmid = 9'(nt) * 9'd5;
                3: bmid = 9'(nt) * 9'd7;
                4: bmid = 9'(nt) * 9'd10;
                5: bmid = 9'(nt) * 9'd14;
                6: bmid = 9'(nt) * 9'd20;
                default: bmid = 9'(nt) * 9'd24;
            endcase
        end
    endfunction

    logic [3:0]        nt_c;
    logic [6:0]        nd_c;
    logic [15:0]       pre_c [0:7];

    always_comb begin
        logic [8:0] b9;
        nt_c = (FMT == SCALE_UE6M2) ? (4'd4 + {2'b00, s10_scale[1:0]})
                                    : (4'd8 + {1'b0,  s10_scale[2:0]});
        nd_c = 7'(-$signed(s10_sft));
        for (int m = 0; m < 8; m++) begin
            b9 = bmid(m, nt_c);
            if (!s10_sft[6]) pre_c[m] = 16'(b9) << s10_sft[2:0];
            else if (nd_c >= 7'd8) pre_c[m] = 16'd0;
            else pre_c[m] = 16'(b9 >> nd_c[2:0]);
        end
    end

    logic [15:0]       s11_pre [0:7];
    logic signed [6:0] s11_sft;
    logic [7:0]        s11_scale;
    logic              s11_v;

    always_ff @(posedge clk) begin
        if (clr) s11_v <= 1'b0; else s11_v <= s10_v;
        if (s10_v) begin
            s11_sft   <= s10_sft;
            s11_scale <= s10_scale;
            for (int m = 0; m < 8; m++) s11_pre[m] <= pre_c[m];
        end
    end

    // ------------------------------------------------------------------ s12a: high shift pre-register
    // Register the shifted low threshold bits and the saturation flag before the saturation select.
    // This breaks the long shift-control net and the wide saturation fanout into two clock stages.
    logic [TW-1:0] lo_c [0:7];
    logic [7:0]    sat_c;

    always_comb begin
        logic [47:0] shv;
        for (int m = 0; m < 8; m++) begin
            shv = 48'd0;
            sat_c[m] = 1'b0;
            if (!s11_sft[6]) begin
                if (s11_sft[5:0] >= 6'd40) begin
                    sat_c[m] = 1'b1;
                end else begin
                    case (s11_sft[5:3])
                        3'd0: shv = 48'(s11_pre[m]);
                        3'd1: shv = 48'(s11_pre[m]) << 8;
                        3'd2: shv = 48'(s11_pre[m]) << 16;
                        3'd3: shv = 48'(s11_pre[m]) << 24;
                        default: shv = 48'(s11_pre[m]) << 32;
                    endcase
                    if (|shv[47:40]) sat_c[m] = 1'b1;
                end
            end else begin
                shv = 48'(s11_pre[m]);
            end
            lo_c[m] = shv[TW-1:0];
        end
    end

    logic [TW-1:0]  s12a_lo [0:7];
    logic [7:0]     s12a_sat;
    logic [7:0]     s12a_scale;
    logic           s12a_v;

    always_ff @(posedge clk) begin
        if (clr) s12a_v <= 1'b0; else s12a_v <= s11_v;
        if (s11_v) begin
            s12a_scale <= s11_scale;
            for (int m = 0; m < 8; m++) begin
                s12a_lo[m]  <= lo_c[m];
                s12a_sat[m] <= sat_c[m];
            end
        end
    end

    // ------------------------------------------------------------------ s12: saturation select
    logic [TW-1:0]  s12_thr [0:7];
    logic [7:0]     s12_scale;
    logic           s12_v;

    always_ff @(posedge clk) begin
        if (clr) s12_v <= 1'b0; else s12_v <= s12a_v;
        if (s12a_v) begin
            s12_scale <= s12a_scale;
            for (int m = 0; m < 8; m++)
                s12_thr[m] <= s12a_sat[m] ? {TW{1'b1}} : s12a_lo[m];
        end
    end

    // ------------------------------------------------------------------ raw value delay line
    // The 64 magnitudes and signs need 24 clocks of delay. The line splits the 2624-bit word:
    // the low BRW bits use a 32-entry circular memory with synchronous read and one output
    // register (BRAM width lanes), and the high bits use a 24-deep shift register (one SRL
    // LUT per bit). Both paths have the same fixed 24-clock latency.
    localparam int unsigned PACKW = NVALS * (DW + 1);
    localparam int unsigned BRW   = (NBR36 * 72 >= PACKW) ? PACKW : NBR36 * 72;
    localparam int unsigned SRW   = PACKW - BRW;
    logic [PACKW-1:0] dly_din;
    logic [PACKW-1:0] dly_q;
    logic             dly_v [0:RAWD-1];

    always_comb begin
        dly_din = '0;
        for (int i = 0; i < NVALS; i++) begin
            dly_din[i*(DW+1) +: DW] = r1_mag[i];
            dly_din[i*(DW+1) + DW]  = r1_sgn[i];
        end
    end

    generate
        if (BRW == 0) begin : g_srl_only
            logic [SRW-1:0] sr [0:23];
            always_ff @(posedge clk) begin
                sr[0] <= dly_din;
                for (int d = 1; d < 24; d++) sr[d] <= sr[d-1];
            end
            assign dly_q = sr[23];
        end else if (SRW == 0) begin : g_br_only
            logic [BRW-1:0] mem [0:31];
            logic [BRW-1:0] rd, q_b;
            logic [4:0] wptr, rptr;
            always_ff @(posedge clk) begin
                if (clr) begin
                    wptr <= 5'd0;
                    rptr <= 5'd10;
                end else begin
                    wptr <= wptr + 5'd1;
                    rptr <= rptr + 5'd1;
                end
                mem[wptr] <= dly_din;
                rd <= mem[rptr];
                q_b <= rd;
            end
            assign dly_q = q_b;
        end else begin : g_hybrid
            logic [BRW-1:0] mem [0:31];
            logic [BRW-1:0] rd, q_b;
            logic [4:0] wptr, rptr;
            always_ff @(posedge clk) begin
                if (clr) begin
                    wptr <= 5'd0;
                    rptr <= 5'd10;
                end else begin
                    wptr <= wptr + 5'd1;
                    rptr <= rptr + 5'd1;
                end
                mem[wptr] <= dly_din[BRW-1:0];
                rd <= mem[rptr];
                q_b <= rd;
            end
            logic [SRW-1:0] sr [0:23];
            always_ff @(posedge clk) begin
                sr[0] <= dly_din[PACKW-1:BRW];
                for (int d = 1; d < 24; d++) sr[d] <= sr[d-1];
            end
            assign dly_q = {sr[23], q_b};
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int d = 0; d < RAWD; d++) dly_v[d] <= 1'b0;
        end else begin
            dly_v[0] <= r1_v;
            for (int d = 1; d < RAWD; d++) dly_v[d] <= dly_v[d-1];
        end
    end

    // ------------------------------------------------------------------ q1: first decision 7N, clip 24N
    logic [DW-1:0] q1_mag [0:NVALS-1];
    logic          q1_sgn [0:NVALS-1];
    logic [NVALS-1:0] q1_d2, q1_clip;
    logic [TW-1:0] q1_thr [0:7];
    logic [7:0]    q1_scale;
    logic          q1_v;

    always_ff @(posedge clk) begin
        if (clr) q1_v <= 1'b0; else q1_v <= dly_v[RAWD-1];
        q1_scale <= s12_scale;
        for (int m = 0; m < 8; m++) q1_thr[m] <= s12_thr[m];
        for (int i = 0; i < NVALS; i++) begin
            q1_mag[i]  <= dly_q[i*(DW+1) +: DW];
            q1_sgn[i]  <= dly_q[i*(DW+1) + DW];
            q1_d2[i]   <= (TW'(dly_q[i*(DW+1) +: DW]) > s12_thr[3]);
            q1_clip[i] <= (TW'(dly_q[i*(DW+1) +: DW]) > s12_thr[7]);
        end
    end

    // ------------------------------------------------------------------ q2: second decision 3N/14N
    logic [DW-1:0] q2_mag [0:NVALS-1];
    logic          q2_sgn [0:NVALS-1];
    logic [NVALS-1:0] q2_d2, q2_d1;
    logic [3:0]    q2_cliprec;
    logic [TW-1:0] q2_thr [0:7];
    logic [7:0]    q2_scale;
    logic          q2_v;

    always_ff @(posedge clk) begin
        if (clr) q2_v <= 1'b0; else q2_v <= q1_v;
        q2_scale <= q1_scale;
        for (int m = 0; m < 8; m++) q2_thr[m] <= q1_thr[m];
        for (int j = 0; j < 4; j++) begin
            logic [15:0] cbits;
            cbits = q1_clip[j*16 +: 16];
            q2_cliprec[j] <= (|cbits);
        end
        for (int i = 0; i < NVALS; i++) begin
            logic [TW-1:0] tsel;
            tsel = q1_d2[i] ? q1_thr[5] : q1_thr[1];
            q2_mag[i] <= q1_mag[i];
            q2_sgn[i] <= q1_sgn[i];
            q2_d2[i]  <= q1_d2[i];
            q2_d1[i]  <= (TW'(q1_mag[i]) > tsel);
        end
    end

    // ------------------------------------------------------------------ q3: third decision 1N/5N/10N/20N
    logic [DW-1:0] q3_mag [0:NVALS-1];
    logic          q3_sgn [0:NVALS-1];
    logic [NVALS-1:0] q3_d2, q3_d1, q3_d0;
    logic [3:0]    q3_cliprec;
    logic [7:0]    q3_scale;
    logic          q3_v;

    always_ff @(posedge clk) begin
        if (clr) q3_v <= 1'b0; else q3_v <= q2_v;
        q3_scale <= q2_scale;
        q3_cliprec <= q2_cliprec;
        for (int i = 0; i < NVALS; i++) begin
            logic [1:0] sel;
            logic [TW-1:0] tsel;
            sel = {q2_d2[i], q2_d1[i]};
            case (sel)
                2'b00: tsel = q2_thr[0];
                2'b01: tsel = q2_thr[2];
                2'b10: tsel = q2_thr[4];
                default: tsel = q2_thr[6];
            endcase
            q3_mag[i] <= q2_mag[i];
            q3_sgn[i] <= q2_sgn[i];
            q3_d2[i]  <= q2_d2[i];
            q3_d1[i]  <= q2_d1[i];
            q3_d0[i]  <= (TW'(q2_mag[i]) > tsel);
        end
    end

    // ------------------------------------------------------------------ q4: output register
    logic [255:0] pay_c;
    logic [63:0]  msk_c;

    always_comb begin
        pay_c = '0;
        msk_c = '0;
        for (int j = 0; j < 4; j++) begin
            for (int r = 0; r < 16; r++) begin
                int i;
                i = j*16 + r;
                pay_c[(j*64 + r*4) +: 4] = {q3_sgn[i], q3_d2[i], q3_d1[i], q3_d0[i]};
                msk_c[j*16 + r] = (!q3_sgn[i]) && (q3_mag[i] != '0);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) out_valid <= 1'b0; else out_valid <= q3_v;
        out_payload <= pay_c;
        out_msk     <= msk_c;
        out_scale   <= q3_scale;
        out_clip    <= q3_cliprec;
    end

endmodule
