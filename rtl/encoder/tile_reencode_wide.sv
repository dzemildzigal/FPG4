// tile_reencode_wide.sv
//
// Streaming TILE16 re-encoder. One full 16 by 16 tile enters and one TILE16 tile leaves every clock.
//
// Input format: sixteen 72-bit forward records, record r at in_tile[r*72 +: 72]. Each record carries sixteen
// four-bit payload codes in bits 63:0 and its own eight-bit scale code in bits 71:64.
// Output format: TILE16. out_payload[1023:0] holds sixteen rows of sixteen four-bit codes, row r at
// out_payload[r*64 +: 64]. out_scale[7:0] is the one tile scale code shared by all 256 values.
//
// The arithmetic uses the fact that a row has one scale code and only eight possible payload magnitudes.
// The decoder table for a row has eight entries. The encoder map for that row also has eight entries: each
// possible decoded magnitude maps to one output code under the tile scale. Every value in the row therefore
// selects a table entry instead of rebuilding a 48-bit value and running a 48-bit quantiser.
//
// Pipeline (fixed latency 34 clocks):
//   s0   input register
//   sa   scale exponent, products, first row maximum-code pair
//   sb   decode mode, shift amount, exponent, second maximum-code pair
//   sc   rounded row decode table, third maximum-code pair
//   sd   final row maximum input code
//   se   row maximum entry select
//   sf   row maximum octave
//   s1   row key {P, norm}
//   s2a  row-pair maximum
//   s2   four-row group maximum
//   s3a  group-pair maximum
//   s3b  tile maximum winner
//   s3c  low three amax shift bits
//   s3   high three amax shift bits and amax register
//   scale_snap, one shared instance, eight clocks
//   s4a  raw shift difference
//   s4b  clamped shift and eight thresholds
//   s4   per-row deltas and clip delta
//   s4d  row shift metadata
//   s5a  first thresholds
//   s5   first decision (7N)
//   s6a  second thresholds
//   s6   second decision (3N or 14N)
//   s7a  third thresholds
//   s7   third decision and four-bit map entry
//   s8   per-cell code and sign
//   s9   transpose selection and output register
//
// One tile per clock, no internal stall. No DSP.

`timescale 1ns/1ps

module tile_reencode_wide
  import fpg4_pkg::*;
#(
    parameter int unsigned PW  = 7,
    parameter int unsigned TAW = 8
)(
    input  logic          clk,
    input  logic          clr,

    input  logic          in_valid,
    output logic          in_ready,
    input  logic signed [8:0] p_exp,
    input  logic          up,
    input  logic          transpose,
    input  logic [1151:0] in_tile,

    output logic          out_valid,
    output logic [1023:0] out_payload,
    output logic [7:0]    out_scale,
    output logic          out_clip
);

    localparam int unsigned RECW = 72;
    localparam int unsigned PAYW = 64;

    assign in_ready = 1'b1;

    function automatic logic [3:0] mag_lut(input logic [2:0] k);
        case (k)
            3'd0: mag_lut = 4'd0;
            3'd1: mag_lut = 4'd1;
            3'd2: mag_lut = 4'd2;
            3'd3: mag_lut = 4'd3;
            3'd4: mag_lut = 4'd4;
            3'd5: mag_lut = 4'd6;
            3'd6: mag_lut = 4'd8;
            default: mag_lut = 4'd12;
        endcase
    endfunction

    function automatic logic [6:0] rshift_round(input logic [6:0] v, input logic [2:0] k);
        logic [7:0] tmp;
        begin
            tmp = 8'(v);
            case (k)
                3'd1: rshift_round = 7'((tmp + 8'd1)  >> 1);
                3'd2: rshift_round = 7'((tmp + 8'd2)  >> 2);
                3'd3: rshift_round = 7'((tmp + 8'd4)  >> 3);
                3'd4: rshift_round = 7'((tmp + 8'd8)  >> 4);
                3'd5: rshift_round = 7'((tmp + 8'd16) >> 5);
                3'd6: rshift_round = 7'((tmp + 8'd32) >> 6);
                3'd7: rshift_round = 7'((tmp + 8'd64) >> 7);
                default: rshift_round = 7'd0;
            endcase
        end
    endfunction

    function automatic logic [2:0] floorlog7(input logic [6:0] v);
        begin
            if (v[6])      floorlog7 = 3'd6;
            else if (v[5]) floorlog7 = 3'd5;
            else if (v[4]) floorlog7 = 3'd4;
            else if (v[3]) floorlog7 = 3'd3;
            else if (v[2]) floorlog7 = 3'd2;
            else if (v[1]) floorlog7 = 3'd1;
            else           floorlog7 = 3'd0;
        end
    endfunction

    // A row entry is M * 2^E, with M in 0..84. Compare it against B * 2^sft by using delta = E - sft:
    //   delta >= 0 : M << delta > B
    //   delta <  0 : M > B << (-delta)
    // B is at most 168 and M is at most 84, so a shift of eight or more decides the side directly.
    function automatic logic mpas(input logic [6:0] m, input logic signed [7:0] d, input logic [7:0] b);
        logic signed [7:0] nd;
        logic [13:0] lhs;
        logic [14:0] rhs;
        begin
            if (m == 7'd0) mpas = 1'b0;
            else if (!d[7]) begin
                if (d[6:0] >= 7'd8) mpas = 1'b1;
                else begin
                    lhs = 14'(m) << d[2:0];
                    mpas = (lhs > 14'(b));
                end
            end else begin
                nd = -d;
                if (nd >= 8'sd8) mpas = 1'b0;
                else begin
                    rhs = 15'(b) << nd[2:0];
                    mpas = (15'(m) > rhs);
                end
            end
        end
    endfunction

    // Threshold form of the magnitude compare: m * 2^d > b  iff  m > floor(b / 2^d) for d >= 0,
    // and m > b * 2^(-d) for d < 0. Return a capped 8-bit threshold so the comparator is 8 bits.
    function automatic logic [7:0] cmp_thresh(input logic [7:0] b, input logic signed [7:0] d);
        logic signed [8:0] nd;
        begin
            if (!d[7]) begin
                if (d[6:0] >= 7'd8) cmp_thresh = 8'd0;
                else begin
                    case (d[2:0])
                        3'd0: cmp_thresh = b;
                        3'd1: cmp_thresh = b >> 1;
                        3'd2: cmp_thresh = b >> 2;
                        3'd3: cmp_thresh = b >> 3;
                        3'd4: cmp_thresh = b >> 4;
                        3'd5: cmp_thresh = b >> 5;
                        3'd6: cmp_thresh = b >> 6;
                        default: cmp_thresh = b >> 7;
                    endcase
                end
            end else begin
                nd = -$signed({d[7], d});
                if (nd >= 9'sd8) cmp_thresh = 8'd128;
                else begin
                    case (nd[2:0])
                        3'd1: cmp_thresh = (b >= 8'd64) ? 8'd128 : (b << 1);
                        3'd2: cmp_thresh = (b >= 8'd32) ? 8'd128 : (b << 2);
                        3'd3: cmp_thresh = (b >= 8'd16) ? 8'd128 : (b << 3);
                        3'd4: cmp_thresh = (b >= 8'd8)  ? 8'd128 : (b << 4);
                        3'd5: cmp_thresh = (b >= 8'd4)  ? 8'd128 : (b << 5);
                        3'd6: cmp_thresh = (b >= 8'd2)  ? 8'd128 : (b << 6);
                        3'd7: cmp_thresh = (b >= 8'd1)  ? 8'd128 : 8'd0;
                        default: cmp_thresh = b;
                    endcase
                end
            end
        end
    endfunction

    // Apply a registered row shift metadata to one threshold. Positive delta divides the
    // threshold; negative delta multiplies it and caps at 128 (all 7-bit magnitudes are below 128).
    function automatic logic [7:0] apply_thresh(input logic [7:0] b, input logic neg,
                                                input logic big, input logic [2:0] sh);
        begin
            if (!neg) begin
                if (big) apply_thresh = 8'd0;
                else begin
                    case (sh)
                        3'd0: apply_thresh = b;
                        3'd1: apply_thresh = b >> 1;
                        3'd2: apply_thresh = b >> 2;
                        3'd3: apply_thresh = b >> 3;
                        3'd4: apply_thresh = b >> 4;
                        3'd5: apply_thresh = b >> 5;
                        3'd6: apply_thresh = b >> 6;
                        default: apply_thresh = b >> 7;
                    endcase
                end
            end else begin
                if (big) apply_thresh = 8'd128;
                else begin
                    case (sh)
                        3'd1: apply_thresh = (b >= 8'd64) ? 8'd128 : (b << 1);
                        3'd2: apply_thresh = (b >= 8'd32) ? 8'd128 : (b << 2);
                        3'd3: apply_thresh = (b >= 8'd16) ? 8'd128 : (b << 3);
                        3'd4: apply_thresh = (b >= 8'd8)  ? 8'd128 : (b << 4);
                        3'd5: apply_thresh = (b >= 8'd4)  ? 8'd128 : (b << 5);
                        3'd6: apply_thresh = (b >= 8'd2)  ? 8'd128 : (b << 6);
                        3'd7: apply_thresh = (b >= 8'd1)  ? 8'd128 : 8'd0;
                        default: apply_thresh = b;
                    endcase
                end
            end
        end
    endfunction

    // ------------------------------------------------------------------ s0: input register
    logic          s0_v, s0_up, s0_tr;
    logic signed [8:0] s0_p;
    logic [1151:0] s0_tile;

    always_ff @(posedge clk) begin
        if (clr) begin
            s0_v <= 1'b0;
        end else begin
            s0_v <= in_valid;
        end
        if (in_valid) begin
            s0_tile <= in_tile;
            s0_p    <= p_exp;
            s0_up   <= up;
            s0_tr   <= transpose;
        end
    end

    // ------------------------------------------------------------------ row decode pipeline
    // The row decode splits across eight register stages. One compare, one shift, or one
    // octave sits in each clock. The maximum input code tree also gets one level per clock.
    logic [2:0]  s0_kmag [16][16];

    generate
        for (genvar gr = 0; gr < 16; gr++) begin : g_row_extract
            for (genvar gc = 0; gc < 16; gc++) begin : g_col_extract
                assign s0_kmag[gr][gc] = s0_tile[gr*RECW + gc*4 +: 3];
            end
        end
    endgenerate

    // Stage A: scale exponent, products, and first maximum-code pair level.
    logic [1023:0] s0_pay_c;
    logic [895:0]  sa_prod_c;
    logic [143:0]  sa_sh_c;
    logic [383:0]  sa_k1_c;

    always_comb begin
        logic [7:0]        sc;
        logic [2:0]        nr;
        logic signed [8:0] e9, tmp9, sh9;
        logic [6:0]        prod;
        logic [2:0]        ka, kb;
        s0_pay_c = '0;
        sa_prod_c = '0;
        sa_sh_c = '0;
        sa_k1_c = '0;
        for (int r = 0; r < 16; r++) begin
            sc = s0_tile[r*RECW + 64 +: 8];
            nr = 3'd4 + {1'b0, sc[1:0]};
            e9 = $signed({3'b0, sc[7:2]});
            tmp9 = e9 + 9'sd34;
            sh9 = tmp9 - s0_p;
            for (int k = 0; k < 8; k++) begin
                prod = 7'(mag_lut(3'(k))) * 7'(nr);
                sa_prod_c[(r*8+k)*7 +: 7] = prod;
            end
            sa_sh_c[r*9 +: 9] = sh9;
            for (int p = 0; p < 8; p++) begin
                ka = s0_kmag[r][2*p];
                kb = s0_kmag[r][2*p+1];
                sa_k1_c[(r*8+p)*3 +: 3] = (ka >= kb) ? ka : kb;
            end
            s0_pay_c[r*64 +: 64] = s0_tile[r*RECW +: 64];
        end
    end

    logic          sa_v, sa_up, sa_tr;
    logic signed [8:0] sa_p;
    logic [1023:0] sa_pay;
    logic [895:0]  sa_prod;
    logic [143:0]  sa_sh;
    logic [383:0]  sa_k1;

    always_ff @(posedge clk) begin
        if (clr) sa_v <= 1'b0; else sa_v <= s0_v;
        sa_up <= s0_up; sa_tr <= s0_tr; sa_p <= s0_p;
        sa_pay <= s0_pay_c;
        sa_prod <= sa_prod_c;
        sa_sh <= sa_sh_c;
        sa_k1 <= sa_k1_c;
    end

    // Stage B: decode mode (positive, negative shift, zero), shift amount, exponent, second code level.
    logic [31:0]  sb_mode_c;
    logic [47:0]  sb_ks_c;
    logic [95:0]  sb_E_c;
    logic [191:0] sb_k2_c;

    always_comb begin
        logic signed [8:0] sh;
        logic signed [9:0] negsh;
        logic [2:0] ka, kb;
        sb_mode_c = '0;
        sb_ks_c = '0;
        sb_E_c = '0;
        sb_k2_c = '0;
        for (int r = 0; r < 16; r++) begin
            sh = $signed(sa_sh[r*9 +: 9]);
            negsh = -$signed({sh[8], sh});
            if (!sh[8]) begin
                if (sh <= 9'sd47) begin
                    sb_mode_c[r*2 +: 2] = 2'd1;
                    sb_E_c[r*6 +: 6] = 6'(sh);
                end else begin
                    sb_mode_c[r*2 +: 2] = 2'd0;
                end
            end else if (negsh >= 10'sd1 && negsh <= 10'sd7) begin
                sb_mode_c[r*2 +: 2] = 2'd2;
                sb_ks_c[r*3 +: 3] = 3'(negsh);
            end
            for (int p = 0; p < 4; p++) begin
                ka = sa_k1[(r*8+2*p)*3 +: 3];
                kb = sa_k1[(r*8+2*p+1)*3 +: 3];
                sb_k2_c[(r*4+p)*3 +: 3] = (ka >= kb) ? ka : kb;
            end
        end
    end

    logic          sb_v, sb_up, sb_tr;
    logic signed [8:0] sb_p;
    logic [1023:0] sb_pay;
    logic [895:0]  sb_prod;
    logic [31:0]   sb_mode;
    logic [47:0]   sb_ks;
    logic [95:0]   sb_E;
    logic [191:0]  sb_k2;

    always_ff @(posedge clk) begin
        if (clr) sb_v <= 1'b0; else sb_v <= sa_v;
        sb_up <= sa_up; sb_tr <= sa_tr; sb_p <= sa_p;
        sb_pay <= sa_pay;
        sb_prod <= sa_prod;
        sb_mode <= sb_mode_c;
        sb_ks <= sb_ks_c;
        sb_E <= sb_E_c;
        sb_k2 <= sb_k2_c;
    end

    // Stage C: apply the rounding shift to each row entry; third maximum-code level.
    (* shreg_extract = "no" *)
    logic [895:0] sc_mtab_c;
    logic [95:0]  sc_k3_c;

    always_comb begin
        logic [2:0] md;
        logic [2:0] ks;
        logic [7:0] half_v;
        logic [7:0] sum_v;
        logic [6:0] prod;
        logic [2:0] ka, kb;
        sc_mtab_c = '0;
        sc_k3_c = '0;
        for (int r = 0; r < 16; r++) begin
            md = sb_mode[r*2 +: 2];
            ks = sb_ks[r*3 +: 3];
            case (ks)
                3'd1: half_v = 8'd1;
                3'd2: half_v = 8'd2;
                3'd3: half_v = 8'd4;
                3'd4: half_v = 8'd8;
                3'd5: half_v = 8'd16;
                3'd6: half_v = 8'd32;
                3'd7: half_v = 8'd64;
                default: half_v = 8'd0;
            endcase
            for (int k = 0; k < 8; k++) begin
                prod = sb_prod[(r*8+k)*7 +: 7];
                sum_v = 8'(prod) + half_v;
                if (md == 2'd1)      sc_mtab_c[(r*8+k)*7 +: 7] = prod;
                else if (md == 2'd2) sc_mtab_c[(r*8+k)*7 +: 7] = 7'(sum_v >> ks);
                else                 sc_mtab_c[(r*8+k)*7 +: 7] = 7'd0;
            end
            for (int p = 0; p < 2; p++) begin
                ka = sb_k2[(r*4+2*p)*3 +: 3];
                kb = sb_k2[(r*4+2*p+1)*3 +: 3];
                sc_k3_c[(r*2+p)*3 +: 3] = (ka >= kb) ? ka : kb;
            end
        end
    end

    logic          sc_v, sc_up, sc_tr;
    logic signed [8:0] sc_p;
    logic [1023:0] sc_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  sc_mtab;
    logic [95:0]   sc_E;
    logic [95:0]   sc_k3;

    always_ff @(posedge clk) begin
        if (clr) sc_v <= 1'b0; else sc_v <= sb_v;
        sc_up <= sb_up; sc_tr <= sb_tr; sc_p <= sb_p;
        sc_pay <= sb_pay;
        sc_mtab <= sc_mtab_c;
        sc_E <= sb_E;
        sc_k3 <= sc_k3_c;
    end

    // Stage D: final maximum input code.
    logic [47:0] sd_km_c;

    always_comb begin
        logic [2:0] ka, kb;
        sd_km_c = '0;
        for (int r = 0; r < 16; r++) begin
            ka = sc_k3[(r*2+0)*3 +: 3];
            kb = sc_k3[(r*2+1)*3 +: 3];
            sd_km_c[r*3 +: 3] = (ka >= kb) ? ka : kb;
        end
    end

    logic          sd_v, sd_up, sd_tr;
    logic signed [8:0] sd_p;
    logic [1023:0] sd_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  sd_mtab;
    logic [95:0]   sd_E;
    logic [47:0]   sd_km;

    always_ff @(posedge clk) begin
        if (clr) sd_v <= 1'b0; else sd_v <= sc_v;
        sd_up <= sc_up; sd_tr <= sc_tr; sd_p <= sc_p;
        sd_pay <= sc_pay;
        sd_mtab <= sc_mtab;
        sd_E <= sc_E;
        sd_km <= sd_km_c;
    end

    // Stage E: select the entry named by the row's largest input magnitude code.
    logic [111:0] se_Mmax_c;

    always_comb begin
        logic [2:0] kk;
        logic [6:0] mv;
        se_Mmax_c = '0;
        for (int r = 0; r < 16; r++) begin
            kk = sd_km[r*3 +: 3];
            case (kk)
                3'd0: mv = sd_mtab[(r*8+0)*7 +: 7];
                3'd1: mv = sd_mtab[(r*8+1)*7 +: 7];
                3'd2: mv = sd_mtab[(r*8+2)*7 +: 7];
                3'd3: mv = sd_mtab[(r*8+3)*7 +: 7];
                3'd4: mv = sd_mtab[(r*8+4)*7 +: 7];
                3'd5: mv = sd_mtab[(r*8+5)*7 +: 7];
                3'd6: mv = sd_mtab[(r*8+6)*7 +: 7];
                default: mv = sd_mtab[(r*8+7)*7 +: 7];
            endcase
            se_Mmax_c[r*7 +: 7] = mv;
        end
    end

    logic          se_v, se_up, se_tr;
    logic signed [8:0] se_p;
    logic [1023:0] se_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  se_mtab;
    logic [95:0]   se_E;
    logic [111:0]  se_Mmax;

    always_ff @(posedge clk) begin
        if (clr) se_v <= 1'b0; else se_v <= sd_v;
        se_up <= sd_up; se_tr <= sd_tr; se_p <= sd_p;
        se_pay <= sd_pay;
        se_mtab <= sd_mtab;
        se_E <= sd_E;
        se_Mmax <= se_Mmax_c;
    end

    // Stage F: octave of the row maximum.
    logic [47:0] sf_lg_c;

    always_comb begin
        sf_lg_c = '0;
        for (int r = 0; r < 16; r++)
            sf_lg_c[r*3 +: 3] = floorlog7(se_Mmax[r*7 +: 7]);
    end

    logic          sf_v, sf_up, sf_tr;
    logic signed [8:0] sf_p;
    logic [1023:0] sf_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  sf_mtab;
    logic [95:0]   sf_E;
    logic [111:0]  sf_Mmax;
    logic [47:0]   sf_lg;

    always_ff @(posedge clk) begin
        if (clr) sf_v <= 1'b0; else sf_v <= se_v;
        sf_up <= se_up; sf_tr <= se_tr; sf_p <= se_p;
        sf_pay <= se_pay;
        sf_mtab <= se_mtab;
        sf_E <= se_E;
        sf_Mmax <= se_Mmax;
        sf_lg <= sf_lg_c;
    end

    // Stage G: the row key used by the tile maximum tree.
    (* shreg_extract = "no" *)
    logic [895:0]  s1_mtab_c;
    logic [95:0]   s1_E_c;
    logic [111:0]  s1_Mmax_c;
    logic [95:0]   s1_P_c;
    logic [111:0]  s1_norm_c;

    always_comb begin
        logic [5:0] etmp;
        logic [6:0] mmax;
        logic [2:0] lg;
        logic [5:0] pval;
        logic [6:0] nval;
        s1_mtab_c = sf_mtab;
        s1_E_c = sf_E;
        s1_Mmax_c = sf_Mmax;
        s1_P_c = '0;
        s1_norm_c = '0;
        for (int r = 0; r < 16; r++) begin
            etmp = sf_E[r*6 +: 6];
            mmax = sf_Mmax[r*7 +: 7];
            lg = sf_lg[r*3 +: 3];
            if (mmax == 7'd0) begin
                pval = 6'd0; nval = 7'd0;
            end else begin
                pval = {1'b0, etmp} + {3'b0, lg};
                nval = 7'(mmax << (3'd6 - lg));
            end
            s1_P_c[r*6 +: 6] = pval;
            s1_norm_c[r*7 +: 7] = nval;
        end
    end

    logic          s1_v, s1_up, s1_tr;
    logic signed [8:0] s1_p;
    logic [1023:0] s1_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s1_mtab;
    logic [95:0]   s1_E;
    logic [111:0]  s1_Mmax;
    logic [95:0]   s1_P;
    logic [111:0]  s1_norm;

    always_ff @(posedge clk) begin
        if (clr) s1_v <= 1'b0; else s1_v <= sf_v;
        s1_up <= sf_up; s1_tr <= sf_tr; s1_p <= sf_p;
        s1_pay <= sf_pay;
        s1_mtab <= s1_mtab_c;
        s1_E <= s1_E_c;
        s1_Mmax <= s1_Mmax_c;
        s1_P <= s1_P_c;
        s1_norm <= s1_norm_c;
    end

    // ------------------------------------------------------------------ s2a: pair maximums
    // One 13-bit key compare per stage. Every compare has its own register, so the tile
    // maximum tree never puts two compare chains in one clock.
    logic [47:0] s2a_P_c;
    logic [55:0] s2a_norm_c;
    logic [55:0] s2a_Mmax_c;
    logic [47:0] s2a_E_c;

    always_comb begin
        logic [12:0] ka, kb;
        logic        sw;
        logic [5:0]  pp;
        logic [6:0]  nn, mm;
        logic [5:0]  ee;
        s2a_P_c = '0; s2a_norm_c = '0; s2a_Mmax_c = '0; s2a_E_c = '0;
        for (int idx = 0; idx < 8; idx++) begin
            int g, ppair, ra, rb;
            g = idx / 2;
            ppair = idx % 2;
            ra = 4*g + 2*ppair;
            rb = ra + 1;
            ka = {s1_P[ra*6 +: 6], s1_norm[ra*7 +: 7]};
            kb = {s1_P[rb*6 +: 6], s1_norm[rb*7 +: 7]};
            sw = (ka >= kb);
            pp = sw ? s1_P[ra*6 +: 6] : s1_P[rb*6 +: 6];
            nn = sw ? s1_norm[ra*7 +: 7] : s1_norm[rb*7 +: 7];
            mm = sw ? s1_Mmax[ra*7 +: 7] : s1_Mmax[rb*7 +: 7];
            ee = sw ? s1_E[ra*6 +: 6] : s1_E[rb*6 +: 6];
            s2a_P_c[idx*6 +: 6] = pp;
            s2a_norm_c[idx*7 +: 7] = nn;
            s2a_Mmax_c[idx*7 +: 7] = mm;
            s2a_E_c[idx*6 +: 6] = ee;
        end
    end

    logic          s2a_v, s2a_up, s2a_tr;
    logic signed [8:0] s2a_p;
    logic [1023:0] s2a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s2a_mtab;
    logic [95:0]   s2a_E;
    logic [47:0]   s2a_P;
    logic [55:0]   s2a_norm;
    logic [55:0]   s2a_Mmax;
    logic [47:0]   s2a_Er;

    always_ff @(posedge clk) begin
        if (clr) s2a_v <= 1'b0; else s2a_v <= s1_v;
        s2a_up <= s1_up; s2a_tr <= s1_tr; s2a_p <= s1_p;
        s2a_pay <= s1_pay;
        s2a_mtab <= s1_mtab;
        s2a_E <= s1_E;
        s2a_P <= s2a_P_c;
        s2a_norm <= s2a_norm_c;
        s2a_Mmax <= s2a_Mmax_c;
        s2a_Er <= s2a_E_c;
    end

    // ------------------------------------------------------------------ s2b: four-row group maximums
    logic [5:0]  g2_P_c [4];
    logic [6:0]  g2_norm_c [4];
    logic [6:0]  g2_Mmax_c [4];
    logic [5:0]  g2_E_c [4];

    always_comb begin
        logic [12:0] k01, k23;
        logic        sw;
        for (int g = 0; g < 4; g++) begin
            int ia, ib;
            ia = 2*g;
            ib = 2*g + 1;
            k01 = {s2a_P[ia*6 +: 6], s2a_norm[ia*7 +: 7]};
            k23 = {s2a_P[ib*6 +: 6], s2a_norm[ib*7 +: 7]};
            sw = (k01 >= k23);
            g2_P_c[g] = sw ? s2a_P[ia*6 +: 6] : s2a_P[ib*6 +: 6];
            g2_norm_c[g] = sw ? s2a_norm[ia*7 +: 7] : s2a_norm[ib*7 +: 7];
            g2_Mmax_c[g] = sw ? s2a_Mmax[ia*7 +: 7] : s2a_Mmax[ib*7 +: 7];
            g2_E_c[g] = sw ? s2a_Er[ia*6 +: 6] : s2a_Er[ib*6 +: 6];
        end
    end

    logic          s2_v, s2_up, s2_tr;
    logic signed [8:0] s2_p;
    logic [1023:0] s2_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s2_mtab;
    logic [95:0]   s2_E;
    logic [5:0]    s2_gP [4];
    logic [6:0]    s2_gnorm [4];
    logic [6:0]    s2_gMmax [4];
    logic [5:0]    s2_gE [4];

    always_ff @(posedge clk) begin
        if (clr) s2_v <= 1'b0; else s2_v <= s2a_v;
        s2_up <= s2a_up; s2_tr <= s2a_tr; s2_p <= s2a_p;
        s2_pay <= s2a_pay;
        s2_mtab <= s2a_mtab;
        s2_E <= s2a_E;
        for (int g = 0; g < 4; g++) begin
            s2_gP[g] <= g2_P_c[g];
            s2_gnorm[g] <= g2_norm_c[g];
            s2_gMmax[g] <= g2_Mmax_c[g];
            s2_gE[g] <= g2_E_c[g];
        end
    end

    // ------------------------------------------------------------------ s3a: pair of group maximums
    logic [12:0] s3a_k_c [2];
    logic [6:0]  s3a_M_c [2];
    logic [5:0]  s3a_E_c [2];

    always_comb begin
        logic [12:0] ka, kb;
        logic        sw;
        for (int p = 0; p < 2; p++) begin
            int ga, gb;
            ga = 2*p;
            gb = 2*p + 1;
            ka = {s2_gP[ga], s2_gnorm[ga]};
            kb = {s2_gP[gb], s2_gnorm[gb]};
            sw = (ka >= kb);
            s3a_k_c[p] = sw ? ka : kb;
            s3a_M_c[p] = sw ? s2_gMmax[ga] : s2_gMmax[gb];
            s3a_E_c[p] = sw ? s2_gE[ga] : s2_gE[gb];
        end
    end

    logic          s3a_v, s3a_up, s3a_tr;
    logic signed [8:0] s3a_p;
    logic [1023:0] s3a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s3a_mtab;
    logic [95:0]   s3a_E;
    logic [12:0]   s3a_k [2];
    logic [6:0]    s3a_M [2];
    logic [5:0]    s3a_Ew [2];

    always_ff @(posedge clk) begin
        if (clr) s3a_v <= 1'b0; else s3a_v <= s2_v;
        s3a_up <= s2_up; s3a_tr <= s2_tr; s3a_p <= s2_p;
        s3a_pay <= s2_pay;
        s3a_mtab <= s2_mtab;
        s3a_E <= s2_E;
        for (int p = 0; p < 2; p++) begin
            s3a_k[p] <= s3a_k_c[p];
            s3a_M[p] <= s3a_M_c[p];
            s3a_Ew[p] <= s3a_E_c[p];
        end
    end

    // ------------------------------------------------------------------ s3b: tile maximum winner
    logic          s3b_v, s3b_up, s3b_tr;
    logic signed [8:0] s3b_p;
    logic [1023:0] s3b_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s3b_mtab;
    logic [95:0]   s3b_E;
    logic [6:0]    s3b_Mwin;
    logic [5:0]    s3b_Ewin;

    logic [6:0] winM_c;
    logic [5:0] winE_c;

    always_comb begin
        logic sw;
        sw = (s3a_k[0] >= s3a_k[1]);
        winM_c = sw ? s3a_M[0] : s3a_M[1];
        winE_c = sw ? s3a_Ew[0] : s3a_Ew[1];
    end

    always_ff @(posedge clk) begin
        if (clr) s3b_v <= 1'b0; else s3b_v <= s3a_v;
        s3b_up <= s3a_up; s3b_tr <= s3a_tr; s3b_p <= s3a_p;
        s3b_pay <= s3a_pay;
        s3b_mtab <= s3a_mtab;
        s3b_E <= s3a_E;
        s3b_Mwin <= winM_c;
        s3b_Ewin <= winE_c;
    end

    // ------------------------------------------------------------------ s3c: low three shift bits
    logic [13:0] part_c;

    always_comb begin
        case (s3b_Ewin[2:0])
            3'd0: part_c = 14'(s3b_Mwin);
            3'd1: part_c = 14'(s3b_Mwin) << 1;
            3'd2: part_c = 14'(s3b_Mwin) << 2;
            3'd3: part_c = 14'(s3b_Mwin) << 3;
            3'd4: part_c = 14'(s3b_Mwin) << 4;
            3'd5: part_c = 14'(s3b_Mwin) << 5;
            3'd6: part_c = 14'(s3b_Mwin) << 6;
            default: part_c = 14'(s3b_Mwin) << 7;
        endcase
    end

    logic          s3c_v, s3c_up, s3c_tr;
    logic signed [8:0] s3c_p;
    logic [1023:0] s3c_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s3c_mtab;
    logic [95:0]   s3c_E;
    logic [6:0]    s3c_Mwin;
    logic [5:0]    s3c_Ewin;
    logic [13:0]   s3c_part;

    always_ff @(posedge clk) begin
        if (clr) s3c_v <= 1'b0; else s3c_v <= s3b_v;
        s3c_up <= s3b_up; s3c_tr <= s3b_tr; s3c_p <= s3b_p;
        s3c_pay <= s3b_pay;
        s3c_mtab <= s3b_mtab;
        s3c_E <= s3b_E;
        s3c_Mwin <= s3b_Mwin;
        s3c_Ewin <= s3b_Ewin;
        s3c_part <= part_c;
    end

    // ------------------------------------------------------------------ s3d: high shift bits and amax
    logic [47:0] amax_c;

    always_comb begin
        case (s3c_Ewin[5:3])
            3'd0: amax_c = 48'(s3c_part);
            3'd1: amax_c = 48'(s3c_part) << 8;
            3'd2: amax_c = 48'(s3c_part) << 16;
            3'd3: amax_c = 48'(s3c_part) << 24;
            3'd4: amax_c = 48'(s3c_part) << 32;
            3'd5: amax_c = 48'(s3c_part) << 40;
            default: amax_c = 48'd0;
        endcase
    end

    logic          s3_v, s3_up, s3_tr;
    logic signed [8:0] s3_p;
    logic [1023:0] s3_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s3_mtab;
    logic [95:0]   s3_E;
    logic [47:0]   s3_amax;
    logic [6:0]    s3_Mwin;
    logic [5:0]    s3_Ewin;

    always_ff @(posedge clk) begin
        if (clr) s3_v <= 1'b0; else s3_v <= s3c_v;
        s3_up <= s3c_up; s3_tr <= s3c_tr; s3_p <= s3c_p;
        s3_pay <= s3c_pay;
        s3_mtab <= s3c_mtab;
        s3_E <= s3c_E;
        s3_amax <= amax_c;
        s3_Mwin <= s3c_Mwin;
        s3_Ewin <= s3c_Ewin;
    end

    // ------------------------------------------------------------------ shared scale snap
    scale_t snap_code;
    logic   snap_valid;
    scale_snap #(.FMT(SCALE_UE6M2)) u_snap (
        .clk(clk),
        .in_valid(s3_v),
        .p_exp(s3_p),
        .amax(s3_amax),
        .up(s3_up),
        .code(snap_code),
        .out_valid(snap_valid)
    );

    // Delay the tile data by the eight scale_snap clocks.
    localparam int unsigned SNAP_LAT = 8;
    logic [SNAP_LAT-1:0] dly_v;
    logic [1023:0] dly_pay [0:SNAP_LAT-1];
    (* shreg_extract = "no" *)
    logic [895:0]  dly_mtab [0:SNAP_LAT-1];
    logic [95:0]   dly_E [0:SNAP_LAT-1];
    logic signed [8:0] dly_p [0:SNAP_LAT-1];
    logic [SNAP_LAT-1:0] dly_up, dly_tr;
    logic [6:0]    dly_Mwin [0:SNAP_LAT-1];
    logic [5:0]    dly_Ewin [0:SNAP_LAT-1];

    always_ff @(posedge clk) begin
        dly_v[0] <= s3_v;
        dly_pay[0] <= s3_pay;
        dly_mtab[0] <= s3_mtab;
        dly_E[0] <= s3_E;
        dly_p[0] <= s3_p;
        dly_up[0] <= s3_up;
        dly_tr[0] <= s3_tr;
        dly_Mwin[0] <= s3_Mwin;
        dly_Ewin[0] <= s3_Ewin;
        for (int d = 1; d < SNAP_LAT; d++) begin
            dly_v[d] <= dly_v[d-1];
            dly_pay[d] <= dly_pay[d-1];
            dly_mtab[d] <= dly_mtab[d-1];
            dly_E[d] <= dly_E[d-1];
            dly_p[d] <= dly_p[d-1];
            dly_up[d] <= dly_up[d-1];
            dly_tr[d] <= dly_tr[d-1];
            dly_Mwin[d] <= dly_Mwin[d-1];
            dly_Ewin[d] <= dly_Ewin[d-1];
        end
    end

    // ------------------------------------------------------------------ s4a: raw shift difference
    logic signed [9:0] sft_raw_c;

    always_comb begin
        logic signed [9:0] eraw10, p10;
        eraw10 = $signed({4'b0, snap_code[7:2]});
        p10 = $signed({dly_p[SNAP_LAT-1][8], dly_p[SNAP_LAT-1]});
        sft_raw_c = eraw10 + 10'sd33 - p10;
    end

    logic          s4a_v, s4a_tr;
    logic [7:0]    s4a_scale;
    logic [1023:0] s4a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s4a_mtab;
    logic [95:0]   s4a_E;
    logic [6:0]    s4a_Mwin;
    logic [5:0]    s4a_Ewin;
    logic signed [9:0] s4a_sftraw;

    always_ff @(posedge clk) begin
        if (clr) s4a_v <= 1'b0; else s4a_v <= snap_valid;
        if (snap_valid) begin
            s4a_tr <= dly_tr[SNAP_LAT-1];
            s4a_scale <= snap_code;
            s4a_pay <= dly_pay[SNAP_LAT-1];
            s4a_mtab <= dly_mtab[SNAP_LAT-1];
            s4a_E <= dly_E[SNAP_LAT-1];
            s4a_Mwin <= dly_Mwin[SNAP_LAT-1];
            s4a_Ewin <= dly_Ewin[SNAP_LAT-1];
            s4a_sftraw <= sft_raw_c;
        end
    end

    // ------------------------------------------------------------------ s4b: clamped shift and thresholds
    logic signed [6:0] sft_c;
    logic [63:0]      b_c;

    always_comb begin
        logic [2:0] nt;
        if (s4a_sftraw > 10'sd63) sft_c = 7'sd63;
        else if (s4a_sftraw < -10'sd63) sft_c = -7'sd63;
        else sft_c = 7'(s4a_sftraw);
        nt = 3'd4 + {1'b0, s4a_scale[1:0]};
        b_c[0*8 +: 8] = 8'd1  * 8'(nt);
        b_c[1*8 +: 8] = 8'd3  * 8'(nt);
        b_c[2*8 +: 8] = 8'd5  * 8'(nt);
        b_c[3*8 +: 8] = 8'd7  * 8'(nt);
        b_c[4*8 +: 8] = 8'd10 * 8'(nt);
        b_c[5*8 +: 8] = 8'd14 * 8'(nt);
        b_c[6*8 +: 8] = 8'd20 * 8'(nt);
        b_c[7*8 +: 8] = 8'd24 * 8'(nt);
    end

    logic          s4b_v, s4b_tr;
    logic [7:0]    s4b_scale;
    logic [1023:0] s4b_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s4b_mtab;
    logic [95:0]   s4b_E;
    logic [6:0]    s4b_Mwin;
    logic [5:0]    s4b_Ewin;
    logic signed [6:0] s4b_sft;
    logic [63:0]   s4b_b;

    always_ff @(posedge clk) begin
        if (clr) s4b_v <= 1'b0; else s4b_v <= s4a_v;
        s4b_tr <= s4a_tr; s4b_scale <= s4a_scale; s4b_pay <= s4a_pay;
        s4b_mtab <= s4a_mtab; s4b_E <= s4a_E;
        s4b_Mwin <= s4a_Mwin; s4b_Ewin <= s4a_Ewin;
        s4b_sft <= sft_c;
        s4b_b <= b_c;
    end

    // ------------------------------------------------------------------ s4c: per-row deltas
    logic          s4_v, s4_tr;
    logic [7:0]    s4_scale;
    logic [1023:0] s4_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s4_mtab;
    logic [127:0]  s4_delta;
    logic [63:0]   s4_b;
    logic [6:0]    s4_Mwin;
    logic signed [7:0] s4_clipdelta;

    logic [127:0] delta_c;
    logic signed [7:0] clipdelta_c;

    always_comb begin
        logic signed [7:0] sft8, de8;
        sft8 = $signed({s4b_sft[6], s4b_sft});
        for (int r = 0; r < 16; r++) begin
            de8 = $signed({2'b0, s4b_E[r*6 +: 6]}) - sft8;
            delta_c[r*8 +: 8] = de8;
        end
        clipdelta_c = $signed({2'b0, s4b_Ewin}) - sft8;
    end

    always_ff @(posedge clk) begin
        if (clr) s4_v <= 1'b0; else s4_v <= s4b_v;
        s4_tr <= s4b_tr; s4_scale <= s4b_scale; s4_pay <= s4b_pay;
        s4_mtab <= s4b_mtab;
        s4_delta <= delta_c;
        s4_b <= s4b_b;
        s4_Mwin <= s4b_Mwin;
        s4_clipdelta <= clipdelta_c;
    end

    // ------------------------------------------------------------------ s4d: row shift metadata
    // Store the shift amount, side and large-shift flag once per row. All three decisions
    // reuse the same metadata, and the threshold stage no longer subtracts or negates.
    logic [15:0] md_neg_c, md_big_c;
    logic [47:0] md_sh_c;
    logic        clip_neg_c, clip_big_c;
    logic [2:0]  clip_sh_c;

    always_comb begin
        logic signed [8:0] nd;
        logic [7:0] mag8;
        logic signed [7:0] d;
        md_neg_c = '0; md_big_c = '0; md_sh_c = '0;
        for (int r = 0; r < 16; r++) begin
            d = $signed(s4_delta[r*8 +: 8]);
            nd = -$signed({d[7], d});
            md_neg_c[r] = d[7];
            mag8 = d[7] ? nd[7:0] : {1'b0, d[6:0]};
            md_big_c[r] = (mag8 >= 8'd8);
            md_sh_c[r*3 +: 3] = mag8[2:0];
        end
        nd = -$signed({s4_clipdelta[7], s4_clipdelta});
        clip_neg_c = s4_clipdelta[7];
        mag8 = s4_clipdelta[7] ? nd[7:0] : {1'b0, s4_clipdelta[6:0]};
        clip_big_c = (mag8 >= 8'd8);
        clip_sh_c = mag8[2:0];
    end

    logic          s4d_v, s4d_tr;
    logic [7:0]    s4d_scale;
    logic [1023:0] s4d_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s4d_mtab;
    logic [63:0]   s4d_b;
    logic [6:0]    s4d_Mwin;
    logic [15:0]   s4d_neg, s4d_big;
    logic [47:0]   s4d_sh;
    logic          s4d_clipneg, s4d_clipbig;
    logic [2:0]    s4d_clipsh;

    always_ff @(posedge clk) begin
        if (clr) s4d_v <= 1'b0; else s4d_v <= s4_v;
        s4d_tr <= s4_tr; s4d_scale <= s4_scale; s4d_pay <= s4_pay;
        s4d_mtab <= s4_mtab;
        s4d_b <= s4_b;
        s4d_Mwin <= s4_Mwin;
        s4d_neg <= md_neg_c;
        s4d_big <= md_big_c;
        s4d_sh <= md_sh_c;
        s4d_clipneg <= clip_neg_c;
        s4d_clipbig <= clip_big_c;
        s4d_clipsh <= clip_sh_c;
    end

    // ------------------------------------------------------------------ s5a: first thresholds
    logic [127:0] s5a_thr_c;
    logic [7:0]   s5a_clipthr_c;

    always_comb begin
        logic [7:0] b7, b24;
        b7 = s4d_b[3*8 +: 8];
        b24 = s4d_b[7*8 +: 8];
        for (int r = 0; r < 16; r++) begin
            s5a_thr_c[r*8 +: 8] = apply_thresh(b7, s4d_neg[r], s4d_big[r], s4d_sh[r*3 +: 3]);
        end
        s5a_clipthr_c = apply_thresh(b24, s4d_clipneg, s4d_clipbig, s4d_clipsh);
    end

    logic          s5a_v, s5a_tr;
    logic [7:0]    s5a_scale;
    logic [1023:0] s5a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s5a_mtab;
    logic [63:0]   s5a_b;
    logic [15:0]   s5a_neg, s5a_big;
    logic [47:0]   s5a_sh;
    logic [127:0]  s5a_thr;
    logic [6:0]    s5a_Mwin;
    logic [7:0]    s5a_clipthr;

    always_ff @(posedge clk) begin
        if (clr) s5a_v <= 1'b0; else s5a_v <= s4d_v;
        s5a_tr <= s4d_tr; s5a_scale <= s4d_scale; s5a_pay <= s4d_pay;
        s5a_mtab <= s4d_mtab; s5a_b <= s4d_b;
        s5a_neg <= s4d_neg; s5a_big <= s4d_big; s5a_sh <= s4d_sh;
        s5a_thr <= s5a_thr_c;
        s5a_Mwin <= s4d_Mwin;
        s5a_clipthr <= s5a_clipthr_c;
    end

    // ------------------------------------------------------------------ s5b: first decision (7N)
    logic          s5_v, s5_tr, s5_clip;
    logic [7:0]    s5_scale;
    logic [1023:0] s5_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s5_mtab;
    logic [63:0]   s5_b;
    logic [15:0]   s5_neg, s5_big;
    logic [47:0]   s5_sh;
    logic [127:0]  s5_d2;

    logic [127:0] d2_c;
    logic clip_c;

    always_comb begin
        logic [6:0] m;
        for (int r = 0; r < 16; r++) begin
            for (int k = 0; k < 8; k++) begin
                m = s5a_mtab[(r*8+k)*7 +: 7];
                d2_c[(r*8+k)] = ({1'b0, m} > s5a_thr[r*8 +: 8]);
            end
        end
        clip_c = ({1'b0, s5a_Mwin} > s5a_clipthr);
    end

    always_ff @(posedge clk) begin
        if (clr) s5_v <= 1'b0; else s5_v <= s5a_v;
        s5_tr <= s5a_tr; s5_scale <= s5a_scale; s5_pay <= s5a_pay;
        s5_mtab <= s5a_mtab; s5_b <= s5a_b;
        s5_neg <= s5a_neg; s5_big <= s5a_big; s5_sh <= s5a_sh;
        s5_d2 <= d2_c;
        s5_clip <= clip_c;
    end

    // ------------------------------------------------------------------ s6a: second thresholds
    logic [127:0] s6a_tlo_c, s6a_thi_c;

    always_comb begin
        logic [7:0] b3, b14;
        b3  = s5_b[1*8 +: 8];
        b14 = s5_b[5*8 +: 8];
        for (int r = 0; r < 16; r++) begin
            s6a_tlo_c[r*8 +: 8] = apply_thresh(b3, s5_neg[r], s5_big[r], s5_sh[r*3 +: 3]);
            s6a_thi_c[r*8 +: 8] = apply_thresh(b14, s5_neg[r], s5_big[r], s5_sh[r*3 +: 3]);
        end
    end

    logic          s6a_v, s6a_tr, s6a_clip;
    logic [7:0]    s6a_scale;
    logic [1023:0] s6a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s6a_mtab;
    logic [63:0]   s6a_b;
    logic [15:0]   s6a_neg, s6a_big;
    logic [47:0]   s6a_sh;
    logic [127:0]  s6a_d2;
    logic [127:0]  s6a_tlo, s6a_thi;

    always_ff @(posedge clk) begin
        if (clr) s6a_v <= 1'b0; else s6a_v <= s5_v;
        s6a_tr <= s5_tr; s6a_clip <= s5_clip; s6a_scale <= s5_scale;
        s6a_pay <= s5_pay; s6a_mtab <= s5_mtab; s6a_b <= s5_b;
        s6a_neg <= s5_neg; s6a_big <= s5_big; s6a_sh <= s5_sh;
        s6a_d2 <= s5_d2;
        s6a_tlo <= s6a_tlo_c;
        s6a_thi <= s6a_thi_c;
    end

    // ------------------------------------------------------------------ s6b: second decision (3N or 14N)
    logic          s6_v, s6_tr, s6_clip;
    logic [7:0]    s6_scale;
    logic [1023:0] s6_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s6_mtab;
    logic [63:0]   s6_b;
    logic [15:0]   s6_neg, s6_big;
    logic [47:0]   s6_sh;
    logic [127:0]  s6_d2, s6_d1;

    logic [127:0] d1_c;

    always_comb begin
        logic [6:0] m;
        logic [7:0] thr;
        for (int r = 0; r < 16; r++) begin
            for (int k = 0; k < 8; k++) begin
                m = s6a_mtab[(r*8+k)*7 +: 7];
                thr = s6a_d2[(r*8+k)] ? s6a_thi[r*8 +: 8] : s6a_tlo[r*8 +: 8];
                d1_c[(r*8+k)] = ({1'b0, m} > thr);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) s6_v <= 1'b0; else s6_v <= s6a_v;
        s6_tr <= s6a_tr; s6_clip <= s6a_clip; s6_scale <= s6a_scale;
        s6_pay <= s6a_pay; s6_mtab <= s6a_mtab; s6_b <= s6a_b;
        s6_neg <= s6a_neg; s6_big <= s6a_big; s6_sh <= s6a_sh;
        s6_d2 <= s6a_d2;
        s6_d1 <= d1_c;
    end

    // ------------------------------------------------------------------ s7a: third thresholds
    logic [127:0] s7a_t0_c, s7a_t1_c, s7a_t2_c, s7a_t3_c;

    always_comb begin
        logic [7:0] b1, b5, b10, b20;
        b1  = s6_b[0*8 +: 8];
        b5  = s6_b[2*8 +: 8];
        b10 = s6_b[4*8 +: 8];
        b20 = s6_b[6*8 +: 8];
        for (int r = 0; r < 16; r++) begin
            s7a_t0_c[r*8 +: 8] = apply_thresh(b1,  s6_neg[r], s6_big[r], s6_sh[r*3 +: 3]);
            s7a_t1_c[r*8 +: 8] = apply_thresh(b5,  s6_neg[r], s6_big[r], s6_sh[r*3 +: 3]);
            s7a_t2_c[r*8 +: 8] = apply_thresh(b10, s6_neg[r], s6_big[r], s6_sh[r*3 +: 3]);
            s7a_t3_c[r*8 +: 8] = apply_thresh(b20, s6_neg[r], s6_big[r], s6_sh[r*3 +: 3]);
        end
    end

    logic          s7a_v, s7a_tr, s7a_clip;
    logic [7:0]    s7a_scale;
    logic [1023:0] s7a_pay;
    (* shreg_extract = "no" *)
    logic [895:0]  s7a_mtab;
    logic [127:0]  s7a_d2, s7a_d1;
    logic [127:0]  s7a_t0, s7a_t1, s7a_t2, s7a_t3;

    always_ff @(posedge clk) begin
        if (clr) s7a_v <= 1'b0; else s7a_v <= s6_v;
        s7a_tr <= s6_tr; s7a_clip <= s6_clip; s7a_scale <= s6_scale;
        s7a_pay <= s6_pay; s7a_mtab <= s6_mtab;
        s7a_d2 <= s6_d2; s7a_d1 <= s6_d1;
        s7a_t0 <= s7a_t0_c;
        s7a_t1 <= s7a_t1_c;
        s7a_t2 <= s7a_t2_c;
        s7a_t3 <= s7a_t3_c;
    end

    // ------------------------------------------------------------------ s7b: third decision and map entry
    logic          s7_v, s7_tr, s7_clip;
    logic [7:0]    s7_scale;
    logic [1023:0] s7_pay;
    logic [511:0]  s7_map;

    logic [511:0] map_c;

    always_comb begin
        logic [6:0] m;
        logic [7:0] thr;
        logic [1:0] sel;
        logic d0;
        logic nz;
        logic [2:0] code;
        for (int r = 0; r < 16; r++) begin
            for (int k = 0; k < 8; k++) begin
                m = s7a_mtab[(r*8+k)*7 +: 7];
                sel = {s7a_d2[(r*8+k)], s7a_d1[(r*8+k)]};
                case (sel)
                    2'b00: thr = s7a_t0[r*8 +: 8];
                    2'b01: thr = s7a_t1[r*8 +: 8];
                    2'b10: thr = s7a_t2[r*8 +: 8];
                    default: thr = s7a_t3[r*8 +: 8];
                endcase
                d0 = ({1'b0, m} > thr);
                nz = (m != 7'd0);
                code = {s7a_d2[(r*8+k)], s7a_d1[(r*8+k)], d0};
                map_c[(r*8+k)*4 +: 4] = {nz, code};
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) s7_v <= 1'b0; else s7_v <= s7a_v;
        s7_tr <= s7a_tr; s7_scale <= s7a_scale; s7_pay <= s7a_pay;
        s7_map <= map_c;
        s7_clip <= s7a_clip;
    end

    // ------------------------------------------------------------------ s8: per-cell code and sign
    logic          s8_v, s8_tr, s8_clip;
    logic [7:0]    s8_scale;
    logic [1023:0] s8_cell;

    logic [1023:0] cell_c;

    always_comb begin
        logic [3:0] nib;
        logic [2:0] kk;
        logic [3:0] mp;
        cell_c = '0;
        for (int r = 0; r < 16; r++) begin
            for (int c = 0; c < 16; c++) begin
                nib = s7_pay[r*64 + c*4 +: 4];
                kk = nib[2:0];
                mp = s7_map[(r*8 + kk)*4 +: 4];
                cell_c[r*64 + c*4 +: 4] = {nib[3] & mp[3], mp[2:0]};
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) s8_v <= 1'b0; else s8_v <= s7_v;
        s8_tr <= s7_tr; s8_scale <= s7_scale; s8_clip <= s7_clip;
        s8_cell <= cell_c;
    end

    // ------------------------------------------------------------------ s9: transpose select and output
    logic          s9_v, s9_clip;
    logic [7:0]    s9_scale;
    logic [1023:0] s9_pay;

    logic [1023:0] out_c;

    always_comb begin
        out_c = '0;
        for (int r = 0; r < 16; r++) begin
            for (int c = 0; c < 16; c++) begin
                if (s8_tr)
                    out_c[r*64 + c*4 +: 4] = s8_cell[c*64 + r*4 +: 4];
                else
                    out_c[r*64 + c*4 +: 4] = s8_cell[r*64 + c*4 +: 4];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) s9_v <= 1'b0; else s9_v <= s8_v;
        s9_scale <= s8_scale;
        s9_clip  <= s8_clip;
        s9_pay   <= out_c;
    end

    assign out_valid   = s9_v;
    assign out_payload = s9_pay;
    assign out_scale   = s9_scale;
    assign out_clip    = s9_clip;

endmodule
