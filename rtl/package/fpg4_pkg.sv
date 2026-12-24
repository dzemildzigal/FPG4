// fpg4_pkg.sv
//
// Step 0 of docs/rtl-plan.md. This file holds TYPES and CONSTANTS only. It has no logic and no behaviour,
// because behaviour belongs in a module where it can be read, tested and synthesized on its own.
//
// Every constant names the document that fixed it. If a number here disagrees with docs/spec.md v0.16, this
// file is wrong and the document wins.
//
// How to use it in another file:
//     import fpg4_pkg::*;
`timescale 1ns/1ps

package fpg4_pkg;

  // ===============================================================================================
  // 1. The block. The block size is the format itself and it is not a package field (ADR-040).
  // ===============================================================================================
  localparam int unsigned BLOCK = 16;                 // spec section 2

  // ===============================================================================================
  // 2. The payload. E2M1: 1 sign bit and 3 magnitude bits. All 16 codes are legal, so the payload has
  //    no reserved code. The magnitude is carried in HALVES, because the smallest non-zero payload is
  //    0.5 of the block scale, and halves keep the value an integer.
  //
  //        code   000   001   010   011   100   101   110   111
  //        value  0.0   0.5   1.0   1.5   2.0   3.0   4.0   6.0
  //        halves   0     1     2     3     4     6     8    12
  // ===============================================================================================
  localparam int unsigned PAYLOAD_W     = 4;
  localparam int unsigned PAYLOAD_MAG_W = PAYLOAD_W - 1;      // 3 bits

  typedef logic [PAYLOAD_W-1:0]     payload_t;                // a wire that carries one payload code
  typedef logic [PAYLOAD_MAG_W-1:0] payload_mag_t;            // the magnitude field alone

  // The decoded form of one payload. A packed struct is a bundle of wires with names, so a decoder can
  // return all three facts at once and the reader does not have to remember bit positions.
  typedef struct packed {
    logic         sign;                                       // 1 means the value is negative
    logic         is_zero;                                    // 1 means the value is zero, either sign
    logic [3:0]   mag_half;                                   // the magnitude in halves, 0 to 12
  } payload_dec_t;

  // One payload magnitude times one payload magnitude. The magnitudes are halves from 0 to 12, so the
  // largest product is 12 times 12 = 144, which is 8 bits. The factor of 1/4 that turns halves squared back
  // into payload units is NOT here: it lives in the exponent OFFSET (K0 - 2), so there is no divider anywhere.
  localparam int unsigned PROD_W = 9;      // SIGNED, -144 to +144

  // The sum of one block of sixteen products. The largest single product is 144, so the largest block sum
  // is 16 times 144 = 2304. That needs 12 bits, and 2304 is the same number as the S_W bound in section 5.5.
  localparam int unsigned SUM_W = 12;      // the magnitude bound of the unsigned sum, kept for reference
  localparam int unsigned SUM1_W = 11;     // four signed products, |.| <= 576, so 11 bits
  typedef logic [SUM_W-1:0] sum_t;
  typedef logic signed [PROD_W-1:0] prod_t;

  // ===============================================================================================
  // 3. The block scale. 8 bits, two packages. Code 255 is NaN in both. Neither format has a subnormal
  //    band and neither has a zero scale (spec section 4.3, amendment of 2026-10-18).
  // ===============================================================================================
  localparam int unsigned SCALE_W  = 8;
  localparam logic [SCALE_W-1:0] SCALE_NAN = 8'hFF;

  typedef logic [SCALE_W-1:0] scale_t;

  typedef enum logic {
    SCALE_UE6M2 = 1'b0,                                       // 6 exponent bits, 2 mantissa bits, bias 31
    SCALE_UE5M3 = 1'b1                                        // 5 exponent bits, 3 mantissa bits, bias 15
  } scale_fmt_e;

  // The field layout of each package. The decoder in scale_dec.sv reads them by name, so no file carries a
  // bit position that another file does not agree with.
  localparam int unsigned UE6M2_EXP_W = 6;
  localparam int unsigned UE6M2_MAN_W = 2;
  localparam int unsigned UE6M2_BIAS  = 31;
  localparam int unsigned UE5M3_EXP_W = 5;
  localparam int unsigned UE5M3_MAN_W = 3;
  localparam int unsigned UE5M3_BIAS  = 15;

  // ===============================================================================================
  // 4. The exact integer datapath (spec sections 5.1 to 5.5).
  // ===============================================================================================
  localparam int unsigned S_W   = 13;                         // the block sum of 16 payload products, signed, |S| <= 2304
  typedef logic signed [S_W-1:0] s_t;                         // and its type. It sits here because S_W must come first
  localparam int unsigned P_W   = 14;                         // the scale product P = x * 2^y, never stored
  // P carries TWO fields and they are not one number: a significand x and an exponent y. The two formats
  // split the 14 bits differently, so each field is carried at the width of the format that needs it.
  //   UE6M2: x is 6 bits (2 integer and 4 fractional) and y is 7 bits (e_A + e_W, each 6 bits), 6 + 7 = 13
  //   UE5M3: x is 8 bits (2 integer and 6 fractional) and y is 6 bits (e_A + e_W, each 5 bits), 8 + 6 = 14
  localparam int unsigned P_X_W = 8;                          // the wider significand, UE5M3
  localparam int unsigned P_Y_W = 7;                          // the wider exponent sum, UE6M2
  typedef struct packed {
    logic [P_X_W-1:0] x;                                      // the significand product, exact
    logic [P_Y_W-1:0] y;                                      // e_A + e_W, unsigned, no bias removed yet
  } p_t;
  localparam int unsigned TERM_W = 21;                        // one term's significand
  // The first stage of the term. |S * n_w| is at most 2304 * 15 = 34,560, which needs 17 bits signed.
  localparam int unsigned U_W   = 17;
  typedef logic signed [U_W-1:0]    u_t;
  typedef logic signed [TERM_W-1:0] term_t;
  localparam int unsigned ACC_W = 48;                         // the layer accumulator (ADR-014)
  // THE EXPONENT CONSTANTS. K0 is the SCALE part: s_A * s_W = N * 2^(Y + K0) with K0 = -(2*bias + 2*M)
  // (datapath.md section 3). The payloads are stored in halves, so a block sum is four times the real
  // payload sum, and one more factor of 1/4 sits OUTSIDE K0. The OFFSET is the whole constant, E = Y - OFFSET,
  // and it is K0 - 2 (spec section 5.3: 68 and 38). python/intmodel.py and tests/test_intmodel.py prove the
  // OFFSET with exact arithmetic. No hardware holds either number: both cancel in the alignment.
  localparam int         K0_UE6M2     = -66;
  localparam int         K0_UE5M3     = -36;
  localparam int         OFFSET_UE6M2 = 68;
  localparam int         OFFSET_UE5M3 = 38;

  // ===============================================================================================
  // 5. The optimizer state (spec section 5.9, ADR-037, ADR-040).
  // ===============================================================================================
  localparam int unsigned M_BITS      = 16;                   // the first moment, signed
  localparam int unsigned V_EXP_W     = 8;                    // the shared exponent, one per block
  localparam int unsigned V_CODE_W    = 6;                    // the offset code, one per value
  localparam logic [V_CODE_W-1:0] V_CODE_ZERO = '0;           // code 0 means v is exactly zero
  localparam int unsigned V_CODE_MAX  = (1 << V_CODE_W) - 1;  // 63, the last legal offset code
  localparam int unsigned V_RANGE_HALF_OCT = V_CODE_MAX - 1;  // 62 steps, so 31 octaves below the maximum
  localparam int unsigned V_HALF_OCT  = 1;                    // the grid steps in half octaves
  localparam int unsigned E_MAX       = 24;                   // the clamp on the block exponent of r

  // ===============================================================================================
  // 6. The optimizer arithmetic (spec section 5.10, ADR-040).
  // ===============================================================================================
  localparam logic [15:0] B1_Q  = 16'd58982;                  // 0.900024, the decay of the first moment
  localparam logic [15:0] B1C_Q = 16'd6554;                   // 0.100006, and B1_Q + B1C_Q is 65536
  localparam logic [15:0] B2_Q  = 16'd65470;                  // 0.998993, the decay of the second moment
  localparam logic [15:0] B2C_Q = 16'd66;                     // 0.001007, and B2_Q + B2C_Q is 65536
  localparam logic [19:0] LR_Q  = 20'd1049;                   // the default lr, 1049 / 2**20
  localparam int unsigned LR_SHIFT    = 20;
  localparam int unsigned SCALAR_FRAC = 20;
  localparam int unsigned MUL_A_W     = 16;                   // the multiplier is 16 by 20 into 36
  localparam int unsigned MUL_B_W     = 20;
  localparam int unsigned MUL_W       = 36;
  localparam int unsigned FRAC        = 14;                   // fractional bits below one payload level
  localparam int unsigned STEP_RND    = 0;                    // 0 is an arithmetic shift right, down
  localparam logic [15:0] M_CLIP      = 16'd32767;            // the 16-bit momentum rail

  // ===============================================================================================
  // 7. The per step scalar (spec section 5.12).
  //    c_t = lr * g(t), with g(t) = sqrt(1 - b2**t) / (1 - b1**t) held in a table the PS writes.
  // ===============================================================================================
  localparam int unsigned CT_IDX_FRAC = 6;
  localparam int unsigned CT_OCTAVES   = 20;
  localparam int unsigned CT_ENTRIES   = CT_OCTAVES * (1 << CT_IDX_FRAC);   // 1,280
  localparam int unsigned CT_IDX_W     = 11;
  localparam int unsigned CT_W         = 16;
  localparam int unsigned CT_DEPTH     = 1 << CT_IDX_W;                     // 2,048, and 1,280 are used

  // ===============================================================================================
  // 8. The six counters (spec section 5.10). A saturation that nobody counts is a wrong answer that
  //    looks correct.
  // ===============================================================================================
  localparam int unsigned N_COUNTERS = 6;

  typedef enum logic [2:0] {
    CNT_CLAMP        = 3'd0,                                  // a block exponent reached E_MAX
    CNT_ZERO_STEP    = 3'd1,                                  // the step was below the last bit
    CNT_M_CLIP       = 3'd2,                                  // a momentum value reached its rail
    CNT_OVERFLOW     = 3'd3,                                  // the product did not fit
    CNT_INJ_CLAMP    = 3'd4,                                  // the injection reached E_MAX
    CNT_INJ_ERR_CLIP = 3'd5                                   // the injection carried a saturation
  } counter_e;

  // ===============================================================================================
  // 9. The three training modes (rtl-plan section 13).
  // ===============================================================================================
  typedef enum logic [1:0] {
    MODE_PRE   = 2'd0,                                        // pretraining
    MODE_CONT  = 2'd1,                                        // continual learning
    MODE_INFER = 2'd2                                         // inference
  } mode_e;

  // ===============================================================================================
  // 10. The per layer descriptor (rtl-plan section 5.62).
  //
  //     One entry is ninety six bits, which is three register words of thirty two. THE FIRST MEMBER IS
  //     THE MOST SIGNIFICANT BIT, so member one lands in word 2 and the last member lands in word 0.
  //     The comment on each field carries its word and its bit range, so a reader can go from this
  //     file to the register map without counting.
  //
  //     The three fields marked RESERVED carry one working value each today. They are reserved because
  //     the register map and the loop order around them are the expensive part to change, and these
  //     four bytes are free: they sit in spare bits that no field claims.
  // ===============================================================================================
  localparam int unsigned DESC_ENTRIES = 8;                   // how many layers a model may have
  localparam int unsigned DESC_W       = 128;                 // one entry, in bits (5.191.4)
  localparam int unsigned DESC_WORDS   = 4;                   // register words per entry, DESC_W / 32

  typedef struct packed {
    logic [31:0]       w_base;      // word 3 [31:0]  DDR byte base of this layer's packed weight view
    logic [9:0]        ac_stride;   // word 2 [31:22] blocks this layer writes for ONE image
    logic [10:0]       bias_base;   // word 2 [21:11] first bias word of this layer
    logic [10:0]       enc_base;    // word 2 [10:0]  where this layer's output lands in the tile memory
    logic              spare1;      // word 1 [31]    nothing yet, and it is one bit
    logic signed [8:0] p_exp;       // word 1 [30:22] the layer point, signed
    logic [10:0]       wc_base;     // word 1 [21:11] first weight block of this layer
    logic [10:0]       ac_base;     // word 1 [10:0]  first activation block, for a layer above zero
    logic              order;       // word 0 [31]    RESERVED: 0 K innermost, 1 N innermost
    logic [1:0]        ofmt;        // word 0 [30:29] RESERVED: 0 raw accumulator, 1 encoded block, 2 byte stream
    logic              wsrc;        // word 0 [28]    RESERVED: 0 weights resident, 1 weights streamed
    logic              last;        // word 0 [27]    this entry ends the model
    logic              enc_up;      // word 0 [26]    the encoder's scale rule, ADR-032
    logic              enc_en;      // word 0 [25]    encode this layer's answer for the next layer
    logic              relu_en;     // word 0 [24]    the activation on, CTRL bit 2
    logic [7:0]        d_m;         // word 0 [23:16] rows
    logic [7:0]        d_n;         // word 0 [15:8]  outputs
    logic [7:0]        d_kb;        // word 0 [7:0]   blocks along the reduction axis
  } desc_t;

  // ================================================================================================================
  // THE ONE ROUNDING SHIFT. `fixp_train.shift_rn` is the reference: a right shift that rounds to the nearest integer
  // with a half away from zero, the same for both signs, and a left shift that saturates and says so. Every place in
  // this design that drops bits calls this function, so there is one definition of the rule and not two.
  //
  // WHY A FUNCTION WITH A WIDTH PARAMETER AND NOT A MODULE. Its users need it inside their own state machines, at
  // their own widths, one value per clock. A module would add a handshake to each of them and nothing else.
  localparam logic signed [ACC_W-1:0] RN_MAX = {1'b0, {(ACC_W-1){1'b1}}};
  localparam logic signed [ACC_W-1:0] RN_MIN = {1'b1, {(ACC_W-1){1'b0}}};

  // ------------------------------------------------------------------------------------ bit_length
  // `fixp_train.bit_length`: the position of the top set bit of the MAGNITUDE, one based, and nought for a zero. It is
  // the exponent of a term's top bit, so both of the moment blocks need it and neither may hold its own copy of the rule
  // (fault 93: two files holding one chain).
  function automatic logic [6:0] bl64(input logic signed [63:0] v);
      logic [63:0] a;
      a = (v < 0) ? -v : v;
      bl64 = 7'd0;
      for (int k = 63; k >= 0; k--) if (a[k] && bl64 == 7'd0) bl64 = 7'(k + 1);
  endfunction

  // ------------------------------------------------------------------------------------ the wide rounding shift
  // `fixp_train.shift_rn` at sixty four bits: a LEFT shift for a positive amount, a right shift that rounds to the
  // nearest with a half away from zero for a negative one. The reference clips the right shift to 62 bits, so an amount
  // of minus sixty three behaves as minus sixty two, and this function does the same.
  //
  // IT IS SEPARATE FROM `shift_rn48` AND NOT A WIDENING OF IT. The forty eight bit version saturates a left shift,
  // because a value at the accumulator's width that is shifted far left cannot be held. This one cannot saturate: the
  // caller of `wide_sum` aligns every term UNDER its block's top exponent, so the answer is below 2^60 by construction,
  // and a saturation here would mean the block top was wrong. The bench compares against the reference and would see it.
  function automatic logic signed [63:0] shift_rn64(input logic signed [63:0] v,
                                                    input logic signed [8:0]  s);
      logic        [63:0] mag, half;
      logic        [64:0] sum;
      logic        [6:0]  n;
      int unsigned        su;
      if (s >= 0) begin
          su = (s > 9'sd62) ? 32'd62 : int'(s);
          shift_rn64 = v <<< su;
      end else begin
          su   = (-s > 63) ? 32'd62 : ((s == -9'sd63) ? 32'd62 : int'(-s));
          n    = 7'(su);
          mag  = v[63] ? (~64'(v) + 64'd1) : 64'(v);
          half = (n == 7'd0) ? 64'd0 : (64'd1 << (n - 7'd1));
          sum  = {1'b0, mag} + {1'b0, half};
          mag  = 64'(sum >> n);
          shift_rn64 = v[63] ? -$signed(mag) : $signed(mag);
      end
  endfunction

  // ------------------------------------------------------------------------------------ round half to EVEN
  // `fixp_train.rhe_shift`: a right shift by a non negative amount that rounds a half to the EVEN neighbour. This is
  // the rounding that stores `m`, and it is a different rule from `shift_rn64`'s half away from zero: the two differ on
  // exactly the half cases, one value in 2^s, and a formatter that used the wrong one would drift by one unit per half.
  //
  //   q = a >>> s                 the floor, which is what `>>` gives for a negative a in the reference too
  //   r = a - (q << s)            0 <= r < 2^s
  //   up = r > half, or r == half AND q is odd
  // THE AMOUNT IS SEVEN BITS AND UNSIGNED. A six bit SIGNED port holds -32 to 31, and a shift of 46 arrived in it as
  // -18: every block then took the `s <= 0` path and passed its value through unshifted while the exponent beside it was
  // computed from the full amount. The two disagreed by a factor of 2^46 and the stored value was the raw sum.
  function automatic logic signed [63:0] rhe_shift64(input logic signed [63:0] v,
                                                     input logic        [6:0]  s);
      logic signed [63:0] q;
      logic        [63:0] r, half;
      logic        [6:0]  su;
      if (s == 7'd0) begin
          rhe_shift64 = v;
      end else begin
          su   = (s > 7'd62) ? 7'd62 : s;
          q    = v >>> su;
          r    = 64'(v) - (64'(q) << su);
          half = 64'(1) << (su - 7'd1);
          rhe_shift64 = q + ((r > half) || ((r == half) && q[0]) ? 64'sd1 : 64'sd0);
      end
  endfunction

  function automatic logic signed [ACC_W-1:0] shift_rn48(input logic signed [ACC_W-1:0] v,
                                                         input logic signed [8:0]     s,
                                                         output logic                 clamped);
      logic signed [95:0]  w;
      logic       [ACC_W-1:0] mag, half;
      int unsigned n, su;
      clamped = 1'b0;
      if (s >= 0) begin
          // A shift of more than 47 bits saturates any non-zero value, so the container never needs to be wider.
          su = (s > 9'sd47) ? 32'd47 : int'(s);
          w  = 96'(v) <<< su;
          if (w > 96'(RN_MAX)) begin
              w = 96'(RN_MAX);
              clamped = (v != '0);
          end else if (w < 96'(RN_MIN)) begin
              w = 96'(RN_MIN);
              clamped = (v != '0);
          end
          return ACC_W'(w);
      end
      n = (s == -9'sd256) ? 32'd62 : int'(-s);          // the reference clips the count at 62 bits
      if (n > 62) n = 62;
      mag  = v[ACC_W-1] ? ACC_W'(-v) : ACC_W'(v);        // |v|, exact even for the most negative value
      half = (n == 0) ? '0 : (ACC_W'(1) << (n - 1));
      mag  = (mag + half) >> n;
      return v[ACC_W-1] ? ACC_W'(-mag) : mag;
  endfunction


  // ------------------------------------------------------------------------------------ payload encode for pairing
  // The 3-bit payload magnitude code selects one of eight values.  Four bits of this encoding let two
  // pairs of product-table outputs each be computed from five or six LUT inputs, one LUT6_2 per pair:
  //   [1:0] class of the product bits 0 and 1
  //   [3:2] class of the product bits 6 and 7
  // The mapping is a function of the activation code only, computed once per activation block.
  function automatic logic [3:0] payload_enc(input logic [2:0] a);
      case (a)
          3'd0, 3'd4: payload_enc = 4'b0000;
          3'd1:       payload_enc = 4'b0001;
          3'd2:       payload_enc = 4'b0010;
          3'd3:       payload_enc = 4'b0011;
          3'd5:       payload_enc = 4'b0110;
          3'd6:       payload_enc = 4'b1000;
          default:    payload_enc = 4'b1100;   // 3'd7
      endcase
  endfunction

  // ------------------------------------------------------------------------------------ output activation
  // The bias-plus-accumulator sum is one bit wider than the accumulator. The output path hands
  // that raw sum forward and applies this rule where the value is consumed. The rule is preserved
  // from out_path64: saturate a 49-bit signed sum to 48 bits, then clear a negative value when
  // ReLU is enabled.
  function automatic logic signed [ACC_W-1:0] act_sat(
      input logic signed [ACC_W:0] sum,
      input logic                  relu
  );
      logic signed [ACC_W-1:0] sat;
      logic ovf, neg;
      ovf = sum[ACC_W] ^ sum[ACC_W-1];
      if (ovf) sat = {sum[ACC_W], {(ACC_W-1){~sum[ACC_W]}}};
      else     sat = sum[ACC_W-1:0];
      neg = relu && sat[ACC_W-1];
      act_sat = $signed(sat & {ACC_W{~neg}});
  endfunction

  // The same rule for a consumer that needs only the low 32 bits. It needs just the two
  // sign/overflow bits and the low 32 sum bits.
  function automatic logic [31:0] act_low32(
      input logic        s_hi,
      input logic        s_sgn,
      input logic [31:0] low,
      input logic        relu
  );
      logic        ovf, neg;
      logic [31:0] sat_low;
      ovf = s_hi ^ s_sgn;
      sat_low = ovf ? {32{~s_hi}} : low;
      neg = relu && (ovf ? s_hi : s_sgn);
      act_low32 = neg ? 32'd0 : sat_low;
  endfunction
endpackage
