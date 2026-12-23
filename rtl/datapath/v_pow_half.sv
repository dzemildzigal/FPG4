`timescale 1ns/1ps

// v_pow_half: `v` to the power plus or minus one half, one record at a time.
//
// WHAT IT IS. `fixp_train.v_pow_half`, which both Adam paths need: the step wants `r = 1/sqrt(v)` and the error
// injection wants `sqrt(v)`. It chains two blocks that are already gated in this project and adds only the arithmetic
// between them:
//
//   L24 = log2_q24(max(vm, 1)) + (ve << 24)          `v = vm 2^ve`, so log2 v = log2(vm) + ve
//   y   = (sign * L24) // 2                          the half power, and the reference FLOORS the division
//   I   = y >> 24,   f = y - (I << 24)                the octave and its Q24 fraction, f in [0, 2^24)
//   mant = exp2_neg((2^24 - f) >> 8)                  a Q30 mantissa, in [2^29, 2^30) by the fixture's own numbers
//   re   = I - 29
//
// THE EXPONENT IS `I - 29` AND NOT `I - 30`. `exp2_neg((2^24 - f) >> 8)` is 2^(f/2^24 - 1) in Q30, so the mantissa is
// 2^(f/2^24 + 29) and v^(sign/2) = mant 2^(I - 29). One octave of error here is a factor of TWO on every step, and the
// reference records that it was measured, not derived.
//
// WHY THE FLOOR MATTERS AND WHY IT IS FREE. Python's `//` floors toward minus infinity, and an arithmetic right shift by
// one does the same for a negative number, so `(-L24) >>> 1` IS `(-L24) // 2`. A logical or truncating shift would put
// every negative half power one unit too high, which is a bias on every step of the run.
//
// SIXTEEN INSTANCES, NOT ONE. `log2_q24` and `exp2_neg` are both comparison-and-select logic with no table in them, so
// sixteen of each is the same width this project already runs in `softmax_row`. One record per clock is then one clock
// of latency per record, not sixteen.
//
// `max(vm, 1)` IS NOT A GUARD, IT IS THE REFERENCE. A dead element (vm = 0) is handled by the callers' `live` mask; this
// block must still produce a defined number for it, and the reference feeds log2 the smallest positive it accepts.

module v_pow_half
  import fpg4_pkg::*;
#(
    parameter int unsigned N  = 16,      // a record's values
    parameter int unsigned VW = 40,      // the stored mantissa, unsigned
    parameter int unsigned EW = 11       // the exponent, signed
)(
    input  logic                    clk,
    input  logic                    clr,

    input  logic                    vec_en,
    input  logic                    sign,           // 0 gives r = 1/sqrt(v), 1 gives sqrt(v)
    input  logic        [VW-1:0]    vm[N],
    input  logic signed [EW-1:0]    ve[N],

    // SEVEN CLOCKS AFTER `vec_en`
    output logic        [30:0]      mant[N],        // Q30
    output logic signed [EW-1:0]    re[N],
    output logic                    valid
);

    localparam int unsigned LOG_LAT = 7;            // `log2_q24` answers seven clocks after its input

    // THE INPUT TO THE LOGARITHM. A stored mantissa of nought is replaced by one, which is `np.maximum(vm, 1)`.
    logic [63:0] x[N];
    always_comb begin
        for (int i = 0; i < N; i++) x[i] = (vm[i] == '0) ? 64'd1 : 64'(vm[i]);
    end

    logic [31:0] L0[N];
    genvar gl;
    generate
        for (gl = 0; gl < N; gl++) begin : g_log
            log2_q24 u_log (.clk(clk), .x(x[gl]), .y(L0[gl]));
        end
    endgenerate

    // THE SEVEN CLOCKS OF PIPELINE: the exponent, the sign and the valid must arrive with the logarithm.
    logic signed [EW-1:0] ve_d[LOG_LAT][N];
    logic                 sg_d[LOG_LAT];
    logic                 v_d[LOG_LAT];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < LOG_LAT; k++) begin
                sg_d[k] <= 1'b0;
                v_d[k]  <= 1'b0;
                for (int i = 0; i < N; i++) ve_d[k][i] <= '0;
            end
        end else begin
            sg_d[0] <= sign;
            v_d[0]  <= vec_en;
            for (int i = 0; i < N; i++) ve_d[0][i] <= ve[i];
            for (int k = 1; k < LOG_LAT; k++) begin
                sg_d[k] <= sg_d[k-1];
                v_d[k]  <= v_d[k-1];
                for (int i = 0; i < N; i++) ve_d[k][i] <= ve_d[k-1][i];
            end
        end
    end

    // THE LAST CLOCK: the half power, then the power of two, then the register.
    logic signed [39:0]    L24[N];
    logic signed [39:0]    yh[N];
    logic signed [39:0]    ioct[N];
    logic [39:0]           frac[N];
    logic [31:0]           kk[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            L24[i]  = 40'(L0[i]) + (40'(ve_d[LOG_LAT-1][i]) <<< 24);
            // `y = (sign * L24) // 2`, and the floor is an ARITHMETIC shift for both signs.
            yh[i]   = sg_d[LOG_LAT-1] ? (L24[i] >>> 1) : ((-L24[i]) >>> 1);
            ioct[i] = yh[i] >>> 24;
            frac[i] = 40'(yh[i] - (ioct[i] <<< 24));       // in [0, 2^24)
            kk[i]   = 32'((40'd1 << 24) - frac[i]) >> 8;   // the fraction that goes up, in 1/65536 of an octave
        end
    end

    logic [30:0] mant_c [N];
    genvar ge;
    generate
        for (ge = 0; ge < N; ge++) begin : g_exp
            exp2_neg u_exp (.k(kk[ge]), .e(mant_c[ge]));
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) begin
                mant[i] <= 31'd0;
                re[i]   <= '0;
            end
            valid <= 1'b0;
        end else begin
            valid <= v_d[LOG_LAT-1];
            if (v_d[LOG_LAT-1]) begin
                for (int i = 0; i < N; i++) begin
                    mant[i] <= mant_c[i];
                    re[i]   <= EW'(ioct[i]) - EW'(29);
                end
            end
        end
    end

endmodule
