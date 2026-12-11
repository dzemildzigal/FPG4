`timescale 1ns/1ps

// v_store_r6: the stored form of v, rung L7d's `r6`. r = 1/sqrt(v) on a six bit half-octave grid under the block's
// maximum, which makes the stored v a POWER OF TWO: v_q = 2^L with L = rint(log2 v).
//
// WHY A POWER OF TWO IS ENOUGH. Half an octave on r is one octave on v, so the grid the reference measured as enough
// for r is exactly a power of two grid on v, and a power of two needs no mantissa at all: the stored state is one
// exponent and a nought-or-not. The fpg4 block format exists because a weight needs a mantissa; the second moment does
// not need one at this rung, and the ladder measured the difference.
//
// THE WINDOW. Codes run 1 to 63 under E = ceil(log2 max r) = -floor(log2 vmin / 2), which is L between -2E and 62 - 2E.
// The block's smallest `log2 v` gives `two_e = -2 (flmin // 2)`, and the lower bound can never bind, so only the top
// one is applied: `Lq = min(L, 62 - two_e)`.
//
// THE THRESHOLD IS `sqrt(2) 2^62` SHIFTED RIGHT BY `62 - k`, where k = bit_length(vm) - 1. That is the half-way point
// between two octaves, and `vm` ABOVE it rounds up. The reference records that the thirty nine of the stored mantissa's
// range has to be taken out of the exponent before this compare, and a compare at the wrong scale rounds every value
// one octave high or low while still looking like a plausible store.

module v_store_r6
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 16,
    parameter int unsigned VW  = 40,
    parameter int unsigned EW  = 11
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 en,
    input  logic        [VW-1:0] vm[N],       // the mantissa of v, unsigned
    input  logic signed [EW-1:0] ve[N],

    output logic        [VW-1:0] vms[N],      // 2^(VW-1) where v is not zero, nought where it is
    output logic signed [EW-1:0] ves[N],
    output logic                 valid
);

    // floor(sqrt(2) * 2^62), from math.isqrt(2 << 124)
    localparam logic [62:0] SQRT2_Q62 = 63'h5a827999fcef3242;
    localparam logic signed [EW-1:0] BIG = 11'sd1023;

    logic        [6:0]   k[N];
    logic signed [EW-1:0] fl[N], fl_use[N];
    logic                nz[N];
    logic        [62:0]  thr[N];
    logic signed [EW-1:0] L[N], Lq[N], flmin, two_e, cap;
    logic        [6:0]   shthr[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            nz[i]  = (vm[i] != '0);
            k[i]   = bl64(64'(vm[i])) - 7'd1;
            fl[i]  = ve[i] + EW'(k[i]);
            shthr[i] = (7'd62 > k[i]) ? (7'd62 - k[i]) : 7'd0;
            thr[i] = SQRT2_Q62 >> shthr[i];
            L[i]   = fl[i] + ((vm[i] > 40'(thr[i])) ? EW'(1) : EW'(0));
            fl_use[i] = nz[i] ? fl[i] : BIG;
        end
        flmin = fl_use[0];
        for (int i = 1; i < N; i++) if (fl_use[i] < flmin) flmin = fl_use[i];
        // Python's `// 2` on a signed value FLOORS, which an arithmetic shift right by one also does.
        two_e = -(flmin >>> 1) - (flmin >>> 1);
        cap   = EW'(62) - two_e;
        for (int i = 0; i < N; i++) Lq[i] = (L[i] < cap) ? L[i] : cap;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid <= 1'b0;
            for (int i = 0; i < N; i++) begin
                vms[i] <= '0;
                ves[i] <= '0;
            end
        end else begin
            valid <= en;
            if (en) begin
                for (int i = 0; i < N; i++) begin
                    vms[i] <= nz[i] ? VW'(1) << (VW - 1) : '0;
                    ves[i] <= nz[i] ? (Lq[i] - EW'(VW - 1)) : '0;
                end
            end
        end
    end

endmodule
