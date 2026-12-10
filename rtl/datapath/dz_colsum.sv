`timescale 1ns/1ps

// dz_colsum: the bias gradient, an exact column sum of one layer's dZ over the batch.
//
// THE REFERENCE IS `fixp_train.backward_fp4`, which sums `dz` down the batch in exact integers and then calls
// `fit_bits(sum, pdz)` to cut the result to 40 bits and raise its point by the same count. Both steps are here:
// the sum is exact, and the cut is the reference's rounding, a half away from zero on the magnitude.
//
// WHY THIS IS NOT A REDUCTION IN THE ACCUMULATOR STORE. The accumulator store holds one image's answers at a time and
// the engine overwrites them; a bias gradient is a property of the whole batch. It has to live somewhere that outlives
// the image, and it is ten values, so it lives in ten registers and needs no memory at all.
//
// WHY THE CUT IS PART OF THE BLOCK AND NOT THE CALLER'S PROBLEM. The next consumer is an encoder, and the encoder takes
// a tensor that is at most 40 bits so that its scale code can describe it. A batch worth of dZ is 32 bits plus six, so
// for a batch of a hundred and twenty eight nothing is cut; for a long batch the cut is what keeps the encoder honest,
// and a caller that forgot it would produce a scale code that saturates silently.
//
// THE SUM IS EXACT UP TO 48 BITS. A dZ of 32 bits summed over 4096 rows needs 44 bits, so the accumulator cannot
// overflow for any batch this engine can run; `saturations` exists so a wider source is caught rather than wrapped.
//
// `sh` IS THE POINT MOVEMENT, and it is the whole contract with the caller: `sum` is the column sum shifted right by
// `sh` and its point is the source point plus `sh`. A caller that ignores `sh` gets a bias gradient that is a power of
// two too large, which is the kind of fault that trains and slowly diverges.

module dz_colsum
  import fpg4_pkg::*;
#(
    parameter int N  = 10,        // classes, the row width
    parameter int W  = 32,        // input width, signed: the dZ the row unit produces
    parameter int AW = 48,        // accumulator width, exact for any batch this engine can run
    parameter int OW = 40         // output width after the cut, the encoder's own limit
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,        // one clock: clear the accumulators, a batch begins
    input  logic                 en,           // one clock per row: `d` is valid
    input  logic signed [W-1:0]  d[N],
    input  logic                 finish,       // one clock: cut and present
    output logic signed [OW-1:0] sum_o[N],
    output logic [7:0]           sh,           // how far the sum was shifted right, and how much its point rose
    output logic                 valid,        // one clock, the answers are in `sum_o` and `sh`
    output logic [31:0]          rows,         // rows summed since `start`
    output logic [31:0]          saturations
);

    logic signed [AW-1:0] acc[N];
    logic signed [AW:0]   wide[N];
    logic signed [OW-1:0] cut[N];
    logic [N-1:0]         sat_now;
    logic [7:0]           sh_w;
    logic                 valid_q;
    logic [AW-1:0]        mag_max;
    logic [31:0]          bits, s_w;

    localparam logic signed [AW:0] ACC_MAX = {1'b0, {(AW){1'b1}}};   // the widest positive acc
    localparam logic signed [AW:0] ACC_MIN = {1'b1, {(AW){1'b0}}};   // the widest negative acc

    // the magnitude of one accumulator, without the sign
    function automatic logic [AW-1:0] mag_of(input logic signed [AW-1:0] v);
        return (v[AW-1]) ? AW'(-v) : AW'(v);
    endfunction

    // the reference's rounding: the magnitude plus half, shifted, and the sign put back
    function automatic logic signed [OW-1:0] cut_one(input logic signed [AW-1:0] v, input int unsigned s);
        logic [AW-1:0] m, h;
        if (s == 0) return OW'(v);
        m = mag_of(v);
        h = (AW'(1) << (s - 1));
        m = (m + h) >> s;
        return (v[AW-1]) ? -OW'(m) : OW'(m);
    endfunction

    // THE NEXT ACCUMULATOR VALUE AND ITS SATURATION, both combinationally, so the running total is one register.
    always_comb begin
        for (int i = 0; i < N; i++) begin
            wide[i] = {acc[i][AW-1], acc[i]} + {{(AW+1-W){d[i][W-1]}}, d[i]};
            sat_now[i] = (wide[i] > ACC_MAX) || (wide[i] < ACC_MIN);
        end
    end

    // bit_length of the largest magnitude: how many bits the sum needs
    always_comb begin
        mag_max = '0;
        for (int i = 0; i < N; i++) if (mag_of(acc[i]) > mag_max) mag_max = mag_of(acc[i]);
        bits = 32'd0;
        for (int b = AW - 1; b >= 0; b--) if (bits == 32'd0 && mag_max[b]) bits = 32'(b + 1);
        s_w = (bits > 32'(OW)) ? (bits - 32'(OW)) : 32'd0;
        sh_w = 8'(s_w);
        for (int i = 0; i < N; i++) cut[i] = cut_one(acc[i], s_w);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < N; i++) begin
                acc[i]   <= '0;
                sum_o[i] <= '0;
            end
            sh           <= 8'd0;
            valid_q      <= 1'b0;
            rows         <= 32'd0;
            saturations  <= 32'd0;
        end else begin
            valid_q <= 1'b0;
            if (start) begin
                for (int i = 0; i < N; i++) acc[i] <= '0;
                rows <= 32'd0;
            end else if (en) begin
                for (int i = 0; i < N; i++) begin
                    acc[i] <= sat_now[i] ? (wide[i][AW] ? ACC_MIN[AW-1:0] : ACC_MAX[AW-1:0]) : wide[i][AW-1:0];
                end
                if (|sat_now) saturations <= saturations + 32'd1;
                rows <= rows + 32'd1;
            end
            if (finish) begin
                for (int i = 0; i < N; i++) sum_o[i] <= cut[i];
                sh      <= sh_w;
                valid_q <= 1'b1;
            end
        end
    end

    assign valid = valid_q;

endmodule
