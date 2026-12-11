`timescale 1ns/1ps

// step_at: a block sum moved to the point P. This IS the weight step, in the store's own units.
//
// AN INTEGER AT THE POINT P IS THE REAL NUMBER TIMES 2^(OFFSET - P). A value S at the real exponent ed is the number
// S 2^ed, so the integer at P is S 2^(ed + OFFSET - P). The sign of that exponent was written the wrong way round
// twice in the reference, and both times the step came out 2^(2(OFFSET - P)) too small: 2^76 for a layer at P = 30,
// every step rounded to zero, and no error anywhere. There is no accumulator and no state in this block, which is why
// it is one shift and one register.
//
// OFFSET IS SIXTY EIGHT AND NOT EIGHT. It is `2 (bias + M + 1)` = 2 (31 + 2 + 1), a format field of UE6M2, and I
// wrote eight on the first pass because the name says "offset" and eight is a plausible offset. Eight is sixty low, and
// sixty is exactly the width of a `wide_sum` unit, which is why the mistake looked like a block whose sum was empty:
// the shift went sixty places further right than the reference's and every step rounded to nought. The reference's own
// comment says this sign was wrong twice before; it is the third time and the format table settles it.
//
// THE CLIP IS THE REFERENCE'S. `shift_rn` clips the amount to [-63, 62], and so does `shift_rn64`, including the
// quirk that minus sixty three behaves as minus sixty two. Two of the six fixture calls sit at the clip and both
// produce nought, because no forty six bit value survives a shift of sixty two.

module step_at
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 16,
    parameter int unsigned EW  = 11,
    parameter int unsigned PW  = 8,          // the point P's own width
    parameter logic [6:0] OFF  = 7'd68       // `fields_of`: OFFSET = 2 (bias + M + 1) = 68 for UE6M2
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 en,
    input  logic [PW-1:0]        p_target,
    input  logic signed [EW-1:0] ed[N],
    input  logic signed [63:0]   Sd[N],

    output logic signed [63:0]   dw[N],
    output logic                 valid
);

    logic signed [8:0] sh[N];
    logic signed [63:0] dw_c[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            sh[i]   = 9'(ed[i]) + 9'(OFF) - 9'(p_target);
            dw_c[i] = shift_rn64(Sd[i], sh[i]);
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid <= 1'b0;
            for (int i = 0; i < N; i++) dw[i] <= '0;
        end else begin
            valid <= en;
            if (en) for (int i = 0; i < N; i++) dw[i] <= dw_c[i];
        end
    end

endmodule
