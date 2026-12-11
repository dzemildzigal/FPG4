// store_step.sv
//
// One building block: the arithmetic of the store update. The store holds weights at a point P; the optimizer produces
// a step at the gradient's own point pg; the store moves by that step and goes back on the FP4 grid. This block does the
// three integer operations that surround the encoder:
//
//   target = stored - step        the store moved by the step, both at the point P
//   err    = target - stored_new  what the grid could not hold, which the injection carries (ADR-036)
//
// THE SHIFT IS THE WHOLE TRICK AND IT IS THE OPPOSITE WAY ROUND. An integer a at the point p is the real number
// a 2^(OFFSET - p). To read the same real number at the point P it must become a 2^(P - p), so THE SHIFT IS P - p and
// a step at a LARGER point than the store moves to a SMALLER point, which means it gets bigger. `fixp_train.step_at`
// writes the same thing as `ed + OFFSET - p_target` because it starts from an exponent rather than a point. With the
// sign the wrong way round every step is 2^2(p - P) too small and rounds to zero without an error, which is what that
// docstring records happening twice.
//
// ROUNDING. The shift is `fixp_train.shift_rn`: nearest, a half away from zero, both signs the same. It comes from
// `fpg4_pkg.shift_rn48`, so this block and the softmax tap cannot disagree about how a value loses its low bits.
//
// SATURATION. A 48 bit container with the reference's 46 bit target check on top of it. The step can be large and the
// subtract can leave the container, so both results saturate and a counter says it happened. A saturated step is a
// wrong optimizer step, so the counter is not a diagnostic here; it is the flag that stops a run being believed.

`timescale 1ns/1ps

module store_step
  import fpg4_pkg::*;
(
    input  logic                    clk,
    input  logic                    clr,

    // ONE ELEMENT, two clocks of latency. `start` offers a new triple; `valid` says an answer is on the ports.
    input  logic                    start,
    input  logic signed [ACC_W-1:0] stored,      // the store decoded at P
    input  logic signed [ACC_W-1:0] step_v,      // the step at its own point
    input  logic signed [8:0]       sh,          // P - pg, the shift that moves the step to P
    input  logic signed [ACC_W-1:0] stored_new,  // the re-encoded store at P, for the error stage
    input  logic                    want_err,    // 1 also computes err = target - stored_new

    output logic signed [ACC_W-1:0] target,
    output logic signed [ACC_W-1:0] err,
    output logic                    valid,
    output logic                    clamped,     // the shift saturated
    output logic                    sat_target,  // the subtract left the container
    output logic                    sat_err,
    output logic [31:0]             saturations, // how many of either, sticky until `clr`
    output logic [31:0]             elements
);

    // stage one: the step at the store's point
    logic signed [ACC_W-1:0] step_p_q;
    logic                    clamped_q, v1_q, want_err_q;

    // THE FLAG TRAVELS WITH THE ANSWER. It used to be cleared in the very clock after it was set, so a caller that read
    // it with `target` saw zero. A flag that is one clock narrower than the value it describes is a flag nobody can
    // read. This register carries it to the second stage.
    //
    // AND THE PORT WAS ONCE LEFT UNDRIVEN: `clamped_q` was assigned and the output was a separate name, so the port read
    // as Z for the whole run. No lint, no port check and no driver check can see that, because an output with no driver
    // is legal. Only a bench that reads the flag finds it, which is why this bench checks it on every value both ways.
    logic                    clamped1_q;
    assign clamped = clamped_q;
    logic signed [ACC_W-1:0] stored_q, stored_new_q;

    always_ff @(posedge clk) begin
        logic cl;
        if (clr) begin
            step_p_q     <= '0;
            clamped1_q   <= 1'b0;
            v1_q         <= 1'b0;
            want_err_q   <= 1'b0;
            stored_q     <= '0;
            stored_new_q <= '0;
        end else begin
            v1_q       <= start;
            want_err_q <= want_err;
            if (start) begin
                step_p_q     <= shift_rn48(step_v, sh, cl);
                clamped1_q   <= cl;
                stored_q     <= stored;
                stored_new_q <= stored_new;
            end
        end
    end

    // stage two: the two subtracts, each saturating into the container
    //
    // A CONCATENATION IS UNSIGNED, AND THAT COST A GATE RUN. The bounds were written `{1'b0, RN_MAX}` and
    // `{1'b1, RN_MIN}` straight in the comparison, so SystemVerilog made the whole comparison unsigned and
    // `t_w < 2^48 + 2^47` held for every value the container can carry. Every element then reported a saturation and
    // the target came back as the largest number the wire holds. The fix is to hold the bounds in SIGNED wires, which
    // is what `STEP_MAX` and `STEP_MIN` are, and to put every operand of a signed subtract into one first.
    localparam logic signed [ACC_W:0] STEP_MAX = {1'b0, RN_MAX};
    localparam logic signed [ACC_W:0] STEP_MIN = {1'b1, RN_MIN};

    logic signed [ACC_W:0] s_w, st_w, sn_w, t_w, t_sat, e_w;
    logic                  t_over, e_over;

    always_comb begin
        s_w  = {stored_q[ACC_W-1], stored_q};
        st_w = {step_p_q[ACC_W-1], step_p_q};
        t_w  = s_w - st_w;
        t_over = (t_w > STEP_MAX) || (t_w < STEP_MIN);
        t_sat  = t_over ? (t_w[ACC_W] ? STEP_MIN : STEP_MAX) : t_w;

        // THE ERROR IS MEASURED FROM THE SATURATED TARGET, which is the value the store actually took. Measuring it
        // from the unsaturated subtraction would credit the optimizer with a step the container refused.
        sn_w   = {stored_new_q[ACC_W-1], stored_new_q};
        e_w    = t_sat - sn_w;
        e_over = (e_w > STEP_MAX) || (e_w < STEP_MIN);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            target      <= '0;
            clamped_q   <= 1'b0;     // ONE SIGNAL, ONE BLOCK: this register belongs here, with the answer it describes
            err         <= '0;
            valid       <= 1'b0;
            sat_target  <= 1'b0;
            sat_err     <= 1'b0;
            saturations <= 32'd0;
            elements    <= 32'd0;
        end else begin
            valid <= v1_q;
            if (v1_q) begin
                clamped_q  <= clamped1_q;
                target     <= t_sat[ACC_W-1:0];
                sat_target <= t_over;
                err        <= e_over ? (e_w[ACC_W] ? RN_MIN : RN_MAX) : e_w[ACC_W-1:0];
                sat_err    <= want_err_q && e_over;
                if (t_over || (want_err_q && e_over)) saturations <= saturations + 32'd1;
                elements <= elements + 32'd1;
            end
        end
    end

endmodule
