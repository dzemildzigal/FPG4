`timescale 1ns/1ps

// hadamard16: one block of sixteen values through the Sylvester Hadamard matrix, four register stages, one block per
// clock.
//
// WHY THIS IS ON THE TRAINING PATH. The ladder's `hadv` arm multiplies every forward activation by a fixed rotation
// along K, `A = (H/4) D` with D the diagonal of sixteen signs, and the backward pass has to undo it on the gradient.
// The rotation makes the payload format, which is block floating point, see blocks that are more alike than raw
// activations are; the ladder measured that worth 9.88 of the 10.72 points that error compensation carries.
//
// EXACT IN INTEGERS, AND THERE IS NO DIVISION HERE. `fixp_train.rot_fwd` does not shift by two. It multiplies by the
// integer matrix and DECLARES the result two bits finer, at the point `P - 2`, so a quarter of a unit at the old point
// is one unit at the new one. A `>> 2` would floor two bits away, which is what the older `had16` arm did and what the
// ladder measured as a loss. So the values GROW by four here, and the width grows by four bits to hold that with room.
//
// THE SIGNS COME FIRST ON THE WAY BACK. `fixp_train.rot_bwd` is `butterfly16(g * signs)`, and the forward order is
// `butterfly16(a) * signs`. Applying the forward order to the gradient is the transposition fault the L8 arm `had2`
// shipped with. This block negates before it rotates, which is the backward order, and the port is named `in_sign` so
// no reader has to guess which one it is.
//
// WHY ONE STAGE PER CLOCK. Each stage is sixteen add and subtract operations on a wide value. Four stages in one clock
// is a chain of carries in front of a deep unit, and the plan's timing record says not to stack them. As a pipeline it
// costs four clocks of latency and one block per clock, against two hundred clocks of engine time per image.
//
// NO STAGE CAN OVERFLOW, AND THE WIDTH IS WHY. A 48 bit signed input grows by one bit per butterfly stage and there
// are four stages, so `OW = W + 4` holds every result exactly and no saturation logic exists. A bench that compares
// against Python's exact integers over the whole input range is the proof; if a caller ever wants a wider input, the
// parameter is what changes, and the bench says so.

module hadamard16
  import fpg4_pkg::*;
#(
    parameter int W  = 48,        // input width, signed, one value
    parameter int OW = W + 4      // output width: four butterfly stages each grow the value by one bit
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 valid,        // one clock: `x`, `in_sign`, and `sign_after` are valid
    input  logic signed [W-1:0]  x[16],
    input  logic [15:0]          in_sign,      // bit i set negates value i, before or after the butterfly
    input  logic                 sign_after,   // 0: rot_bwd order (signs first); 1: rot_fwd order (signs last)
    output logic                 valid_o,      // one clock, four clocks after the `valid` that produced it
    output logic signed [OW-1:0] y[16]
);

    localparam int B = 16;

    logic signed [OW-1:0] sgn[B];      // the sign stage, combinational from the input
    logic signed [OW-1:0] s1[B], s2[B], s3[B];
    logic signed [OW-1:0] n1[B], n2[B], n3[B], n4[B];
    logic signed [OW:0]   u1, w1, u2, w2, u3, w3, u4, w4;
    logic [3:0] vpipe;
    logic [15:0] sg1, sg2, sg3;        // input signs aligned with the four butterfly stages
    logic sa1, sa2, sa3;               // sign placement aligned with the butterfly stages
    logic [15:0] pre_sign;

    // ---------------------------------------------------------------- the sign stage
    // In the backward order the signs enter before stage one. In the forward order they stay off the input and
    // enter at the output register, so the same butterfly serves both directions.
    assign pre_sign = sign_after ? 16'd0 : in_sign;
    always_comb begin
        for (int i = 0; i < B; i++) sgn[i] = pre_sign[i] ? -OW'(x[i]) : OW'(x[i]);
    end

    // ---------------------------------------------------------------- the four butterfly stages, h = 1, 2, 4, 8
    always_comb begin
        for (int i = 0; i < B; i++) n1[i] = sgn[i];
        for (int i = 0; i < B; i += 2) begin
            u1 = {sgn[i][OW-1], sgn[i]} + {sgn[i+1][OW-1], sgn[i+1]};
            w1 = {sgn[i][OW-1], sgn[i]} - {sgn[i+1][OW-1], sgn[i+1]};
            n1[i]   = u1[OW-1:0];
            n1[i+1] = w1[OW-1:0];
        end
    end

    always_comb begin
        for (int i = 0; i < B; i++) n2[i] = s1[i];
        for (int i = 0; i < B; i += 4) begin
            for (int j = 0; j < 2; j++) begin
                u2 = {s1[i+j][OW-1], s1[i+j]} + {s1[i+2+j][OW-1], s1[i+2+j]};
                w2 = {s1[i+j][OW-1], s1[i+j]} - {s1[i+2+j][OW-1], s1[i+2+j]};
                n2[i+j]   = u2[OW-1:0];
                n2[i+2+j] = w2[OW-1:0];
            end
        end
    end

    always_comb begin
        for (int i = 0; i < B; i++) n3[i] = s2[i];
        for (int i = 0; i < B; i += 8) begin
            for (int j = 0; j < 4; j++) begin
                u3 = {s2[i+j][OW-1], s2[i+j]} + {s2[i+4+j][OW-1], s2[i+4+j]};
                w3 = {s2[i+j][OW-1], s2[i+j]} - {s2[i+4+j][OW-1], s2[i+4+j]};
                n3[i+j]   = u3[OW-1:0];
                n3[i+4+j] = w3[OW-1:0];
            end
        end
    end

    always_comb begin
        for (int i = 0; i < B; i++) n4[i] = s3[i];
        for (int j = 0; j < 8; j++) begin
            u4 = {s3[j][OW-1], s3[j]} + {s3[8+j][OW-1], s3[8+j]};
            w4 = {s3[j][OW-1], s3[j]} - {s3[8+j][OW-1], s3[8+j]};
            n4[j]   = u4[OW-1:0];
            n4[8+j] = w4[OW-1:0];
        end
    end

    // ---------------------------------------------------------------- one register block, one driver per signal
    always_ff @(posedge clk) begin
        if (clr) begin
            vpipe <= 4'd0;
            sg1 <= '0; sg2 <= '0; sg3 <= '0;
            sa1 <= 1'b0; sa2 <= 1'b0; sa3 <= 1'b0;
            for (int i = 0; i < B; i++) begin
                s1[i] <= '0;
                s2[i] <= '0;
                s3[i] <= '0;
                y[i]  <= '0;
            end
        end else begin
            vpipe <= {vpipe[2:0], valid};
            sg1 <= in_sign; sg2 <= sg1; sg3 <= sg2;
            sa1 <= sign_after; sa2 <= sa1; sa3 <= sa2;
            for (int i = 0; i < B; i++) begin
                s1[i] <= n1[i];
                s2[i] <= n2[i];
                s3[i] <= n3[i];
                y[i]  <= (sa3 && sg3[i]) ? -n4[i] : n4[i];
            end
        end
    end

    assign valid_o = vpipe[3];

endmodule
