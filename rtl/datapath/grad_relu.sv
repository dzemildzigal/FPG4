`timescale 1ns/1ps

// grad_relu: the activation's derivative for the backward pass, which is a mask and not a multiply.
//
// THE REFERENCE IS `fixp_train.backward_fp4`: `dz = np.where(caches[i-1]["z"] > 0, da, 0)`. The forward pass
// rectifies with `np.maximum(z, 0)`, so the derivative is one where the sum was strictly positive and nought anywhere
// else. A leaky variant does not exist in this project and the port names say so.
//
// WHY IT IS A BLOCK AND NOT A LINE OF CODE. The `z` it needs is the FORWARD pass's sum for the same layer, and the
// `dA` it needs comes from the gradient GEMM of the layer above. Two different runs, two different points, one
// contract: which `z` belongs to which `dA`. That is exactly the kind of join that a bench at the consumer's width
// catches and a single-line `where` in Python cannot.
//
// THE WIDTHS ARE NOT THE SAME AND THAT IS THE POINT. `dA` is wider than `z`: the rotation grows a value by four bits
// (`hadamard16`) and the gradient GEMM adds its own. So the mask passes a 52 bit value and reads a 48 bit sign.
//
// ONE CLOCK OF LATENCY, so the caller can read the masked value on the clock after it offered both operands.

module grad_relu
  import fpg4_pkg::*;
#(
    parameter int N  = 64,       // the layer's width
    parameter int ZW = 48,       // the forward sum's width, signed: only its sign is read
    parameter int DW = 52        // the gradient's width, signed: it is passed through unchanged
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 valid,
    input  logic signed [ZW-1:0] z[N],
    input  logic signed [DW-1:0] da[N],
    output logic                 valid_o,
    output logic signed [DW-1:0] dz[N],
    output logic [31:0]          kept,     // values that passed the mask, a counter for the board
    output logic [31:0]          masked    // values the rectifier killed
);

    // THE COUNT IS ONE ADDITION, NOT ONE PER VALUE. N non-blocking assignments to the same counter in one clock add
    // ONE, not N, and the bench caught it: sixty four blocks of sixty four values counted ninety six. The count is
    // summed combinationally and added once.
    logic [7:0] n_pos;

    always_comb begin
        n_pos = 8'd0;
        for (int i = 0; i < N; i++) n_pos = n_pos + ((z[i] > 0) ? 8'd1 : 8'd0);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid_o <= 1'b0;
            kept    <= 32'd0;
            masked  <= 32'd0;
            for (int i = 0; i < N; i++) dz[i] <= '0;
        end else begin
            valid_o <= valid;
            if (valid) begin
                for (int i = 0; i < N; i++) dz[i] <= (z[i] > 0) ? da[i] : DW'(0);
                kept   <= kept   + 32'(n_pos);
                masked <= masked + 32'(N - n_pos);
            end
        end
    end

endmodule
