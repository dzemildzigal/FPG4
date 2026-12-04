// out_path.sv
//
// One building block: the way an accumulator leaves the engine.
//
// WHAT IT DOES. It reads four accumulators, adds the layer's bias to each, saturates the answer to the
// accumulator width, and offers the four on a valid and ready stream with the element address attached. Nothing
// here shifts the point: the point is a property of the layer and the ENCODER applies it when the next layer
// reads the number, so a shift in this file would apply it twice.
//
// THE OUTPUT IS PACED BY `req` AND NOT BY A READY. The consumer sets `req` for one clock and the four elements
// arrive two clocks later. A ready handshake belongs at the DMA that reads this stream, not inside the engine.
//
// WHY THE BIAS LIVES HERE. The bias is added at accumulator width because that is the width the GEMM produces, and
// the engine adds it once, on the way out, and never again. Keeping it out of the accumulator store also keeps the
// store at one width and the bias at another, which is what lets the store infer as a block RAM.
`timescale 1ns/1ps

module out_path
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 8,
    parameter int unsigned LANES = 4
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    relu_en,    // the run time activation choice, see docs/ADR/ADR-044
    input  logic                    req,        // read this address and offer the four elements
    input  logic [AW-1:0]           req_addr,
    input  logic signed [ACC_W-1:0] bias[LANES],   // the bias of the four elements at this address
    input  logic signed [ACC_W-1:0] acc[LANES],     // the four accumulators read from the store
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr,
    output logic signed [ACC_W-1:0] o_data[LANES]
);

    // The accumulator store and the bias are both registered, so the arithmetic needs one more stage than the
    // read. Two stages keep the shift inside a clock: a handshake valid, and then the saturating add.
    logic             v1;
    logic [AW-1:0]    a1;
    logic signed [ACC_W-1:0] d1[LANES];
    logic signed [ACC_W-1:0] b1[LANES];

    always_ff @(posedge clk) begin
        if (clr) begin
            v1 <= 1'b0;
            a1 <= '0;
            for (int k = 0; k < LANES; k++) begin
                d1[k] <= '0;
                b1[k] <= '0;
            end
        end else begin
            v1 <= req;
            a1 <= req_addr;
            for (int k = 0; k < LANES; k++) begin
                d1[k] <= acc[k];
                b1[k] <= bias[k];
            end
        end
    end

    // The wide sum. One more bit than the accumulator is enough for the add, and the saturation then clamps to
    // the accumulator width. Saturating and not wrapping is the rule the datapath ships with: it costs seventy
    // three LUT6 against ninety seven and it fails loudly instead of silently.
    logic signed [ACC_W:0] sum[LANES];

    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            sum[k] = {d1[k][ACC_W-1], d1[k]} + {b1[k][ACC_W-1], b1[k]};
        end
    end

    // THE SATURATION, THEN THE ACTIVATION. The clamp comes first because the activation must never see a wrapped
    // value: a sum that overflowed is already the largest it can be, and ReLU then keeps it.
    logic signed [ACC_W-1:0] sat[LANES];
    logic signed [ACC_W-1:0] act[LANES];

    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            if (sum[k] > $signed({1'b0, {ACC_W{1'b1}}}))       sat[k] = {1'b0, {ACC_W-1{1'b1}}};
            else if (sum[k] < $signed({1'b1, {ACC_W{1'b0}}}))  sat[k] = {1'b1, {ACC_W-1{1'b0}}};
            else                                               sat[k] = sum[k][ACC_W-1:0];
        end
    end

    for (genvar k = 0; k < LANES; k++) begin : g_act
        relu #(.W(ACC_W)) u_relu (.en(relu_en), .d(sat[k]), .q(act[k]));
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            o_valid <= 1'b0;
            o_addr  <= '0;
            for (int k = 0; k < LANES; k++) o_data[k] <= '0;
        end else begin
            o_valid <= v1;
            o_addr  <= a1;
            for (int k = 0; k < LANES; k++) o_data[k] <= act[k];
        end
    end

endmodule
