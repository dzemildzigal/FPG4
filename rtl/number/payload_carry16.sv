// payload_carry16.sv
//
// Sixteen payload pairs of one block go in, and sixteen numbers that the adder tree can sum come out. It is the
// same job as `payload_mul16`, done in a form that costs less, and the lane imports THIS one.
//
// WHY THE SIGN IS NOT IN EVERY PRODUCT. The signed product in `payload_mul` costs 24 LUT6 and the unsigned
// magnitude product costs 8. The difference is the two's complement negation: invert the bits, then add one.
// Sixteen of those cost 384 LUT6 in `payload_mul16`, which is more than half of the lane.
//
// THE TRICK. A sum of signed numbers needs one negation per term. It does not need one CARRY per term.
// Write the negation of a value v as ~v + 1. Then
//     sum of sixteen signed terms = sum of the sixteen inverted magnitudes + the COUNT of the negatives.
// The "plus one" of every term becomes one small constant that the adder tree adds once.
//
// WHAT IT OUTPUTS. `q` is the magnitude, complemented when the sign bit is set, at the thirteen bit width of the
// block sum. negcnt is how many of the sixteen products are negative, 0 to 16. block_sum16_c adds the sixteen
// values and then adds the count.
`timescale 1ns/1ps

module payload_carry16
    import fpg4_pkg::*;
(
    input  payload_t a[BLOCK],
    input  payload_t b[BLOCK],
    input  logic [3:0] ea[BLOCK],         // shared activation encoding for the paired product bits
    output logic [7:0]        m[BLOCK],   // the unsigned product magnitude, 0 to 144
    output logic [BLOCK-1:0]  rep_o,      // one bit per element: 1 means the product is negative
    output logic [4:0]        negcnt      // how many of the sixteen products are negative
);

    // The same sixty-four entry table that payload_mul holds, indexed by {code_a, code_b}. Four bits per entry
    // would hold it, but eight keep this file a copy of the shipping table and not a new table.
    localparam logic [7:0] MP[64] = '{
        8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0, 8'd0,
        8'd0, 8'd1, 8'd2, 8'd3, 8'd4, 8'd6, 8'd8, 8'd12,
        8'd0, 8'd2, 8'd4, 8'd6, 8'd8, 8'd12, 8'd16, 8'd24,
        8'd0, 8'd3, 8'd6, 8'd9, 8'd12, 8'd18, 8'd24, 8'd36,
        8'd0, 8'd4, 8'd8, 8'd12, 8'd16, 8'd24, 8'd32, 8'd48,
        8'd0, 8'd6, 8'd12, 8'd18, 8'd24, 8'd36, 8'd48, 8'd72,
        8'd0, 8'd8, 8'd16, 8'd24, 8'd32, 8'd48, 8'd64, 8'd96,
        8'd0, 8'd12, 8'd24, 8'd36, 8'd48, 8'd72, 8'd96, 8'd144
    };

    logic [BLOCK-1:0] rep;               // one bit per element: 1 means the product is negative

    // Two output pairs share a LUT6_2.  `ea` holds the activation class computed once per activation
    // block.  The remaining four magnitude bits stay a plain six-input table lookup.
    localparam logic [63:0] INIT01 = 64'h260A2C000A000A00;
    localparam logic [63:0] INIT67 = 64'h8000000060C08000;
    localparam logic [63:0] INITRP = 64'h0FF00FF066666666;

    function automatic logic [1:0] lut_pair01(input logic [2:0] b, input logic [1:0] c);
        logic [4:0] idx;
        idx = {c[1], c[0], b[2], b[1], b[0]};
        lut_pair01 = {INIT01[32 + idx], INIT01[idx]};
    endfunction
    function automatic logic [1:0] lut_pair67(input logic [2:0] b, input logic [1:0] c);
        logic [4:0] idx;
        idx = {c[1], c[0], b[2], b[1], b[0]};
        lut_pair67 = {INIT67[32 + idx], INIT67[idx]};
    endfunction
    function automatic logic [1:0] rep_pair(input logic a0, input logic b0, input logic a1, input logic b1);
        rep_pair = {a1 ^ b1, a0 ^ b0};
    endfunction

    for (genvar i = 0; i < BLOCK; i++) begin : g_mul
        assign m[i][5:2] = MP[{a[i][PAYLOAD_MAG_W-1:0], b[i][PAYLOAD_MAG_W-1:0]}][5:2];
`ifdef SYNTHESIS
        LUT6_2 #(.INIT(INIT01)) u_p01 (
            .O5(m[i][0]), .O6(m[i][1]),
            .I0(b[i][0]), .I1(b[i][1]), .I2(b[i][2]),
            .I3(ea[i][0]), .I4(ea[i][1]), .I5(1'b1));
        LUT6_2 #(.INIT(INIT67)) u_p67 (
            .O5(m[i][6]), .O6(m[i][7]),
            .I0(b[i][0]), .I1(b[i][1]), .I2(b[i][2]),
            .I3(ea[i][2]), .I4(ea[i][3]), .I5(1'b1));
`else
        assign {m[i][1], m[i][0]} = lut_pair01(b[i][PAYLOAD_MAG_W-1:0], ea[i][1:0]);
        assign {m[i][7], m[i][6]} = lut_pair67(b[i][PAYLOAD_MAG_W-1:0], ea[i][3:2]);
`endif
    end
    for (genvar p = 0; p < BLOCK/2; p++) begin : g_rep_pair
`ifdef SYNTHESIS
        LUT6_2 #(.INIT(INITRP)) u_rep (
            .O5(rep[2*p]), .O6(rep[2*p+1]),
            .I0(a[2*p][PAYLOAD_W-1]), .I1(b[2*p][PAYLOAD_W-1]),
            .I2(a[2*p+1][PAYLOAD_W-1]), .I3(b[2*p+1][PAYLOAD_W-1]),
            .I4(1'b0), .I5(1'b1));
`else
        assign rep[2*p +: 2] = rep_pair(a[2*p][PAYLOAD_W-1], b[2*p][PAYLOAD_W-1],
                                        a[2*p+1][PAYLOAD_W-1], b[2*p+1][PAYLOAD_W-1]);
`endif
    end
    assign rep_o  = rep;
    assign negcnt = 5'($countones(rep));

endmodule
