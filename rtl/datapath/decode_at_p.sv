`timescale 1ns/1ps

// decode_at_p: an FP4 code and its block's scale code, as the INTEGER they stand for at the point P.
//
// `fixp_train.decode` is `payload_dec` plus one shift, and this is that shift. It is the piece of the store projection
// that had no fabric block: `payload_dec` gives the sign, the zero flag and the magnitude, and the scale's own exponent
// plus the format's fields plus the point make the shift.
//
//     h  = MAG[code & 7]                     0 1 2 3 4 6 8 12
//     N  = 4 + (ws & 3)                      the scale's mantissa on top of its base
//     sh = (ws >> 2) + 68 - 31 - 2 - P - 1   the format's offset, bias, mantissa width, the point, and the reference's -1
//     v  = shift_rn(h N, sh)                 negative when bit 3 of the code is set
//
// THE SHIFT IS SIGNED, TERM BY TERM, for fault 137's reason: `68 - 31 - 2 - P - 1` goes negative for a high point, and an
// unsigned eight bit expression turns minus twenty eight into two hundred and twenty-eight and the answer into a left
// shift of two hundred octaves.

module decode_at_p
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 16,
    parameter int unsigned PW  = 7,
    parameter int unsigned WW  = 8,
    parameter int unsigned OW  = 48          // the widest a decoded store gets: 36 bits at P = 32, and 48 covers the format
)(
    input  logic                clk,
    input  logic                clr,
    input  logic                en,
    input  logic [PW-1:0]       P,
    input  logic [WW-1:0]       ws,          // the scale code of the block these sixteen codes belong to
    input  logic [3:0]          code[N],

    output logic signed [OW-1:0] v[N],
    output logic                valid
);

    // the FP4 magnitudes, `block_gemm.MAG`
    function automatic logic [3:0] mag(input logic [2:0] c);
        case (c)
            3'd0: mag = 4'd0;
            3'd1: mag = 4'd1;
            3'd2: mag = 4'd2;
            3'd3: mag = 4'd3;
            3'd4: mag = 4'd4;
            3'd5: mag = 4'd6;
            3'd6: mag = 4'd8;
            default: mag = 4'd12;
        endcase
    endfunction

    logic signed [8:0] sh;
    logic signed [OW-1:0] v_c[N];

    always_comb begin
        sh = 9'(ws >> 2) + 9'sd68 - 9'sd31 - 9'sd2 - 9'(P) - 9'sd1;
        for (int i = 0; i < N; i++) begin
            logic signed [63:0] u;
            // N = (1 << M) + (ws & ((1 << M) - 1)) WITH M = 2, so the base is FOUR and not two. The first version
            // wrote the shift count instead of its value and every decoded weight came out five sevenths of its own
            // size: a wrong constant scaled by a ratio, which no power-of-two sanity check would ever catch.
            u = shift_rn64(64'(64'(4) + 64'(ws & 8'h03)) * 64'(mag(code[i][2:0])), sh);
            v_c[i] = OW'(code[i][3] ? -u : u);
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid <= 1'b0;
            for (int i = 0; i < N; i++) v[i] <= '0;
        end else begin
            valid <= en;
            if (en) for (int i = 0; i < N; i++) v[i] <= v_c[i];
        end
    end

endmodule
