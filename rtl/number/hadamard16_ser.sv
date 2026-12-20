`timescale 1ns/1ps
// hadamard16_ser: serial 16-point Sylvester Hadamard transform.
//
// One shared add/subtract unit and one 16-entry register bank replace the 64 parallel adders of the pipelined block.
// A block takes 4 stages x 8 pairs x 4 clocks = 128 clocks; the training step runs once per image block and the extra
// clocks are small beside the engine walk. The result is bit-identical to hadamard16 with the same sign order.
module hadamard16_ser
  import fpg4_pkg::*;
#(
    parameter int W  = 48,
    parameter int OW = W + 4
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic signed [W-1:0]  x[16],
    input  logic [15:0]          in_sign,
    input  logic                 sign_after,
    output logic                 busy,
    output logic                 done_o,
    output logic signed [OW-1:0] y[16]
);

    localparam int B = 16;
    logic signed [OW-1:0] arr[0:B-1];
    logic signed [OW-1:0] t_a, t_b;
    logic [15:0] in_sign_q;
    logic sign_after_q;
    logic [1:0] stage;
    logic [2:0] pair;
    logic active;
    logic done_q;

    typedef enum logic [2:0] {
        S_IDLE = 3'd0, S_RA = 3'd1, S_RB = 3'd2, S_SUM = 3'd3, S_DIF = 3'd4, S_DONE = 3'd5
    } st_e;
    st_e st;

    // pair (i, i + h) for h = 1, 2, 4, 8: insert a zero bit at position `stage`
    logic [3:0] a_idx, b_idx;
    always_comb begin
        unique case (stage)
            2'd0: a_idx = {pair[2:0], 1'b0};
            2'd1: a_idx = {pair[2], pair[1], 1'b0, pair[0]};
            2'd2: a_idx = {pair[2], 1'b0, pair[1:0]};
            default: a_idx = {1'b0, pair[2:0]};
        endcase
        b_idx = a_idx | (4'b0001 << stage);
    end

    logic [3:0] ridx;
    logic signed [OW-1:0] rd;
    always_comb begin
        ridx = (st == S_RB) ? b_idx : a_idx;
        rd   = arr[ridx];
    end

    // one shared add/subtract unit; the sum is written in S_SUM and the difference in S_DIF
    logic signed [OW:0] sum_ext, dif_ext;
    logic signed [OW-1:0] wdata;
    always_comb begin
        sum_ext = {t_a[OW-1], t_a} + {t_b[OW-1], t_b};
        dif_ext = {t_a[OW-1], t_a} - {t_b[OW-1], t_b};
        wdata   = (st == S_SUM) ? sum_ext[OW-1:0] : dif_ext[OW-1:0];
    end
    logic we;
    assign we = (st == S_SUM) || (st == S_DIF);

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            t_a <= '0; t_b <= '0;
            stage <= 2'd0; pair <= 3'd0;
            active <= 1'b0; done_q <= 1'b0;
            in_sign_q <= 16'd0; sign_after_q <= 1'b0;
            for (int i = 0; i < B; i++) arr[i] <= '0;
        end else begin
            done_q <= 1'b0;
            if ((st == S_SUM) || (st == S_DIF)) begin
                for (int i = 0; i < B; i++)
                    if ((st == S_SUM) ? (a_idx == 4'(i)) : (b_idx == 4'(i)))
                        arr[i] <= wdata;
            end
            case (st)
                S_IDLE: begin
                    if (start) begin
                        for (int i = 0; i < B; i++) begin
                            if (sign_after) arr[i] <= OW'(x[i]);
                            else            arr[i] <= in_sign[i] ? -OW'(x[i]) : OW'(x[i]);
                        end
                        in_sign_q    <= in_sign;
                        sign_after_q <= sign_after;
                        stage        <= 2'd0;
                        pair         <= 3'd0;
                        active       <= 1'b1;
                        st           <= S_RA;
                    end
                end
                S_RA: begin
                    t_a <= rd;
                    st  <= S_RB;
                end
                S_RB: begin
                    t_b <= rd;
                    st  <= S_SUM;
                end
                S_SUM: begin
                    st <= S_DIF;
                end
                S_DIF: begin
                    if ((stage == 2'd3) && (pair == 3'd7)) begin
                        active <= 1'b0;
                        done_q <= 1'b1;
                        st     <= S_IDLE;
                    end else if (pair == 3'd7) begin
                        pair  <= 3'd0;
                        stage <= stage + 2'd1;
                        st    <= S_RA;
                    end else begin
                        pair <= pair + 3'd1;
                        st   <= S_RA;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign busy   = active;
    assign done_o = done_q;
    always_comb begin
        for (int i = 0; i < B; i++)
            y[i] = (sign_after_q && in_sign_q[i]) ? -arr[i] : arr[i];
    end

endmodule
