`timescale 1ns/1ps
// opt_mul16: signed 64-bit low product using one 16x16 unsigned multiplier over limb pairs.
// The first pair is issued on the start edge; the last pair and the sign finish in one state.
module opt_mul16 (
    input  logic               clk,
    input  logic               clr,
    input  logic               start,
    input  logic signed [63:0] a,
    input  logic signed [63:0] b,
    output logic signed [63:0] p,
    output logic               busy,
    output logic               done
);

    typedef enum logic [1:0] {M_IDLE, M_RUN, M_FINAL} st_e;
    st_e st;
    logic [63:0] ma, mb, acc;
    logic        sign_r;
    logic [2:0]  la, lb;
    logic [1:0]  i, j;
    logic [31:0] prod_q;
    logic [1:0]  sh_q;
    logic        prod_vld;

    function automatic logic [63:0] abs64(input logic signed [63:0] x);
        abs64 = x[63] ? (~$unsigned(x) + 64'd1) : $unsigned(x);
    endfunction
    function automatic logic [2:0] nlimbs(input logic [63:0] x);
        if (|x[63:48])      nlimbs = 3'd4;
        else if (|x[47:32]) nlimbs = 3'd3;
        else if (|x[31:16]) nlimbs = 3'd2;
        else if (|x[15:0])  nlimbs = 3'd1;
        else                nlimbs = 3'd0;
    endfunction
    function automatic logic [15:0] limb(input logic [63:0] x, input logic [1:0] k);
        case (k)
            2'd0: limb = x[15:0];
            2'd1: limb = x[31:16];
            2'd2: limb = x[47:32];
            default: limb = x[63:48];
        endcase
    endfunction
    function automatic logic [4:0] advance(input logic [1:0] ci, input logic [1:0] cj,
                                           input logic [2:0] bla, input logic [2:0] blb);
        if (({1'b0, cj} + 3'd1 < blb) && ({1'b0, ci} + {1'b0, cj} + 3'd1 < 3'd4))
            advance = {1'b1, ci, cj + 2'd1};
        else if ({1'b0, ci} + 3'd1 < bla)
            advance = {1'b1, ci + 2'd1, 2'd0};
        else
            advance = 5'd0;
    endfunction

    logic [63:0] abs_a, abs_b, term_prev, acc_next;
    logic [2:0]  la_new, lb_new;
    logic [31:0] prod_next;
    logic [15:0] la_limb, lb_limb;
    logic [4:0]  nxt;
    always_comb begin
        abs_a  = abs64(a);
        abs_b  = abs64(b);
        la_new = nlimbs(abs_a);
        lb_new = nlimbs(abs_b);
        la_limb = limb(ma, i);
        lb_limb = limb(mb, j);
        prod_next = la_limb * lb_limb;
        term_prev = 64'(prod_q) << (16 * sh_q);
        acc_next  = acc + term_prev;
        nxt = advance(i, j, la, lb);
    end

    logic [4:0] nxt0;
    always_comb nxt0 = advance(2'd0, 2'd0, la_new, lb_new);

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= M_IDLE;
            p <= 64'sd0;
            done <= 1'b0;
            ma <= 64'd0; mb <= 64'd0; acc <= 64'd0;
            sign_r <= 1'b0; la <= 3'd0; lb <= 3'd0;
            i <= 2'd0; j <= 2'd0;
            prod_q <= 32'd0; sh_q <= 2'd0; prod_vld <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                M_IDLE: begin
                    if (start) begin
                        ma <= abs_a;
                        mb <= abs_b;
                        sign_r <= a[63] ^ b[63];
                        la <= la_new;
                        lb <= lb_new;
                        acc <= 64'd0;
                        if (la_new == 3'd0 || lb_new == 3'd0) begin
                            p <= 64'sd0;
                            done <= 1'b1;
                            st <= M_IDLE;
                        end else begin
                            prod_q <= limb(abs_a, 2'd0) * limb(abs_b, 2'd0);
                            sh_q <= 2'd0;
                            prod_vld <= 1'b1;
                            i <= nxt0[3:2];
                            j <= nxt0[1:0];
                            st <= nxt0[4] ? M_RUN : M_FINAL;
                        end
                    end
                end
                M_RUN: begin
                    acc <= acc_next;
                    prod_q <= prod_next;
                    sh_q <= i + j;
                    prod_vld <= 1'b1;
                    i <= nxt[3:2];
                    j <= nxt[1:0];
                    if (!nxt[4]) st <= M_FINAL;
                end
                M_FINAL: begin
                    p <= sign_r ? -$signed(acc_next) : $signed(acc_next);
                    done <= 1'b1;
                    prod_vld <= 1'b0;
                    st <= M_IDLE;
                end
                default: st <= M_IDLE;
            endcase
        end
    end

    assign busy = (st != M_IDLE);
endmodule
