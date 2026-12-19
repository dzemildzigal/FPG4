`timescale 1ns/1ps

// opt_shift: one iterative 64-bit shift, matching fpg4_pkg.shift_rn64 and rhe_shift64.
//
// mode 0: shift_rn64(v, s)   left shift for s>=0, rounded right shift for s<0
// mode 1: rhe_shift64(v, s)  round half to even right shift by s in 0..62
// mode 2: logical right shift of v by s in 0..63
//
// One bit per clock. The combinational barrel shifter it replaces was 14 ns of logic and most of the
// optimizer area; this block is a 64-bit shift register and a small counter.

module opt_shift (
    input  logic               clk,
    input  logic               clr,
    input  logic               start,
    input  logic [1:0]         mode,
    input  logic signed [63:0] v,
    input  logic signed [8:0]  s,
    output logic signed [63:0] q,
    output logic               busy,
    output logic               done
);

    typedef enum logic [2:0] {I_IDLE, I_LEFT, I_RIGHT, I_RHE, I_LOGR, I_FIN} st_e;
    st_e st;
    logic [63:0] work_u;
    logic signed [63:0] work_s;
    logic [6:0] n;
    logic last, sticky, sign_r;

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= I_IDLE;
            q <= 64'sd0;
            done <= 1'b0;
            work_u <= 64'd0;
            work_s <= 64'sd0;
            n <= 7'd0; last <= 1'b0; sticky <= 1'b0; sign_r <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                I_IDLE: begin
                    if (start) begin
                        work_u <= $unsigned(v);
                        work_s <= v;
                        sign_r <= v[63];
                        last <= 1'b0;
                        sticky <= 1'b0;
                        if (mode == 2'd0) begin
                            if (s >= 9'sd0) begin
                                n <= (s > 9'sd62) ? 7'd62 : 7'(s);
                                st <= I_LEFT;
                            end else begin
                                logic [8:0] negs;
                                negs = 9'd0 - s;
                                n <= (s == -9'sd63) ? 7'd62 : ((negs > 9'd63) ? 7'd62 : 7'(negs));
                                if (v[63]) work_u <= (~$unsigned(v) + 64'd1); else work_u <= $unsigned(v);
                                st <= I_RIGHT;
                            end
                        end else if (mode == 2'd1) begin
                            n <= (s[6:0] > 7'd62) ? 7'd62 : s[6:0];
                            st <= I_RHE;
                        end else begin
                            n <= 7'(s[5:0]);
                            st <= I_LOGR;
                        end
                    end
                end
                I_LEFT: begin
                    if (n == 7'd0) st <= I_FIN;
                    else begin work_s <= work_s << 1; n <= n - 7'd1; end
                end
                I_RIGHT: begin
                    if (n == 7'd0) st <= I_FIN;
                    else begin
                        if (n == 7'd1) last <= work_u[0];
                        work_u <= work_u >> 1;
                        n <= n - 7'd1;
                    end
                end
                I_RHE: begin
                    if (n == 7'd0) st <= I_FIN;
                    else begin
                        if (n == 7'd1) last <= work_s[0];
                        else if (work_s[0]) sticky <= 1'b1;
                        work_s <= work_s >>> 1;
                        n <= n - 7'd1;
                    end
                end
                I_LOGR: begin
                    if (n == 7'd0) st <= I_FIN;
                    else begin work_u <= work_u >> 1; n <= n - 7'd1; end
                end
                I_FIN: begin
                    // decide the answer from the mode captured implicitly by the path taken
                    case (mode)
                        2'd0: begin
                            if (s >= 9'sd0) q <= work_s;
                            else begin
                                logic [63:0] r;
                                r = work_u + (last ? 64'd1 : 64'd0);
                                q <= sign_r ? -$signed(r) : $signed(r);
                            end
                        end
                        2'd1: begin
                            logic up;
                            up = last && (sticky || work_s[0]);
                            q <= work_s + (up ? 64'sd1 : 64'sd0);
                        end
                        default: q <= $signed(work_u);
                    endcase
                    done <= 1'b1;
                    st <= I_IDLE;
                end
                default: st <= I_IDLE;
            endcase
        end
    end

    assign busy = (st != I_IDLE);
endmodule
