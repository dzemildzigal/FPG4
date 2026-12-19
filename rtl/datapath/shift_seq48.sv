`timescale 1ns/1ps

// shift_seq48: iterative 48-bit rounded/saturating shift, equivalent to fpg4_pkg.shift_rn48.
// One bit per clock; left shifts saturate and report clamped, right shifts round half away from zero.

module shift_seq48 (
    input  logic               clk,
    input  logic               clr,
    input  logic               start,
    input  logic signed [47:0] v,
    input  logic signed [7:0]  s,
    output logic signed [47:0] q,
    output logic               clamped,
    output logic               busy,
    output logic               done
);

    typedef enum logic [2:0] {T_IDLE, T_LEFT, T_RIGHT, T_FIN} st_e;
    st_e st;
    logic signed [47:0] work_s;
    logic [47:0] work_u;
    logic [5:0] n;
    logic last, sign_r, zero_r, ovf;

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= T_IDLE;
            q <= 48'sd0;
            clamped <= 1'b0;
            done <= 1'b0;
            work_s <= 48'sd0;
            work_u <= 48'd0;
            n <= 6'd0; last <= 1'b0; sign_r <= 1'b0; zero_r <= 1'b0; ovf <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                T_IDLE: begin
                    if (start) begin
                        work_s <= v;
                        sign_r <= v[47];
                        zero_r <= (v == 48'sd0);
                        ovf <= 1'b0;
                        last <= 1'b0;
                        if (s >= 8'sd0) begin
                            logic [7:0] su;
                            su = (s > 8'sd47) ? 8'd47 : 8'(s);
                            n <= 6'(su);
                            st <= T_LEFT;
                        end else begin
                            logic [8:0] negs;
                            negs = 9'd0 - 9'(s);
                            n <= (negs > 9'd62) ? 6'd62 : 6'(negs);
                            work_u <= v[47] ? (~$unsigned(v) + 48'd1) : $unsigned(v);
                            st <= T_RIGHT;
                        end
                    end
                end
                T_LEFT: begin
                    if (n == 6'd0) st <= T_FIN;
                    else begin
                        if (work_s[47] != work_s[46]) ovf <= 1'b1;
                        work_s <= work_s << 1;
                        n <= n - 6'd1;
                    end
                end
                T_RIGHT: begin
                    if (n == 6'd0) st <= T_FIN;
                    else begin
                        if (n == 6'd1) last <= work_u[0];
                        work_u <= work_u >> 1;
                        n <= n - 6'd1;
                    end
                end
                T_FIN: begin
                    if (s >= 8'sd0) begin
                        if (ovf) begin
                            q <= sign_r ? 48'sh8000_0000_0000 : 48'sh7fff_ffff_ffff;
                            clamped <= !zero_r;
                        end else begin
                            q <= work_s;
                            clamped <= 1'b0;
                        end
                    end else begin
                        logic [47:0] r;
                        r = work_u + (last ? 48'd1 : 48'd0);
                        q <= sign_r ? -$signed(r) : $signed(r);
                        clamped <= 1'b0;
                    end
                    done <= 1'b1;
                    st <= T_IDLE;
                end
                default: st <= T_IDLE;
            endcase
        end
    end
    assign busy = (st != T_IDLE);
endmodule
