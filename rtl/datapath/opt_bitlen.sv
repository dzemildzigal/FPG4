`timescale 1ns/1ps

// opt_bitlen: bit_length of a signed 64-bit integer, one magnitude shift per clock.
// The result is 0 for zero, otherwise the position of the top set bit of the magnitude plus one.

module opt_bitlen (
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic signed [63:0] v,
    output logic [6:0]        len,
    output logic              busy,
    output logic              done
);

    typedef enum logic [1:0] {B_IDLE, B_RUN, B_FIN} st_e;
    st_e st;
    logic [63:0] work;
    logic [6:0]  n;

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= B_IDLE;
            work <= 64'd0;
            n <= 7'd0;
            len <= 7'd0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                B_IDLE: begin
                    if (start) begin
                        work <= v[63] ? (~$unsigned(v) + 64'd1) : $unsigned(v);
                        n <= 7'd0;
                        st <= B_RUN;
                    end
                end
                B_RUN: begin
                    if (work == 64'd0) st <= B_FIN;
                    else begin
                        work <= work >> 1;
                        n <= n + 7'd1;
                    end
                end
                B_FIN: begin
                    len <= n;
                    done <= 1'b1;
                    st <= B_IDLE;
                end
                default: st <= B_IDLE;
            endcase
        end
    end

    assign busy = (st != B_IDLE);
endmodule
