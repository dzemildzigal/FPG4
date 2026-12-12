`timescale 1ns/1ps

// rec_fetch: one record out of memory, word by word, assembled in address order.
//
// THIS IS THE FIRST HALF OF THE PREFETCH AND NOTHING ELSE. ADR-049's schedule needs two buffers; two buffers with an
// unexplained wrong word is a block that cannot be trusted, and the last attempt at it ended with all thirty-two words
// present and none of them a word the memory holds. So this block fetches ONE record, presents it, and is done. It has
// two debug ports, `dbg_wr` and `dbg_wcnt`, that report the write position at the moment a word is stored — the numbers
// a two-buffer version would have hidden.
//
// THE ADDRESS IS ISSUED ONLY WHEN NOTHING IS IN FLIGHT, and the write position comes from the same counter that built the
// address, so a word cannot be stored anywhere but where its address said. That is the property the last attempt lost.
//
// THE POINTER IS UNSIGNED AND WIDE ENOUGH (fault 133): `wcnt` counts to NW-1, a word, not a signed shift amount.

module rec_fetch
  import fpg4_pkg::*;
  #(
    parameter int unsigned NW = 32,
    parameter int unsigned AW = 32
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [AW-1:0]        base,

    output logic                 rd_en,
    output logic [AW-1:0]        rd_addr,
    input  logic [63:0]          rd_data,
    input  logic                 rd_valid,

    output logic [NW*64-1:0]     rec,
    output logic                 rec_valid,
    input  logic                 take,

    output logic                 dbg_wr,
    output logic [31:0]          dbg_wcnt,
    output logic                 busy,
    output logic                 done
  );

    typedef enum logic [1:0] {S_IDLE, S_FETCH, S_SHOW, S_DONE} state_t;
    state_t st;

    logic [NW*64-1:0] hold_q;
    logic [31:0]      wcnt;
    logic             rd_wait;

    always_ff @(posedge clk) begin
        if (clr) begin
            st       <= S_IDLE;
            wcnt     <= '0;
            rd_en    <= 1'b0;
            rd_addr  <= '0;
            rd_wait  <= 1'b0;
            dbg_wr   <= 1'b0;
            dbg_wcnt <= '0;
            done     <= 1'b0;
        end else begin
            rd_en  <= 1'b0;
            dbg_wr <= 1'b0;
            done   <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        wcnt    <= '0;
                        rd_wait <= 1'b0;
                        st      <= S_FETCH;
                    end
                end
                // one address out, one word back, store it where the counter says, advance
                S_FETCH: begin
                    if (!rd_wait) begin
                        // WORDS INSIDE A RECORD ARE CONSECUTIVE. `stride` is the distance between RECORDS, and
                        // multiplying by it here walks 0, 32, 64, 96 through a single record: the words are real words
                        // and none of them is at the address asked for. This cost four runs on `rec_buf` before the
                        // bench printed the addresses.
                        rd_addr <= base + AW'(wcnt);
                        rd_en   <= 1'b1;
                        rd_wait <= 1'b1;
                    end else if (rd_valid) begin
                        rd_wait           <= 1'b0;
                        hold_q[wcnt*64 +: 64] <= rd_data;
                        dbg_wr            <= 1'b1;
                        dbg_wcnt          <= wcnt;
                        if (wcnt + 32'd1 >= 32'(NW)) st <= S_SHOW;
                        else wcnt <= wcnt + 32'd1;
                    end
                end
                S_SHOW: begin
                    if (take) st <= S_DONE;
                end
                S_DONE: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign rec       = hold_q;
    assign rec_valid = (st == S_SHOW) || (st == S_DONE);
    assign busy      = (st != S_IDLE);

endmodule
