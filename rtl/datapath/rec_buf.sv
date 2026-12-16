`timescale 1ns/1ps

// rec_buf: records in address order, one presented while the next fills. A two-entry FIFO, and that is the whole design.
//
// THE LAST THREE ATTEMPTS FAILED BECAUSE THREE PIECES OF STATE HAD NO OWNER BETWEEN THEM: `cur`, a `full` bit per buffer,
// and an expression that chose where to fill based on who was presented. The moment the walk took its record the flags
// and the choice disagreed, and a fill landed in the buffer the walk had just released. Record nought passed; record one
// came back as [mem 32, mem 33, mem 2, mem 3, ...].
//
// A TWO-BUFFER STORE IS A FIFO WITH TWO SLOTS. One write index, one read index, one occupancy count, and nothing else:
//
//     wptr    the slot the next record is written into
//     rptr    the slot the walk is reading
//     count   nought, one or two - the only thing that decides whether a fetch may start
//
// Starting a record needs `count < 2`. Taking a record needs `count != 0`. The fetch continues inside a record without
// consulting anything, because a half-written record has already claimed its slot.
//
// THE ADDRESS IS `base + fetch_q * stride + wcnt`. `stride` separates RECORDS and `wcnt` counts WORDS inside one, and
// fault 157 was this multiplication written against the word count. The bench prints every address.

module rec_buf
  import fpg4_pkg::*;
  #(
    parameter int unsigned NW = 32,
    parameter int unsigned AW = 32
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [31:0]          nrec,
    input  logic [AW-1:0]        base,
    input  logic [AW-1:0]        stride,

    output logic                 rd_en,
    output logic [AW-1:0]        rd_addr,
    input  logic [63:0]          rd_data,
    input  logic                 rd_valid,

    output logic [NW*64-1:0]     rec,
    output logic                 rec_valid,
    input  logic                 take,

    output logic                 dbg_wr,
    output logic [31:0]          dbg_wcnt,
    output logic                 dbg_wptr,
    output logic [1:0]           dbg_count,
    output logic [31:0]          nfetched,
    output logic                 busy,
    output logic                 done
  );

    logic [NW*64-1:0] hold_q[2];
    logic             wptr, rptr;
    logic [1:0]       count;
    logic [31:0]      fetch_q, wcnt, nfetched_q;
    logic [AW-1:0]    fbase_q;       // base + fetch * stride, stepped: no multiply in the address path
    logic             rd_wait;
    logic             fill_idx;
    logic             may_issue, last_word, fill_done, try_take;
    logic [1:0]       count_n;

    always_comb begin
        may_issue = !rd_wait && (fetch_q < nrec) && ((wcnt != '0) || (count < 2'd2));
        last_word = (wcnt + 32'd1 >= 32'(NW));
        fill_done = rd_wait && rd_valid && last_word;
        try_take  = take && (count != 2'd0);
        count_n   = count + (fill_done ? 2'd1 : 2'd0) - (try_take ? 2'd1 : 2'd0);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            wptr       <= 1'b0;
            rptr       <= 1'b0;
            count      <= 2'd0;
            fetch_q    <= '0;
            wcnt       <= '0;
            nfetched_q <= '0;
            fbase_q    <= '0;
            rd_en      <= 1'b0;
            rd_addr    <= '0;
            rd_wait    <= 1'b0;
            fill_idx   <= 1'b0;
            dbg_wr     <= 1'b0;
            dbg_wcnt   <= '0;
            done       <= 1'b0;
        end else begin
            rd_en  <= 1'b0;
            dbg_wr <= 1'b0;
            done   <= 1'b0;
            if (start) begin
                wptr       <= 1'b0;
                rptr       <= 1'b0;
                count      <= 2'd0;
                fetch_q    <= '0;
                wcnt       <= '0;
                nfetched_q <= '0;
                fbase_q    <= base;
                rd_wait    <= 1'b0;
            end else begin
                count <= count_n;
                // the write pointer names the slot for the whole record, latched at its first word
                if (may_issue) begin
                    rd_addr <= fbase_q + AW'(wcnt);
                    rd_en   <= 1'b1;
                    rd_wait <= 1'b1;
                    if (wcnt == '0) fill_idx <= wptr;
                end
                if (rd_wait && rd_valid) begin
                    rd_wait <= 1'b0;
                    hold_q[fill_idx][wcnt*64 +: 64] <= rd_data;
                    dbg_wr   <= 1'b1;
                    dbg_wcnt <= wcnt;
                    if (last_word) begin
                        wcnt       <= '0;
                        fetch_q    <= fetch_q + 32'd1;
                        fbase_q    <= fbase_q + stride;
                        nfetched_q <= nfetched_q + 32'd1;
                        wptr       <= ~wptr;
                    end else begin
                        wcnt <= wcnt + 32'd1;
                    end
                end
                if (try_take) begin
                    rptr <= ~rptr;
                end
                if (count_n == 2'd0 && fetch_q >= nrec) done <= 1'b1;
            end
        end
    end

    assign rec        = hold_q[rptr];
    assign rec_valid  = (count != 2'd0);
    assign nfetched   = nfetched_q;
    assign dbg_wptr   = wptr;
    assign dbg_count  = count;
    assign busy       = (fetch_q < nrec) || (count != 2'd0);

endmodule
