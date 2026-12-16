// grad_window.sv
//
// THE OPERAND WINDOW. A layer's input integers sit here while the encoder reads them.
//
// ONE RECORD IS ONE WORD. A record is sixteen values, one per image, and the sixteen values are stored TOGETHER in
// one 640-bit word. The old shape held them in sixteen separate rows and served the record with sixteen parallel
// reads of sixteen different words: a block RAM has two ports, so Vivado dissolved 8 x 16 x 64 x 40 = 327,680 bits
// into 327,680 flip-flops and 104,783 LUT of muxes (docs/rtl-plan.md 5.168). One word, one read port, one write port.
//
// THE FILL IS READ-MODIFY-WRITE. Values arrive one per clock with their image number, which is the interface the
// callers already use. Each value reads its record, replaces its own field, and writes the record back one clock
// later: one read and one write per clock, which is exactly one simple dual-port block RAM.
//
// A WRITE TO THE SAME (block, position) MUST BE AT LEAST TWO CLOCKS APART, because the read of the next fill could
// collide with the write-back of the previous one. The fills walk position-inner, so consecutive clocks hit
// consecutive records and one record recurs only after N clocks.
//
// TWO READ ORIENTATIONS, ONE MEMORY:
//   tr_en = 0  (column)  one record per clock: all sixteen images at one position. One clock of latency.
//   tr_en = 1  (row)     all sixteen positions of one image. The sweep issues sixteen reads, one per clock, and
//                        returns the record when the last one lands: eighteen clocks of latency, signalled by
//                        col_valid. The encoder waits for win_valid, so a slower answer costs clocks and no
//                        correctness. The result is HELD until the next request, because the encoder samples
//                        win_valid on its data clock (phi = 1) and a one-clock pulse on the address clock is missed.
//
// Copyright 2026 FPG4 project
`timescale 1ns/1ps

module grad_window
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 64,      // values per image
    parameter int unsigned DW  = 40,      // bits per value, signed
    parameter int unsigned AW  = 6,       // log2 of N, the position width
    parameter int unsigned NB  = 1,       // how many groups of sixteen images the window holds
    parameter int unsigned BAW = 1        // log2 of NB, the block index width
)(
    input  logic                     clk,
    input  logic                     clr,

    // WRITE: one value of one image. Sixteen images of N values are N*16 clocks and nothing is ever overwritten
    // before it is read.
    input  logic                     wr_en,
    input  logic [BAW-1:0]           wr_blk,
    input  logic [3:0]               wr_img,
    input  logic [AW-1:0]            wr_pos,
    input  logic signed [DW-1:0]     wr_val,

    // READ: one record, sixteen values, one clock (column) or eighteen clocks (row).
    input  logic                     col_en,
    input  logic [BAW-1:0]           col_blk,
    input  logic [AW-1:0]            col_pos,
    input  logic                     tr_en,     // the record is a ROW of the block, not a column
    output logic signed [DW-1:0]     col_vec[16],
    output logic                     col_valid
);

    localparam int unsigned NWORD = NB * N;   // one word per (block, position)
    localparam int unsigned WW    = 16 * DW;  // one record: sixteen values
    localparam int unsigned IW    = BAW + AW; // the word index width

    logic [WW-1:0] mem [0:NWORD-1];
    logic [WW-1:0] rdata_q;

    // ------------------------------------------------------------------ the fill: read, modify, write
    logic                  wr_q;
    logic [IW-1:0]         wr_addr_q;
    logic [3:0]            wr_img_q;
    logic signed [DW-1:0]  wr_val_q;

    // ------------------------------------------------------------------ the reads
    logic                  col_rd;       // a column read was issued last clock
    logic                  tr_busy;      // a row sweep is running
    logic [3:0]            tr_i;         // the position being read this clock
    logic [3:0]            tr_img_q;     // the image whose row is wanted
    logic [BAW-1:0]        tr_blk_q;
    logic                  tr_iss_v;     // a sweep read was issued last clock
    logic [3:0]            tr_iss_slot;
    logic                  tr_served;    // this address has been answered; wait for the request to end
    logic [1:0]            tr_low;       // how many consecutive clocks the request has been low
    logic                  tr_v_q;       // the row record is ready and held
    logic signed [DW-1:0]  tr_acc [16];

    logic [IW-1:0]         raddr;

    always_comb begin
        if (wr_en)         raddr = IW'(wr_blk) * IW'(N) + IW'(wr_pos);
        else if (tr_busy)  raddr = IW'(tr_blk_q) * IW'(N) + IW'(tr_i);
        else               raddr = IW'(col_blk) * IW'(N) + IW'(col_pos);
    end

    function automatic [WW-1:0] ins(input [WW-1:0] w, input [3:0] k, input logic signed [DW-1:0] v);
        ins = w;
        ins[int'(k) * DW +: DW] = v;
    endfunction

    always_ff @(posedge clk) begin
        rdata_q <= mem[raddr];
        wr_q    <= wr_en;
        if (wr_en) begin
            wr_addr_q <= IW'(wr_blk) * IW'(N) + IW'(wr_pos);
            wr_img_q  <= wr_img;
            wr_val_q  <= wr_val;
        end
        if (wr_q) mem[wr_addr_q] <= ins(rdata_q, wr_img_q, wr_val_q);
    end

    // ------------------------------------------------------------------ the column read is one clock behind its ask
    always_ff @(posedge clk) begin
        if (clr) col_rd <= 1'b0;
        else     col_rd <= col_en && !tr_en;
    end

    // ------------------------------------------------------------------ the row sweep
    logic tr_req;
    assign tr_req = col_en && tr_en;

    always_ff @(posedge clk) begin
        if (clr) begin
            tr_busy     <= 1'b0;
            tr_i        <= '0;
            tr_img_q    <= '0;
            tr_blk_q    <= '0;
            tr_iss_v    <= 1'b0;
            tr_iss_slot <= '0;
            tr_served   <= 1'b0;
            tr_low      <= '0;
            tr_v_q      <= 1'b0;
            for (int m = 0; m < 16; m++) tr_acc[m] <= '0;
        end else begin
            tr_iss_v <= 1'b0;

            // the word issued last clock has arrived: take this image's field into its slot
            if (tr_iss_v) tr_acc[tr_iss_slot] <= $signed(rdata_q[int'(tr_img_q) * DW +: DW]);
            // the last slot completes the record and holds it
            if (tr_iss_v && (tr_iss_slot == 4'd15)) tr_v_q <= 1'b1;

            // the request is followed by two quiet clocks at most while the encoder waits, so only two
            // consecutive quiet clocks mean the request has ended and the same address may be asked again.
            if (!tr_req && !tr_busy) tr_low <= (tr_low == 2'd2) ? 2'd2 : tr_low + 2'd1;
            else                     tr_low <= '0;
            if (tr_low == 2'd2) tr_served <= 1'b0;

            // A NEW ADDRESS IS A NEW REQUEST even when the previous row was just served. `tr_served` exists to ignore the
            // repeated pulses the encoder makes while it waits for THIS row; a request whose (block, image) differs is
            // the next row, and the encoder does not pause two quiet clocks between two rows of one amax pass (with
            // QU=2 the phase changed and the second bank read the first bank's row; tb_stage_seq dA failed).
            if (tr_req && !tr_busy && (!tr_served || (col_blk != tr_blk_q) || (col_pos[3:0] != tr_img_q))) begin
                tr_busy   <= 1'b1;
                tr_served <= 1'b1;
                tr_blk_q  <= col_blk;
                tr_img_q  <= col_pos[3:0];
                tr_i      <= 4'd0;
                tr_v_q    <= 1'b0;
            end else if (tr_busy) begin
                tr_iss_v    <= 1'b1;
                tr_iss_slot <= tr_i;
                if (tr_i == 4'd15) tr_busy <= 1'b0;
                else               tr_i    <= tr_i + 4'd1;
            end
        end
    end

    // THE ROW RESULT IS A ROW-MODE RESULT ONLY. `tr_v_q` is held until the next row request, so a column-mode read
    // that came after any row-mode encode saw `tr_v_q` still one and took the stale row out of `tr_acc`: the first
    // layer of the next step encoded ZEROS and the second layer repeated one record into all sixteen banks, while
    // the memory held the right values (tb_engine_top, 2026-12-16: the zero step's transposed dZ encode left
    // tr_v_q high and every column read after it answered the stale row). Gated by `tr_en`, the held row belongs to
    // row mode only and column mode is `rdata_q` again.
    always_comb begin
        for (int m = 0; m < 16; m++)
            col_vec[m] = (tr_v_q && tr_en) ? tr_acc[m] : $signed(rdata_q[int'(m) * DW +: DW]);
    end

    assign col_valid = col_rd || (tr_v_q && tr_en);

endmodule
