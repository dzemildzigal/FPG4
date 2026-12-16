// pack_unpack.sv
//
// The weight packing of docs/rtl-plan.md 5.191: EIGHT 64-bit payload beats followed by ONE 64-bit beat carrying the
// eight 8-bit scale codes. The module turns that beat stream back into 72-bit records: 64 payload bits plus the
// matching 8-bit scale code.
//
// The 8+1 group gives 100 % bus use: eight payload beats carry 512 payload bits and the scale beat carries 64
// scale bits, so nine 64-bit beats carry 576 useful bits. The module buffers one group (eight payload words and one
// scale word) in each of two slots, so collection overlaps emission. A full group occupies 9 beats; emission emits
// one record per clock and finishes in 8 clocks, so the input stream never waits when the consumer keeps up.
//
// Fields with the last group shorter than eight: the caller gives the total record count at `start`. The last group
// sends `k` payload beats followed by one scale beat, with k in 1..8. The unused scale bytes in that last beat are
// ignored.
//
// No arithmetic, no multiply, no variable shift. A payload word and a scale byte go into a register and come out as
// one 72-bit record.
`timescale 1ns/1ps

module pack_unpack
  import fpg4_pkg::*;
#(
    parameter int unsigned RECW = 72
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic [31:0]       rec_total,

    input  logic              beat_valid,
    output logic              beat_ready,
    input  logic [63:0]       beat_data,

    output logic              rec_valid,
    input  logic              rec_ready,
    output logic [RECW-1:0]   rec_data,

    output logic              busy,
    output logic              done,
    output logic [31:0]       recs_out,
    output logic [31:0]       beats_in
);

    // Two slots: slot 0 and slot 1. Each holds eight payload words, one scale word, and its record count (1..8).
    logic [63:0] pay0 [0:7];
    logic [63:0] pay1 [0:7];
    logic [63:0] sc0, sc1;
    logic [3:0]  len0, len1;
    logic [1:0]  full_q;

    logic        wslot_q, rslot_q;
    logic [3:0]  em_idx_q;
    logic [3:0]  p_cnt_q;
    logic [3:0]  target_q;
    logic [31:0] left_q;
    logic [31:0] total_q;
    logic [31:0] out_q;
    logic [31:0] beats_q;
    logic        active_q;
    logic        done_q;

    wire [1:0] full_cur = full_q;
    wire wslot_full = wslot_q ? full_cur[1] : full_cur[0];
    wire rslot_full = rslot_q ? full_cur[1] : full_cur[0];
    wire [3:0] rlen = rslot_q ? len1 : len0;
    wire [63:0] rsc_all = rslot_q ? sc1 : sc0;
    wire [7:0] rsc = rsc_all[{em_idx_q[2:0], 3'b000} +: 8];
    wire [63:0] rpay = rslot_q ? pay1[em_idx_q[2:0]] : pay0[em_idx_q[2:0]];

    assign beat_ready = active_q && !wslot_full;
    assign rec_valid  = active_q && rslot_full;
    assign rec_data   = {rsc, rpay};
    assign busy       = active_q;
    assign done       = done_q;
    assign recs_out   = out_q;
    assign beats_in   = beats_q;

    // The current target is computed once at group start and held in target_q: min(8, records not yet committed).
    wire [3:0] rem_hi = (left_q >= 32'd8) ? 4'd8 : left_q[3:0];

    always_ff @(posedge clk) begin
        if (clr) begin
            full_q   <= 2'b00;
            wslot_q  <= 1'b0;
            rslot_q  <= 1'b0;
            em_idx_q <= 4'd0;
            p_cnt_q  <= 4'd0;
            target_q <= 4'd0;
            left_q   <= 32'd0;
            total_q  <= 32'd0;
            out_q    <= 32'd0;
            beats_q  <= 32'd0;
            active_q <= 1'b0;
            done_q   <= 1'b0;
            sc0      <= 64'd0;
            sc1      <= 64'd0;
            len0     <= 4'd0;
            len1     <= 4'd0;
        end else begin
            done_q <= 1'b0;

            if (start && !active_q) begin
                // A zero record count finishes at once and reports done on the next clock.
                if (rec_total == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    full_q   <= 2'b00;
                    wslot_q  <= 1'b0;
                    rslot_q  <= 1'b0;
                    em_idx_q <= 4'd0;
                    p_cnt_q  <= 4'd0;
                    target_q <= (rec_total >= 32'd8) ? 4'd8 : rec_total[3:0];
                    left_q   <= rec_total;
                    total_q  <= rec_total;
                    out_q    <= 32'd0;
                    beats_q  <= 32'd0;
                    active_q <= 1'b1;
                end
            end else if (active_q) begin
                // ---------------------------------------------------------------- input side
                if (beat_valid && beat_ready) begin
                    beats_q <= beats_q + 32'd1;
                    if (p_cnt_q < target_q) begin
                        // Payload beat: one 64-bit payload word.
                        if (wslot_q) begin
                            pay1[p_cnt_q[2:0]] <= beat_data;
                        end else begin
                            pay0[p_cnt_q[2:0]] <= beat_data;
                        end
                        p_cnt_q <= p_cnt_q + 4'd1;
                    end else begin
                        // Scale beat: eight 8-bit scale codes, code k in byte k.
                        if (wslot_q) begin
                            sc1   <= beat_data;
                            len1  <= target_q;
                            full_q[1] <= 1'b1;
                        end else begin
                            sc0   <= beat_data;
                            len0  <= target_q;
                            full_q[0] <= 1'b1;
                        end
                        wslot_q  <= ~wslot_q;
                        p_cnt_q  <= 4'd0;
                        left_q   <= left_q - {28'd0, target_q};
                        target_q <= (left_q - {28'd0, target_q} >= 32'd8)
                                    ? 4'd8 : 4'((left_q - {28'd0, target_q}) & 32'd15);
                    end
                end

                // ---------------------------------------------------------------- output side
                if (rec_valid && rec_ready) begin
                    out_q <= out_q + 32'd1;
                    if (em_idx_q + 4'd1 >= rlen) begin
                        // This slot is empty; the next slot is ready for the next group.
                        if (rslot_q) full_q[1] <= 1'b0;
                        else         full_q[0] <= 1'b0;
                        rslot_q  <= ~rslot_q;
                        em_idx_q <= 4'd0;
                    end else begin
                        em_idx_q <= em_idx_q + 4'd1;
                    end
                end

                // Done when every record has arrived and both slots are empty.
                if ((left_q == 32'd0) && (full_q == 2'b00) && (out_q == total_q)) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end
            end
        end
    end

endmodule
