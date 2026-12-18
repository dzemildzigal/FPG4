// pack_unpack3.sv
//
// PARALLEL UNPACKER FOR THE 3-PORT WEIGHT STREAM (docs/rtl-plan.md 5.191.5a).
//
// Input is ONE TUPLE PER CLOCK: three 64-bit beats, one from each HP read port. The compiler places group g's nine
// beats as three chunks of three beats, one chunk in each port substream:
//   tuple 0: p0=payload0, p1=payload3, p2=payload6
//   tuple 1: p0=payload1, p1=payload4, p2=payload7
//   tuple 2: p0=payload2, p1=payload5, p2=scale
// Three tuples assemble one 8-record group. Output emits up to THREE 72-bit records per clock:
//   chunk 0: records 0,1,2   chunk 1: records 3,4,5   chunk 2: records 6,7 (count 2)
// The two slot buffers let collection of one group overlap emission of the previous one, so the block sustains
// 3 records per clock and 3 beats per clock (192 bits per clock) without a bubble. `rec_total` is always a multiple
// of 8 because DDR holds whole 16-record tiles; the tail-group path of the single-port `pack_unpack` is not needed.
`timescale 1ns/1ps

module pack_unpack3
  import fpg4_pkg::*;
#(
    parameter int unsigned PORTS = 3
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic [31:0]       rec_total,

    input  logic              beat_valid,
    output logic              beat_ready,
    input  logic [63:0]       beat_data[PORTS],

    output logic              rec_valid,
    input  logic              rec_ready,
    output logic [1:0]        rec_count,
    output logic [71:0]       rec_data[3],

    output logic              busy,
    output logic              done,
    output logic [31:0]       recs_out,
    output logic [31:0]       beats_in
);

    logic [63:0] pay0[0:7];
    logic [63:0] pay1[0:7];
    logic [63:0] sc0, sc1;
    logic [1:0]  full_q;
    logic        wslot_q, rslot_q;
    logic [1:0]  p_cnt_q;      // 0..2 within a group
    logic [1:0]  em_q;         // 0..2 emission chunk
    logic [31:0] groups_left_q;
    logic [31:0] total_q, out_q, beats_q;
    logic        active_q, done_q;

    localparam int unsigned BPR = 3; // tuples per 8-record group

    wire wslot_full = wslot_q ? full_q[1] : full_q[0];
    wire rslot_full = rslot_q ? full_q[1] : full_q[0];

    assign beat_ready = active_q && !wslot_full && (groups_left_q != 32'd0);
    assign rec_valid  = active_q && rslot_full;
    assign busy       = active_q;
    assign done       = done_q;
    assign recs_out   = out_q;
    assign beats_in   = beats_q;

    // Emission chunk: 3, 3, 2 records. Each case names the eight record registers
    // directly; a dynamic 3*em_q+j index built six 8:1 muxes and cost 774 LUT.
    always_comb begin
        rec_count = (em_q == 2'd2) ? 2'd2 : 2'd3;
        rec_data[0] = 72'd0;
        rec_data[1] = 72'd0;
        rec_data[2] = 72'd0;
        case ({rslot_q, em_q})
            3'b0_00: begin
                rec_data[0] = {sc0[7:0],   pay0[0]};
                rec_data[1] = {sc0[15:8],  pay0[1]};
                rec_data[2] = {sc0[23:16], pay0[2]};
            end
            3'b0_01: begin
                rec_data[0] = {sc0[31:24], pay0[3]};
                rec_data[1] = {sc0[39:32], pay0[4]};
                rec_data[2] = {sc0[47:40], pay0[5]};
            end
            3'b0_10: begin
                rec_data[0] = {sc0[55:48], pay0[6]};
                rec_data[1] = {sc0[63:56], pay0[7]};
            end
            3'b1_00: begin
                rec_data[0] = {sc1[7:0],   pay1[0]};
                rec_data[1] = {sc1[15:8],  pay1[1]};
                rec_data[2] = {sc1[23:16], pay1[2]};
            end
            3'b1_01: begin
                rec_data[0] = {sc1[31:24], pay1[3]};
                rec_data[1] = {sc1[39:32], pay1[4]};
                rec_data[2] = {sc1[47:40], pay1[5]};
            end
            default: begin
                rec_data[0] = {sc1[55:48], pay1[6]};
                rec_data[1] = {sc1[63:56], pay1[7]};
            end
        endcase
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            full_q        <= 2'b00;
            wslot_q       <= 1'b0;
            rslot_q       <= 1'b0;
            p_cnt_q       <= 2'd0;
            em_q          <= 2'd0;
            groups_left_q <= 32'd0;
            total_q       <= 32'd0;
            out_q         <= 32'd0;
            beats_q       <= 32'd0;
            active_q      <= 1'b0;
            done_q        <= 1'b0;
            sc0           <= 64'd0;
            sc1           <= 64'd0;
        end else begin
            done_q <= 1'b0;
            if (start && !active_q) begin
                if (rec_total == 32'd0 || rec_total[2:0] != 3'd0) begin
                    if (rec_total == 32'd0) begin
                        active_q <= 1'b0;
                        done_q   <= 1'b1;
                    end else begin
                        active_q <= 1'b0;
                        done_q   <= 1'b1;
                    end
                end else begin
                    full_q        <= 2'b00;
                    wslot_q       <= 1'b0;
                    rslot_q       <= 1'b0;
                    p_cnt_q       <= 2'd0;
                    em_q          <= 2'd0;
                    groups_left_q <= rec_total >> 3;
                    total_q       <= rec_total;
                    out_q         <= 32'd0;
                    beats_q       <= 32'd0;
                    active_q      <= 1'b1;
                end
            end else if (active_q) begin
                // ---------------- input side: one 3-beat tuple per clock
                if (beat_valid && beat_ready) begin
                    beats_q <= beats_q + 32'd3;
                    if (!wslot_q) begin
                        case (p_cnt_q)
                            2'd0: begin pay0[0] <= beat_data[0]; pay0[3] <= beat_data[1]; pay0[6] <= beat_data[2]; end
                            2'd1: begin pay0[1] <= beat_data[0]; pay0[4] <= beat_data[1]; pay0[7] <= beat_data[2]; end
                            default: begin pay0[2] <= beat_data[0]; pay0[5] <= beat_data[1]; sc0 <= beat_data[2]; end
                        endcase
                    end else begin
                        case (p_cnt_q)
                            2'd0: begin pay1[0] <= beat_data[0]; pay1[3] <= beat_data[1]; pay1[6] <= beat_data[2]; end
                            2'd1: begin pay1[1] <= beat_data[0]; pay1[4] <= beat_data[1]; pay1[7] <= beat_data[2]; end
                            default: begin pay1[2] <= beat_data[0]; pay1[5] <= beat_data[1]; sc1 <= beat_data[2]; end
                        endcase
                    end
                    if (p_cnt_q == 2'd2) begin
                        p_cnt_q <= 2'd0;
                        if (wslot_q) full_q[1] <= 1'b1; else full_q[0] <= 1'b1;
                        wslot_q <= ~wslot_q;
                        groups_left_q <= groups_left_q - 32'd1;
                    end else begin
                        p_cnt_q <= p_cnt_q + 2'd1;
                    end
                end
                // ---------------- output side: up to three records per clock
                if (rec_valid && rec_ready) begin
                    out_q <= out_q + 32'(rec_count);
                    if (em_q == 2'd2) begin
                        if (rslot_q) full_q[1] <= 1'b0; else full_q[0] <= 1'b0;
                        rslot_q <= ~rslot_q;
                        em_q    <= 2'd0;
                    end else begin
                        em_q <= em_q + 2'd1;
                    end
                end
                // All groups have arrived and both slots are empty, so every record has left.
                // out_q and total_q stay for the bench outputs, but they are not in the done path.
                if ((groups_left_q == 32'd0) && (full_q == 2'b00)) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end
            end
        end
    end

endmodule
