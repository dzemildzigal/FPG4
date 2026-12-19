// weight_loader3.sv
//
// PARALLEL WEIGHT LOADER, DIRECT TO THE LANE WINDOW (docs/rtl-plan.md 5.191.1, 5.191.3).
//
// Input is the merged 3-beat tuple stream. `pack_unpack3` turns it into up to three 72-bit records per clock (chunk
// pattern 3,3,2 inside every 8-record group). Each record belongs to a fixed lane and a fixed row inside its
// sixteen-record tile:
//
//   LANES >= 16: record row r of output block b goes to lane 16*b + r, at window address {parity, 0, kb}
//   LANES <  16: record row r goes to lane r mod LANES, at address {parity, r/LANES, kb}
//
// A chunk carries at most three consecutive rows, so the rows map to distinct lanes and every lane receives at most
// one record per clock. The records therefore go straight into `weight_window` on the clock they arrive. The old
// tile buffers, their two-to-one output multiplexer and the write-side state machine are gone; all of that was
// 1,152 LUT and 2,304 flip-flops that only copied records that never changed.
//
// The supergroup buffer allocation is unchanged: two window buffers (parity), `buf_release` from the walker, and
// `super_loaded` advances when the last tile of a supergroup has landed.
`timescale 1ns/1ps

module weight_loader3
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,
    parameter int unsigned AW    = 9
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic [31:0]       n_tiles,
    input  logic [7:0]        kb_count,
    input  logic              buf_release,

    input  logic              beat_valid,
    output logic              beat_ready,
    input  logic [63:0]       beat_data[3],

    output logic              wr_en[LANES],
    output logic [AW-1:0]     wr_addr[LANES],
    output logic [71:0]       wr_data[LANES],

    output logic              busy,
    output logic              done,
    output logic [31:0]       recs_written,
    output logic [31:0]       tiles_done,
    output logic [31:0]       beats_in,
    output logic [31:0]       super_loaded,
    output logic              buf_free0,
    output logic              buf_free1
);

    localparam int unsigned QW   = (LANES < 16) ? $clog2(16 / LANES) : 1;
    localparam int unsigned KBW  = AW - 1 - QW;
    localparam int unsigned BMAX = (LANES > 16) ? (LANES / 16) : 1;
    localparam int unsigned QN   = (LANES < 16) ? (16 / LANES) : 1;

    function automatic int row_chunk(input int r);
        if      (r < 3)  row_chunk = 0;
        else if (r < 6)  row_chunk = 1;
        else if (r < 8)  row_chunk = 2;
        else if (r < 11) row_chunk = 3;
        else if (r < 14) row_chunk = 4;
        else             row_chunk = 5;
    endfunction

    function automatic int row_slot(input int r);
        if      (r < 3)  row_slot = r;
        else if (r < 6)  row_slot = r - 3;
        else if (r < 8)  row_slot = r - 6;
        else if (r < 11) row_slot = r - 8;
        else if (r < 14) row_slot = r - 11;
        else             row_slot = r - 14;
    endfunction

    // Pack stage
    logic        rec_valid, rec_ready;
    logic [1:0]  rec_cnt;
    logic [71:0] rec_data[3];
    logic        pu_busy, pu_done;
    logic [31:0] pu_beats;

    pack_unpack3 u_pu (
        .clk(clk), .clr(clr), .start(start), .rec_total({n_tiles[27:0], 4'b0000}),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_count(rec_cnt), .rec_data(rec_data),
        .busy(pu_busy), .done(pu_done), .recs_out(), .beats_in(pu_beats));

    logic        active_q, done_q;
    logic [31:0] tiles_left_q, rec_q, tiles_recv_q, tiles_wr_q;
    logic [2:0]  chunk_q;
    logic [7:0]  kb_in_q, kbc_q;
    logic [1:0]  b_in_q;
    logic        par_in_q;
    logic        free0_q, free1_q, rel_parity_q;
    logic [15:0] super_q;

    wire at_sg_start = (chunk_q == 3'd0) && (kb_in_q == 8'd0) && (b_in_q == 2'd0);
    wire buf_ok = par_in_q ? free1_q : free0_q;
    wire rec_fire = active_q && rec_valid && rec_ready;
    assign rec_ready = active_q && !(at_sg_start && !buf_ok);

    assign busy         = active_q;
    assign done         = done_q;
    assign recs_written = rec_q;
    assign tiles_done   = tiles_wr_q;
    assign beats_in     = pu_beats;
    assign super_loaded = {16'd0, super_q};
    assign buf_free0    = free0_q;
    assign buf_free1    = free1_q;

    // DIRECT LANE ROUTING.
    // SHARED DECODERS. A per-lane constant compare on `chunk_q` and `b_in_q` built a compare tree per lane; the
    // decode is the same for every lane and costs one small shared vector.
    logic [5:0] chunk_dec;
    logic [3:0] b_dec;
    always_comb begin
        for (int c = 0; c < 6; c++) chunk_dec[c] = (chunk_q == 3'(c));
        for (int b = 0; b < 4; b++) b_dec[b]     = (b_in_q  == 2'(b));
    end
    wire [AW-1:0] wr_addr_wide = AW'({par_in_q, QW'(1'b0), KBW'(kb_in_q)});

    generate
        if (LANES >= 16) begin : g_wide
            for (genvar k = 0; k < LANES; k++) begin : g_lane
                localparam int R  = k % 16;
                localparam int CH = row_chunk(R);
                localparam int SL = row_slot(R);
                assign wr_data[k] = rec_data[SL];
                assign wr_addr[k] = wr_addr_wide;
                assign wr_en[k]   = rec_fire && chunk_dec[CH] && b_dec[k / 16];
            end
        end else begin : g_narrow
            for (genvar k = 0; k < LANES; k++) begin : g_lane
                always_comb begin
                    wr_data[k] = 72'd0;
                    wr_addr[k] = AW'({par_in_q, QW'(0), KBW'(kb_in_q)});
                    wr_en[k]   = 1'b0;
                    for (int q = 0; q < QN; q++) begin
                        if (chunk_q == 3'(row_chunk(q * LANES + k))) begin
                            wr_data[k] = rec_data[row_slot(q * LANES + k)];
                            wr_addr[k] = AW'({par_in_q, QW'(q), KBW'(kb_in_q)});
                            wr_en[k]   = rec_fire;
                        end
                    end
                end
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clr) begin
            active_q     <= 1'b0;
            done_q       <= 1'b0;
            tiles_left_q <= 32'd0;
            rec_q        <= 32'd0;
            tiles_recv_q <= 32'd0;
            tiles_wr_q   <= 32'd0;
            chunk_q      <= 3'd0;
            kb_in_q      <= 8'd0;
            kbc_q        <= 8'd0;
            b_in_q       <= 2'd0;
            par_in_q     <= 1'b0;
            free0_q      <= 1'b0;
            free1_q      <= 1'b0;
            rel_parity_q <= 1'b0;
            super_q      <= 16'd0;
        end else begin
            done_q <= 1'b0;
            if (start && !active_q) begin
                tiles_left_q <= n_tiles;
                rec_q        <= 32'd0;
                tiles_recv_q <= 32'd0;
                tiles_wr_q   <= 32'd0;
                chunk_q      <= 3'd0;
                kb_in_q      <= 8'd0;
                kbc_q        <= kb_count;
                b_in_q       <= 2'd0;
                par_in_q     <= 1'b0;
                free0_q      <= 1'b1;
                free1_q      <= 1'b1;
                rel_parity_q <= 1'b0;
                super_q      <= 16'd0;
                if (n_tiles == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    active_q <= 1'b1;
                end
            end else if (active_q) begin
                if (buf_release) begin
                    if (rel_parity_q) free1_q <= 1'b1;
                    else              free0_q <= 1'b1;
                    rel_parity_q <= ~rel_parity_q;
                end

                if (rec_fire) begin
                    if (at_sg_start) begin
                        if (par_in_q) free1_q <= 1'b0;
                        else          free0_q <= 1'b0;
                    end
                    rec_q <= rec_q + 32'(rec_cnt);
                    if (chunk_q == 3'd5) begin
                        chunk_q      <= 3'd0;
                        tiles_recv_q <= tiles_recv_q + 32'd1;
                        tiles_wr_q   <= tiles_wr_q + 32'd1;
                        if ((kb_in_q + 8'd1) < kbc_q) begin
                            kb_in_q <= kb_in_q + 8'd1;
                        end else begin
                            kb_in_q <= 8'd0;
                            if ((int'(b_in_q) + 1) < int'(BMAX)) begin
                                b_in_q <= b_in_q + 2'd1;
                            end else begin
                                b_in_q   <= 2'd0;
                                par_in_q <= ~par_in_q;
                                super_q  <= super_q + 16'd1;
                            end
                        end
                        if (tiles_left_q == 32'd1) begin
                            tiles_left_q <= 32'd0;
                            active_q     <= 1'b0;
                            done_q       <= 1'b1;
                        end else begin
                            tiles_left_q <= tiles_left_q - 32'd1;
                        end
                    end else begin
                        chunk_q <= chunk_q + 3'd1;
                    end
                end
            end
        end
    end

endmodule
