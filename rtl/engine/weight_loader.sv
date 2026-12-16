// weight_loader.sv
//
// The packed weight stream becomes records in the lane-private weight window (docs/rtl-plan.md 5.191.1).
//
// Input: 64-bit beats in the 8 payload + 1 scale format from `pack_unpack`.
// Output: one 72-bit record written per clock to the lane bank that owns it.
//
// DDR holds the layer in tile-major order. One tile is 16 records: the 16 output rows of one 16x16 weight tile.
// Tiles run by output supergroup (16 output columns) first, then reduction block `kb`, so the loader counts `kb`
// up to `kb_count` and then advances the output block and toggles the two-buffer parity. A record's place in the
// window is:
//     lane  = row mod LANES
//     q     = row / LANES            (the group inside the 16-output supergroup)
//     addr  = {parity, q, kb}
// The window itself is `weight_window`; this block owns the counters and routing only.
`timescale 1ns/1ps

module weight_loader
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,
    parameter int unsigned AW    = 9,
    parameter int unsigned CAP   = 512
)(
    input  logic              clk,
    input  logic              clr,

    input  logic              start,
    input  logic [31:0]       n_tiles,     // tiles in the layer: out_blocks * kb_count
    input  logic [7:0]        kb_count,    // reduction blocks per output supergroup
    input  logic              buf_release, // one pulse: the walker finished one supergroup buffer

    input  logic              beat_valid,
    output logic              beat_ready,
    input  logic [63:0]       beat_data,

    // to weight_window: one write port per lane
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

    localparam int unsigned LSH = $clog2(LANES);
    localparam int unsigned QW  = (LANES < 16) ? $clog2(16 / LANES) : 1;
    localparam int unsigned KBW = AW - 1 - QW;

    logic        active_q, done_q;
    logic [31:0] total_q, rec_q, tiles_q, beats_q, super_q;
    logic        free0_q, free1_q, rel_parity_q;
    logic [4:0]  row_q;          // 0..15 inside the tile
    logic [7:0]  kb_q;
    logic [7:0]  kbc_q;
    logic        parity_q;
    logic [31:0] tile_q;
    logic [31:0] nt_q;

    logic        rec_valid;
    logic        rec_ready;
    logic [71:0] rec_data;
    logic        pu_busy, pu_done;

    pack_unpack u_pu (
        .clk(clk), .clr(clr), .start(start), .rec_total({n_tiles[27:0], 4'b0000}),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_data(rec_data),
        .busy(pu_busy), .done(pu_done), .recs_out(), .beats_in());

    // Record routing.
    wire [4:0] lane_c = row_q & 5'(LANES - 1);
    wire [4:0] q_c    = row_q >> LSH;
    logic [AW-1:0] addr_c;
    always_comb begin
        addr_c = {parity_q, QW'(q_c), KBW'(kb_q)};
    end

    wire want_alloc = (row_q == 5'd0) && (kb_q == 8'd0);
    wire buf_ok = parity_q ? free1_q : free0_q;
    assign rec_ready = active_q && !(want_alloc && !buf_ok);
    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            wr_en[k]   = 1'b0;
            wr_addr[k] = '0;
            wr_data[k] = '0;
        end
        if (active_q && rec_valid) begin
            wr_en[lane_c]   = 1'b1;
            wr_addr[lane_c] = addr_c;
            wr_data[lane_c] = rec_data;
        end
    end

    assign busy         = active_q;
    assign done         = done_q;
    assign recs_written = rec_q;
    assign tiles_done  = tiles_q;
    assign beats_in     = beats_q;
    assign super_loaded = super_q;
    assign buf_free0    = free0_q;
    assign buf_free1    = free1_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            active_q <= 1'b0;
            done_q   <= 1'b0;
            total_q  <= 32'd0;
            rec_q    <= 32'd0;
            tiles_q  <= 32'd0;
            beats_q  <= 32'd0;
            row_q    <= 5'd0;
            kb_q     <= 8'd0;
            kbc_q    <= 8'd0;
            parity_q <= 1'b0;
            tile_q   <= 32'd0;
            nt_q     <= 32'd0;
            super_q  <= 32'd0;
            free0_q  <= 1'b0;
            free1_q  <= 1'b0;
            rel_parity_q <= 1'b0;
        end else begin
            done_q <= 1'b0;
            if (start && !active_q) begin
                nt_q     <= n_tiles;
                kbc_q    <= kb_count;
                total_q  <= {n_tiles[27:0], 4'b0000};
                rec_q    <= 32'd0;
                tiles_q  <= 32'd0;
                beats_q  <= 32'd0;
                row_q    <= 5'd0;
                kb_q     <= 8'd0;
                parity_q <= 1'b0;
                tile_q   <= 32'd0;
                super_q  <= 32'd0;
                free0_q  <= 1'b1;
                free1_q  <= 1'b1;
                rel_parity_q <= 1'b0;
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
                if (rec_valid && rec_ready) begin
                    if (want_alloc) begin
                        if (parity_q) free1_q <= 1'b0;
                        else          free0_q <= 1'b0;
                    end
                    rec_q <= rec_q + 32'd1;
                    if (rec_q + 32'd1 == total_q) begin
                        // The last record lands on this clock.
                        active_q <= 1'b0;
                        done_q   <= 1'b1;
                    end
                    if (row_q == 5'd15) begin
                        row_q   <= 5'd0;
                        tiles_q <= tiles_q + 32'd1;
                        if ((kb_q + 8'd1) >= kbc_q) begin
                            kb_q     <= 8'd0;
                            parity_q <= ~parity_q;
                            super_q  <= super_q + 32'd1;
                        end else begin
                            kb_q <= kb_q + 8'd1;
                        end
                    end else begin
                        row_q <= row_q + 5'd1;
                    end
                end
            end
        end
    end

endmodule
