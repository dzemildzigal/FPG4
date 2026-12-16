`timescale 1ns/1ps

// tile_stream_in: one tile arrives as an AXI-Stream of bytes and leaves as the store's write port.
//
// WHY THIS BLOCK EXISTS. The chip must not hold a model in its own memories. Weights and activations live in DDR and
// stream through the fabric one tile at a time. The inference path already does this (`axis_block_asm` -> 17-byte
// block -> `dma_bridge`); the training store wants TILE_BANK16's shape instead.
//
// THE STREAM FORMAT, one tile, one byte per clock into the record:
//   16 bank records of 10 bytes:
//       bytes 0..7   sixteen payload codes, position i in nibble i (low nibble first)
//       bytes 8..9   sixteen mask bits, position i in bit i (little endian)
//   then 1 byte: the tile's scale code.   Total 161 bytes.
//   AXI beat = 8 bytes; `tkeep` marks valid bytes on the final beat.
//
// THE WRITE SHAPE matches `tile_bank16`: one bank record per clock (`wr_en`), one scale write per tile (`sc_en`).

module tile_stream_in
  import fpg4_pkg::*;
  #(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned TAW   = 9
)(
    input  logic                     clk,
    input  logic                     clr,

    input  logic [63:0]              s_axis_tdata,
    input  logic                     s_axis_tvalid,
    output logic                     s_axis_tready,
    input  logic                     s_axis_tlast,
    input  logic [7:0]               s_axis_tkeep,

    // the store's write port
    output logic                     wr_en,
    output logic [TAW-1:0]           wr_tile,
    output logic [3:0]               wr_bank,
    output payload_t                 wr_block[BLOCK],
    output logic [BLOCK-1:0]         wr_msk,
    output logic                     sc_en,
    output logic [TAW-1:0]           sc_tile,
    output logic [3:0]               sc_bank,
    output scale_t                   sc_code,

    output logic [31:0]              tiles_done,
    output logic                     busy
);

    logic [63:0]    bb;       // beat buffer, next byte in bb[7:0]
    logic [3:0]     bn;       // valid bytes left in the buffer
    logic           bv;       // buffer holds bytes

    logic [7:0]     rec [10]; // the 10-byte record being assembled
    logic [3:0]     rp;       // 0..9, next byte slot of the record
    logic [3:0]     bank_q;   // 0..15, next bank of the tile
    logic           sc_next;  // the next byte is the tile's scale
    logic [TAW-1:0] tile_q;
    logic [31:0]    cnt_q;

    logic [7:0]     b8;
    assign b8            = bb[7:0];
    assign s_axis_tready = !bv;
    assign tiles_done    = cnt_q;
    assign busy          = bv || (rp != 4'd0) || sc_next;

    always_ff @(posedge clk) begin
        wr_en <= 1'b0;
        sc_en <= 1'b0;
        if (clr) begin
            bb      <= '0;
            bn      <= '0;
            bv      <= 1'b0;
            rp      <= 4'd0;
            bank_q  <= 4'd0;
            sc_next <= 1'b0;
            tile_q  <= '0;
            cnt_q   <= '0;
            for (int i = 0; i < 10; i++) rec[i] <= '0;
        end else begin
            // ---- accept a beat when the buffer is empty
            if (!bv && s_axis_tvalid && (|s_axis_tkeep)) begin
                bb <= s_axis_tdata;
                bn <= 4'($countones(s_axis_tkeep));
                bv <= 1'b1;
            end

            // ---- consume one byte per clock
            if (bv) begin
                bb <= {8'd0, bb[63:8]};
                bn <= bn - 4'd1;
                if (bn == 4'd1) bv <= 1'b0;

                if (sc_next) begin
                    // the tile's scale code
                    sc_en   <= 1'b1;
                    sc_tile <= tile_q;
                    sc_bank <= 4'd0;
                    sc_code <= scale_t'(b8);
                    sc_next <= 1'b0;
                    tile_q  <= tile_q + TAW'(1);
                    cnt_q   <= cnt_q + 32'd1;
                end else if (rp == 4'd9) begin
                    // the tenth byte of a record: emit the bank write
                    wr_en   <= 1'b1;
                    wr_tile <= tile_q;
                    wr_bank <= bank_q;
                    for (int i = 0; i < 8; i++) begin
                        wr_block[i*2]     <= payload_t'(rec[i][3:0]);
                        wr_block[i*2 + 1] <= payload_t'(rec[i][7:4]);
                    end
                    wr_msk  <= BLOCK'({b8, rec[8]});
                    rp      <= 4'd0;
                    if (bank_q == 4'd15) begin
                        bank_q  <= 4'd0;
                        sc_next <= 1'b1;
                    end else begin
                        bank_q <= bank_q + 4'd1;
                    end
                end else begin
                    rec[rp] <= b8;
                    rp      <= rp + 4'd1;
                end
            end
        end
    end

endmodule
