// dma_bridge.sv
//
// One building block: it takes a stream of bytes from DDR and turns every seventeen of them into one tile word,
// which it hands to `tile_mem` address after address.
//
// WHERE IT SITS. Memory streams from DDR (ADR-041). A weight tile is a run of blocks, one block after another,
// and each block is sixteen payload bytes and one scale byte. The bridge counts the bytes, packs the sixteen four
// bit codes into one sixty four bit word, and writes that word to the tile.
//
// THE PROTOCOL, exactly. It is an AXI-Stream slave and nothing else: `s_valid` says the byte on `s_data` may be
// taken, `s_ready` says the bridge can take it. A beat is consumed on a rising edge where both are high, which is
// the standard handshake and needs no other rule. `s_ready` is low while a word is being written, which is one
// clock every seventeen beats.
//
//     beats 0 to 15    the sixteen payload codes, code zero first, four bits each in the low nibble of the byte
//     beat 16          the scale code of the block
//
// THE PACKING. Each accepted nibble enters at the top of the shift register and the register shifts right by four,
// so after sixteen beats the first nibble has arrived at the bottom. That puts code i at bits 4i+3 down to 4i,
// which is the layout `tile_mem` reads. One shift and one insert, no address arithmetic.
//
// WHAT IT IS NOT. It has no read path out of the fabric yet: the accumulators leave through their own port, which
// is the next block. It does not check the address it produces against DEPTH: the tile size is a descriptor field
// and the caller owns it, so a wrong length is a wrong descriptor and not a fault this block can see.
//
// THE RING. One image is a run of blocks, and a stream of images is a run of runs. When `win_n` is not zero the
// bridge fills a ring of `win_n` windows of `win_blk` blocks each, starting at `win_base`. It fills window zero, then
// window one, and it stops taking bytes when all the windows hold a complete image and nobody has taken one. That
// stop is the flow control on the stream: the DMA holds the rest of the transfer, nothing is lost, and no window is
// ever overwritten while it is still needed. `win_start` says the consumer has taken the oldest window, so one window
// of space returns. `credits` is how many complete windows are waiting.
//
// `win_n` equal to zero turns the ring off and the bridge behaves exactly as before: an address that runs upward from
// `base_addr`. That is how a store load still works, and the gate on the old behaviour still passes.
//
// COST: about one flip flop per byte of the tile word, a five bit counter, and a small shift register. See
// docs/rtl-plan.md section 5.12.
`timescale 1ns/1ps

module dma_bridge
  import fpg4_pkg::*;
#(
    parameter int unsigned AW = 9                       // the address width of the tile it writes
)(
    input  logic            clk,
    input  logic            clr,                        // 1 returns the counter to the base address
    input  logic [AW-1:0]   base_addr,                  // the tile address of the first block written
    // ONE BLOCK PER CLOCK, NOT ONE BYTE. The byte at a time form limited the whole machine to a hundred million bytes a
    // second and the engine waited three quarters of its time for it. `axis_block_asm` now hands over a whole block, one
    // scale code and sixteen payload codes, so this bridge counts blocks and nothing else.
    input  logic            s_valid,                    // a whole block is presented
    input  payload_t         s_block[BLOCK],
    input  scale_t           s_scale,
    output logic            s_ready,                    // the bridge can take a block this clock
    output logic            wr_en,                      // 1 writes one tile word this clock
    output logic [AW-1:0]   wr_addr,
    output payload_t         wr_block[BLOCK],
    output scale_t           wr_scale,
    output logic [31:0]     words,                     // how many tile words have been written since clr
    output logic [31:0]     nbytes,                     // how many bytes this block took, counted inside it

    // the ring. `win_n` zero disables it
    input  logic [AW-1:0]   win_base,                   // the tile address of window zero
    input  logic [AW-1:0]   win_blk,                    // blocks in one window
    input  logic [4:0]      win_n,                      // windows in the ring, up to 31
    input  logic            win_start,                  // the consumer took the oldest complete window
    output logic [4:0]      credits,                    // complete windows waiting to be taken
    output logic [4:0]      win_w,                      // the window being filled
    output logic [15:0]     win_bcnt                    // blocks completed in it, for the register file
);

    // A BLOCK IS SEVENTEEN BYTES OF THE STREAM AND IT ARRIVES WHOLE, so there is no byte counter, no shift register and
    // no scale latch any more. Two of the three faults that cost a bring up in this file were in that byte machinery.
    localparam int unsigned BBB = BLOCK + 1;              // seventeen bytes per block, for the byte count only

    logic [AW-1:0]      addr;
    logic [31:0]        nwords;
    logic [31:0]        nbytes_q;
    logic [AW-1:0]      wbase;                           // the tile address of the window being filled
    logic [AW-1:0]      bcnt;                            // blocks completed in the window being filled
    logic [4:0]         win_w_q;
    logic [4:0]         credits_q;

    // A WINDOW THAT IS BEING FILLED ALWAYS FINISHES, because a window only starts when a credit of space is free and a
    // credit is only returned by the consumer. So `credits < win_n` holds for the whole fill and it is the whole rule.
    assign s_ready = ((win_n == 5'd0) || (credits_q < win_n));

    // The four events, named once. `blk_done` is the clock a whole block is taken.
    logic blk_done, take, win_done;
    assign blk_done = s_valid & s_ready;
    assign take     = win_start && (credits_q != 3'd0);
    assign win_done = (win_n != 5'd0) && blk_done && ((bcnt + 1'b1) == win_blk);

    // NEXT VALUES, COMPUTED IN ONE PLACE, so each of these signals has exactly one assignment and the ring wrap is
    // visible on one line. `rtl/check_drivers.py` exists because a doubled driver cost a whole bring up.
    logic [AW-1:0] addr_n, wbase_n, bcnt_n;
    logic [4:0]    credits_n, win_w_n;
    logic          last_win;
    assign last_win = (win_w_q + 1'b1) == win_n;

    always_comb begin
        addr_n    = addr;
        wbase_n   = wbase;
        bcnt_n    = bcnt;
        credits_n = credits_q - (take ? 5'd1 : 5'd0);
        win_w_n   = win_w_q;
        if (blk_done) begin
            if (win_done) begin
                credits_n = credits_n + 5'd1;
                bcnt_n    = '0;
                win_w_n   = last_win ? 5'd0 : (win_w_q + 5'd1);
                wbase_n   = last_win ? win_base : (wbase + win_blk);
                addr_n    = wbase_n;
            end else begin
                bcnt_n = bcnt + 1'b1;
                addr_n = addr + 1'b1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            nwords <= 32'd0;
            nbytes_q <= 32'd0;
            // THE RING STARTS AT ITS OWN BASE, and a store load starts where it is told to. Both are one line here
            // because `win_n` decides which flow this bridge is in.
            addr     <= (win_n == 5'd0) ? base_addr : win_base;
            wbase    <= win_base;
            bcnt     <= '0;
            win_w_q  <= 5'd0;
            credits_q <= 5'd0;
        end else begin
            credits_q <= credits_n;
            wbase     <= wbase_n;
            bcnt      <= bcnt_n;
            win_w_q   <= win_w_n;
            addr      <= addr_n;
            if (blk_done) begin
                nbytes_q <= nbytes_q + 32'(BBB);
                nwords   <= nwords + 32'd1;
            end
        end
    end

    // THE WRITE IS THE BLOCK BEING TAKEN, ON THE SAME CLOCK. `addr` is the address before the ring can move it, and the
    // tile memory registers the write, so no latch is needed on this side any more.
    assign wr_en   = blk_done;
    assign wr_addr = addr;
    assign words   = nwords;
    assign nbytes  = nbytes_q;

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            wr_block[i] = s_block[i];
        end
    end
    assign wr_scale = s_scale;
    assign credits  = credits_q;
    assign win_w    = win_w_q;
    assign win_bcnt = 16'(bcnt);

endmodule
