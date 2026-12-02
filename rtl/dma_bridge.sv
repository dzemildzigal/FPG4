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
    input  logic            s_valid,                    // the byte on s_data may be taken
    input  logic [7:0]      s_data,
    output logic            s_ready,                    // the bridge can take a byte this clock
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

    localparam int unsigned BEATS = BLOCK + 1;          // sixteeen payloads then one scale

    logic [4:0]         cnt;                             // 0 to BEATS, the beat inside the current word
    logic [4*BLOCK-1:0] sh;                              // the payloads packed so far
    scale_t             sc;
    logic [AW-1:0]      addr;
    logic [31:0]        nwords;
    logic               busy;                            // 1 on the clock a word is written
    logic [31:0]        nbytes_q;
    logic [AW-1:0]      wr_addr_q;                       // the address of the block being written
    logic [AW-1:0]      wbase;                           // the tile address of the window being filled
    logic [AW-1:0]      bcnt;                            // blocks completed in the window being filled
    logic [4:0]         win_w_q;
    logic [4:0]         credits_q;

    // A WINDOW THAT IS BEING FILLED ALWAYS FINISHES, because a window only starts when a credit of space is free and a
    // credit is only returned by the consumer. So `credits < win_n` holds for the whole fill and it is the whole rule.
    assign s_ready = ~busy && ((win_n == 5'd0) || (credits_q < win_n));

    // The four events, named once. `blk_done` is the clock the seventeenth byte of a block arrives.
    logic blk_done, take, win_done;
    assign blk_done = (s_valid & s_ready) && (cnt == 5'(BLOCK));
    assign take     = win_start && (credits_q != 3'd0);
    assign win_done = (win_n != 5'd0) && blk_done && ((bcnt + 1'b1) == win_blk);

    // NEXT VALUES, COMPUTED IN ONE PLACE, so each of these signals has exactly one assignment and the ring wrap is
    // visible on one line. `rtl/check_drivers.py` exists because a doubled driver cost a whole bring up.
    logic [AW-1:0] addr_n, wbase_n, bcnt_n, wr_addr_d;
    logic [4:0]    credits_n, win_w_n;
    logic          last_win;
    assign last_win = (win_w_q + 1'b1) == win_n;

    always_comb begin
        addr_n    = addr;
        wbase_n   = wbase;
        bcnt_n    = bcnt;
        credits_n = credits_q - (take ? 5'd1 : 5'd0);
        win_w_n   = win_w_q;
        wr_addr_d = addr;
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
            cnt    <= 5'd0;
            sh     <= '0;
            sc     <= '0;
            nwords <= 32'd0;
            nbytes_q <= 32'd0;
            busy   <= 1'b0;
            // THE RING STARTS AT ITS OWN BASE, and a store load starts where it is told to. Both are one line here
            // because `win_n` decides which flow this bridge is in.
            addr     <= (win_n == 5'd0) ? base_addr : win_base;
            wr_addr_q <= (win_n == 5'd0) ? base_addr : win_base;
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
            busy <= 1'b0;
            if (s_valid & s_ready) begin
                nbytes_q <= nbytes_q + 32'd1;
                if (cnt < 5'(BLOCK)) begin
                    sh  <= {s_data[3:0], sh[4*BLOCK-1:4]};   // the new nibble on top, the oldest at the bottom
                    cnt <= cnt + 5'd1;
                end else begin
                    sc        <= scale_t'(s_data);
                    cnt       <= 5'd0;
                    busy      <= 1'b1;                       // one clock to raise the write
                    wr_addr_q <= addr;                       // THE ADDRESS IS LATCHED, so the ring wrap cannot move it
                    nwords    <= nwords + 32'd1;
                end
            end
        end
    end

    assign wr_en  = busy;
    // The address was latched on the clock the block completed, so the write happens with the register still holding it.
    assign wr_addr = wr_addr_q;
    assign words   = nwords;
    assign nbytes  = nbytes_q;

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            wr_block[i] = payload_t'(sh[4*i +: 4]);
        end
    end
    assign wr_scale = sc;
    assign credits  = credits_q;
    assign win_w    = win_w_q;
    assign win_bcnt = 16'(bcnt);

endmodule
