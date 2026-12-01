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
    output logic [31:0]     nbytes                      // how many bytes this block took, counted inside it
);

    localparam int unsigned BEATS = BLOCK + 1;          // sixteeen payloads then one scale

    logic [4:0]         cnt;                             // 0 to BEATS, the beat inside the current word
    logic [4*BLOCK-1:0] sh;                              // the payloads packed so far
    scale_t             sc;
    logic [AW-1:0]      addr;
    logic [31:0]        nwords;
    logic               busy;                            // 1 on the clock a word is written
    logic [31:0]        nbytes_q;

    assign s_ready = ~busy;

    always_ff @(posedge clk) begin
        if (clr) begin
            cnt    <= 5'd0;
            sh     <= '0;
            sc     <= '0;
            addr   <= base_addr;
            nwords <= 32'd0;
            nbytes_q <= 32'd0;
            busy   <= 1'b0;
        end else begin
            busy <= 1'b0;
            if (s_valid & s_ready) begin
                nbytes_q <= nbytes_q + 32'd1;
                if (cnt < 5'(BLOCK)) begin
                    sh  <= {s_data[3:0], sh[4*BLOCK-1:4]};   // the new nibble on top, the oldest at the bottom
                    cnt <= cnt + 5'd1;
                end else begin
                    sc   <= scale_t'(s_data);
                    cnt  <= 5'd0;
                    busy <= 1'b1;                            // one clock to raise the write
                    addr <= addr + 1'b1;
                    nwords <= nwords + 32'd1;
                end
            end
        end
    end

    assign wr_en  = busy;
    // The address is the one of the block just completed, so the write happens with the register still holding it.
    assign wr_addr = addr - 1'b1;
    assign words   = nwords;
    assign nbytes  = nbytes_q;

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            wr_block[i] = payload_t'(sh[4*i +: 4]);
        end
    end
    assign wr_scale = sc;

endmodule
