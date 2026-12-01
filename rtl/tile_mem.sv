// tile_mem.sv
//
// One building block: the memory that holds one tile of the weight store or of an activation tile, and reads out
// one block of sixteen payloads with its scale code in a single clock.
//
// WHERE IT SITS. The lane takes one block of sixteen payloads of A and the block scale of that block, every
// clock. Something has to hold those blocks and hand them over, and that is this. The word is seventy two bits
// wide: sixty four bits of payload code, four bits each, and the eight bit scale code on top:
//
//     bit 71 down to 64   the scale code of the block
//     bit 63 down to 0    sixteen payload codes, code i at bits 4i+3 down to 4i
//
// One word is one block, and the address is the block index along the reduction axis. That is the order the lane
// consumes, so the sequencer only has to count addresses.
//
// WHY IT BELONGS IN A BLOCK RAM. The write and the read are both registered, the read has no bypass, and the
// array has no reset. Those three rules are what Vivado needs to put this in a block RAM instead of seven hundred
// LUT6 of registers. A synchronous reset on the array would force the LUT form, so this block has no `clr`: the
// caller never reads an address it has not written.
//
// COST: one block RAM and no LUT6 for the array. The packing of the write word and the unpacking of the read
// block are wire, not logic. See docs/rtl-plan.md section 5.12.
`timescale 1ns/1ps

module tile_mem
  import fpg4_pkg::*;
#(
    parameter int unsigned DEPTH = 512,                 // how many blocks the tile holds
    parameter int unsigned AW    = 9                    // the address width, log2 of DEPTH rounded up
)(
    input  logic            clk,
    input  logic            wr_en,                      // 1 writes the block and its scale on this clock
    input  logic [AW-1:0]   wr_addr,
    input  payload_t         wr_block[BLOCK],           // the sixteen payloads of the block
    input  scale_t           wr_scale,                  // the scale code of the block
    input  logic            rd_en,                      // 1 starts a read, the answer comes next clock
    input  logic [AW-1:0]   rd_addr,
    output payload_t         rd_block[BLOCK],           // the sixteen payloads of the block read last clock
    output scale_t           rd_scale
);

    localparam int unsigned WW = 8 + 4 * BLOCK;         // 8 + 64 = 72 bits

    logic [WW-1:0] mem [DEPTH];

    logic [WW-1:0] wr_word;
    always_comb begin
        wr_word[7:0] = wr_scale;
        for (int i = 0; i < BLOCK; i++) begin
            wr_word[8 + 4*i +: 4] = wr_block[i];
        end
    end

    // THE WRITE PORT IS REGISTERED, AND THAT COSTS ONE CLOCK ON A LOAD AND NOTHING PER IMAGE. The measured critical
    // path of the whole block design was 11 logic levels from `forward_seq`'s phase register into this memory's write
    // address port, at minus 0.169 ns. Registering the address, the data and the enable here breaks that path at the
    // last possible point, so the sequencer, the bridge and every other block stay exactly as gated. A store load is
    // 13,770 bytes and one extra clock on it is 10 ns. Nothing reads the store until `done`, and `done` waits for the
    // last write, so the extra stage cannot be observed.
    logic [AW-1:0]  wr_addr_q;
    logic           wr_en_q;
    logic [WW-1:0]  wr_word_q;

    always_ff @(posedge clk) begin
        wr_addr_q <= wr_addr;
        wr_en_q   <= wr_en;
        wr_word_q <= wr_word;
    end

    always_ff @(posedge clk) begin
        if (wr_en_q) mem[wr_addr_q] <= wr_word_q;
    end

    logic [WW-1:0] rd_word;
    always_ff @(posedge clk) begin
        if (rd_en) rd_word <= mem[rd_addr];
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            rd_block[i] = payload_t'(rd_word[8 + 4*i +: 4]);
        end
    end
    assign rd_scale = scale_t'(rd_word[7:0]);

endmodule
