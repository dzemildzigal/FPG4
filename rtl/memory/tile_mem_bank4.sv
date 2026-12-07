// tile_mem_bank4.sv
//
// One building block: the tile memory with one copy of the weights split four ways, instead of five whole copies.
//
// WHY THIS EXISTS. `tile_mem_bank5` keeps FIVE copies of the whole memory so five reads can answer in one clock: one
// activation bank and four weight banks, each bank a full copy. Measured on build 75 that costs 35 of the 140 block RAM
// tiles for 2,048 blocks, and it caps the memory at 2,048 blocks, which is why a 784-64-64-10 model does not fit.
//
// THE FIVE ADDRESSES DO NOT NEED FIVE COPIES. A step reads one activation block at `ac_row + kb` and four weight blocks
// at `w_row + n0` to `w_row + n0 + 3`. The four weight addresses are CONSECUTIVE. Four consecutive addresses always take
// four different values of the low two bits, and the low two bits are what a four way interleave slices by. So one copy
// of the weights, split into four banks by `addr[1:0]`, serves all four weight reads in one clock. The activation keeps
// its own copy because its address is in another region and can collide with any of the four.
//
// WHAT IT COSTS. One copy of the weights plus one copy of everything = about two fifths of the block RAM, and the block
// depth per bank is a quarter, so the capacity per tile is four times higher. No lookup tables: the bank is a wire.
//
// WHY THERE IS A ROTATION AND NOT A RULE. The bank an address lives in is `addr[1:0]`, so lane `i` at `base + i` needs
// bank `(base + i)[1:0]`, which is `(base[1:0] + i) & 3`. Lane `i` therefore reads bank `i` only when `base` is a
// multiple of four. The first version of this file REQUIRED that, and `tb_fwd_engine` failed at once: its case reads
// weights from base six. A rule that a fixture already breaks is a rule that will be broken on silicon, and the failure
// it produces is a wrong answer with no other symptom.
//
// So the banks are rotated by `base[1:0]`: bank `b` is given the address of the lane whose low bits are `b`, and lane
// `i` takes its answer from bank `(base[1:0] + i) & 3`. The input side is four eleven bit multiplexers, about ninety
// lookup tables. The output side is four seventy two bit multiplexers, about six hundred. Nothing else changes, and the
// sequencer, the descriptor and every fixture may use any base and any output count.
//
// THE FOUR BANK INSTANCES ARE WRITTEN OUT AND NOT GENERATED, for the reason `tile_mem_bank5` records: a slice of an
// unpacked array in a port connection does not survive this flow, and it fails as silent X on the bench.
`timescale 1ns/1ps

module tile_mem_bank4
  import fpg4_pkg::*;
#(
    parameter int unsigned DEPTH = 2048,
    parameter int unsigned AW    = 11
)(
    input  logic            clk,

    // ONE WRITE PORT. THE ADDRESS DECIDES WHICH BANK, AND EVERY COPY OF THE ACTIVATION TAKES IT TOO.
    input  logic            wr_en,
    input  logic [AW-1:0]   wr_addr,
    input  payload_t        wr_block[BLOCK],
    input  scale_t          wr_scale,

    // FIVE READ PORTS, ALL ANSWERING NEXT CLOCK. THE FOUR WEIGHT ADDRESSES MUST BE CONSECUTIVE FROM A MULTIPLE OF FOUR
    input  logic            rd_en,
    input  logic [AW-1:0]   rd_addr_a,
    input  logic [AW-1:0]   rd_addr_w0,
    input  logic [AW-1:0]   rd_addr_w1,
    input  logic [AW-1:0]   rd_addr_w2,
    input  logic [AW-1:0]   rd_addr_w3,
    output payload_t        rd_block_a[BLOCK],
    output payload_t        rd_block_w0[BLOCK],
    output payload_t        rd_block_w1[BLOCK],
    output payload_t        rd_block_w2[BLOCK],
    output payload_t        rd_block_w3[BLOCK],
    output scale_t          rd_scale_a,
    output scale_t          rd_scale_w0,
    output scale_t          rd_scale_w1,
    output scale_t          rd_scale_w2,
    output scale_t          rd_scale_w3
);

    // THE BANK DEPTH IS A QUARTER AND ITS ADDRESS IS THE TOP BITS, which is wiring and not arithmetic.
    localparam int unsigned BW  = (AW > 2) ? (AW - 2) : 1;
    localparam int unsigned BD  = (DEPTH + 3) / 4;

    // THE ACTIVATION KEEPS A WHOLE COPY, because its address is anywhere in the memory.
    tile_mem #(.DEPTH(DEPTH), .AW(AW)) u_a (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(rd_addr_a), .rd_block(rd_block_a), .rd_scale(rd_scale_a));

    // THE ROTATION AMOUNT. Lane zero's low two bits say which bank lane zero needs, and the rest follow in order.
    wire [1:0] rot = rd_addr_w0[1:0];

    // THE INPUT SIDE: BANK `b` IS GIVEN THE ADDRESS OF THE LANE WHOSE LOW BITS ARE `b`.
    logic [AW-1:0] addr_in0, addr_in1, addr_in2, addr_in3;

    always_comb begin
        case (rot)
            2'd0: begin addr_in0 = rd_addr_w0; addr_in1 = rd_addr_w1; addr_in2 = rd_addr_w2; addr_in3 = rd_addr_w3; end
            2'd1: begin addr_in0 = rd_addr_w3; addr_in1 = rd_addr_w0; addr_in2 = rd_addr_w1; addr_in3 = rd_addr_w2; end
            2'd2: begin addr_in0 = rd_addr_w2; addr_in1 = rd_addr_w3; addr_in2 = rd_addr_w0; addr_in3 = rd_addr_w1; end
            default: begin addr_in0 = rd_addr_w1; addr_in1 = rd_addr_w2; addr_in2 = rd_addr_w3; addr_in3 = rd_addr_w0; end
        endcase
    end

    payload_t q0[BLOCK], q1[BLOCK], q2[BLOCK], q3[BLOCK];
    scale_t   s0, s1, s2, s3;

    // THE FOUR WEIGHT BANKS. Bank `b` takes the writes whose low two bits are `b`.
    tile_mem #(.DEPTH(BD), .AW(BW)) u_w0 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd0)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(addr_in0[AW-1:2]), .rd_block(q0), .rd_scale(s0));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w1 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd1)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(addr_in1[AW-1:2]), .rd_block(q1), .rd_scale(s1));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w2 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd2)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(addr_in2[AW-1:2]), .rd_block(q2), .rd_scale(s2));

    tile_mem #(.DEPTH(BD), .AW(BW)) u_w3 (
        .clk(clk), .wr_en(wr_en && (wr_addr[1:0] == 2'd3)), .wr_addr(wr_addr[AW-1:2]),
        .wr_block(wr_block), .wr_scale(wr_scale),
        .rd_en(rd_en), .rd_addr(addr_in3[AW-1:2]), .rd_block(q3), .rd_scale(s3));

    // THE OUTPUT SIDE: LANE `i` TAKES BANK `(rot + i) & 3`. Element by element and not as a slice, because a slice of an
    // unpacked array is what came back as X on this flow before.
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            case (rot)
                2'd0: begin
                    rd_block_w0[i] = q0[i]; rd_block_w1[i] = q1[i]; rd_block_w2[i] = q2[i]; rd_block_w3[i] = q3[i];
                end
                2'd1: begin
                    rd_block_w0[i] = q1[i]; rd_block_w1[i] = q2[i]; rd_block_w2[i] = q3[i]; rd_block_w3[i] = q0[i];
                end
                2'd2: begin
                    rd_block_w0[i] = q2[i]; rd_block_w1[i] = q3[i]; rd_block_w2[i] = q0[i]; rd_block_w3[i] = q1[i];
                end
                default: begin
                    rd_block_w0[i] = q3[i]; rd_block_w1[i] = q0[i]; rd_block_w2[i] = q1[i]; rd_block_w3[i] = q2[i];
                end
            endcase
        end
        case (rot)
            2'd0: begin rd_scale_w0 = s0; rd_scale_w1 = s1; rd_scale_w2 = s2; rd_scale_w3 = s3; end
            2'd1: begin rd_scale_w0 = s1; rd_scale_w1 = s2; rd_scale_w2 = s3; rd_scale_w3 = s0; end
            2'd2: begin rd_scale_w0 = s2; rd_scale_w1 = s3; rd_scale_w2 = s0; rd_scale_w3 = s1; end
            default: begin rd_scale_w0 = s3; rd_scale_w1 = s0; rd_scale_w2 = s1; rd_scale_w3 = s2; end
        endcase
    end

endmodule
