// axis_block_asm.sv
//
// Assemble seventeen-byte blocks from a BEAT-byte AXI4-Stream.
//
// Byte 0..15 of a block are payload codes in the low four bits of each byte. Byte 16 is the
// block scale code. The input stream supplies BEAT bytes per clock while tvalid stays high.
//
// RATE CONTRACT. The block boundary is 17 bytes and the beat is 8 bytes, so a beat often spans
// two blocks. The first version kept one beat in use and one beat waiting, and it stopped taking
// a beat whenever the block boundary split a beat. That raised tready low for 1,575 clocks in a
// 4,096-beat DMA read. This version keeps a small byte queue instead:
//
//   - the queue holds BEAT+BLOCK bytes (24 bytes for BEAT=8, 20 bytes for BEAT=4),
//   - each accepted beat appends its valid bytes at the queue tail,
//   - when the queue holds 17 bytes or more and the output slot is free, the first 17 bytes move
//     to the output register and the queue shifts down by 17 bytes in the same clock.
//
// The append and the block removal happen in one clock, so the input accepts one beat on every
// clock while the sink accepts blocks. The output block stream is naturally sparse: 17 input
// bytes are more than one 8-byte beat, so blocks leave every two or three clocks. The input
// interface reaches its full 8 bytes per clock with zero stalls.
`timescale 1ns/1ps

module axis_block_asm
  import fpg4_pkg::*;
#(
    parameter int unsigned BEAT = 8
)(
    input  logic              clk,
    input  logic              clr,

    input  logic [BEAT*8-1:0] s_axis_tdata,
    input  logic              s_axis_tvalid,
    output logic              s_axis_tready,
    input  logic              s_axis_tlast,
    input  logic [BEAT-1:0]   s_axis_tkeep,

    output logic              blk_valid,
    output payload_t          blk_payload[BLOCK],
    output logic [BLOCK-1:0]  blk_msk,
    output scale_t            blk_scale,
    input  logic              blk_ready,

    output logic [31:0]       beats,
    output logic              last_seen
);

    localparam int unsigned BB = BLOCK + 1;          // seventeen bytes: sixteen payloads then the scale
    localparam int unsigned KW = $clog2(BEAT + 1);
    localparam int unsigned CB = BLOCK + BEAT;       // queue bytes: one block plus one whole beat

    // The queue stores the bytes that have arrived and have not left as a block.
    logic [7:0]  qbuf [CB];
    logic [4:0]  cnt;

    // The output block register.
    logic [7:0]  hold [BB];
    logic        have;

    logic [4:0]  k_in;
    logic [5:0]  post_cnt;
    logic        in_hs;
    logic        can_load;

    function automatic [KW-1:0] count_ones(input logic [BEAT-1:0] k);
        count_ones = '0;
        for (int i = 0; i < BEAT; i++) count_ones = count_ones + KW'(k[i]);
    endfunction

    // A beat with no enables set is a full beat. PYNQ's DMA sets all enables, and a driver that
    // leaves them at zero sends a full beat, not an empty one.
    always_comb begin
        if (s_axis_tkeep == '0) k_in = 5'(BEAT);
        else                    k_in = 5'(count_ones(s_axis_tkeep));
    end

    // The queue can always take one full beat when it holds sixteen bytes or fewer.
    assign s_axis_tready = (cnt <= 5'(BLOCK));
    assign in_hs         = s_axis_tvalid && s_axis_tready;

    // ext is the queue after appending the valid bytes of the accepted beat.
    logic [7:0] ext [CB];
    always_comb begin
        for (int i = 0; i < CB; i++) ext[i] = qbuf[i];
        if (in_hs) begin
            for (int j = 0; j < BEAT; j++) begin
                if (KW'(j) < KW'(k_in)) begin
                    for (int i = 0; i < CB; i++) begin
                        if (6'(i) == {1'b0, cnt} + 6'(j))
                            ext[i] = s_axis_tdata[j*8 +: 8];
                    end
                end
            end
        end
    end

    always_comb begin
        post_cnt = {1'b0, cnt} + (in_hs ? {1'b0, k_in} : 6'd0);
        can_load = (!have || blk_ready) && (post_cnt >= 6'(BB));
    end

    assign blk_valid = have;

    always_comb begin
        blk_scale = scale_t'(hold[BB-1]);
        for (int i = 0; i < BLOCK; i++) begin
            blk_payload[i] = payload_t'(hold[i][3:0]);
            blk_msk[i]     = hold[i][4];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            cnt       <= 5'd0;
            have      <= 1'b0;
            beats     <= 32'd0;
            last_seen <= 1'b0;
        end else begin
            // Output block handover and simultaneous load of the next complete block.
            if (can_load) begin
                for (int i = 0; i < BB; i++) hold[i] <= ext[i];
                have <= 1'b1;
            end else if (have && blk_ready) begin
                have <= 1'b0;
            end

            // Queue update. A loaded block leaves the low seventeen bytes and the rest shifts down.
            if (can_load) begin
                for (int i = 0; i < CB - BB; i++) qbuf[i] <= ext[i + BB];
                for (int i = CB - BB; i < CB; i++) qbuf[i] <= 8'd0;
                cnt <= 5'(post_cnt - 6'(BB));
            end else begin
                for (int i = 0; i < CB; i++) qbuf[i] <= ext[i];
                cnt <= 5'(post_cnt);
            end

            if (in_hs) begin
                beats <= beats + 32'd1;
                if (s_axis_tlast) last_seen <= 1'b1;
            end
        end
    end

endmodule
