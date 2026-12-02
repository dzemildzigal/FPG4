// axis_block_asm.sv
//
// One building block: it takes the 32 bit AXI-Stream the DMA sends and hands over WHOLE BLOCKS, each one a scale code
// and sixteen payload codes, at the rate of one block every five clock cycles.
//
// WHY THIS BLOCK EXISTS AT ALL. The stream is 833 bytes per image and one byte of it carried one payload code, so the old
// path had to deliver one byte per clock: a hundred million bytes a second, and the engine could not be fed faster than
// that no matter how few clocks it needed. Measured: the stream reached 93.4 MB/s against a ceiling of 100, and the engine
// spent 71 per cent of the wall time waiting for it. This block is that ceiling removed.
//
// WHAT A BLOCK IS. Seventeen bytes in this order, which is the order the store file has always used:
//
//     byte 0  to byte 15   sixteen payload codes, each in the LOW FOUR BITS of its byte
//     byte 16              the scale code of the block
//
// THE ALIGNMENT PROBLEM, AND WHY IT COSTS A CLOCK. Seventeen is odd and four is even, so a four byte beat almost never
// ends on a block boundary. The staging area is therefore seventeen bytes and a beat fills it from the current position,
// never past the end: the bytes that do not fit stay in the beat and go in after the block has been handed over. That
// handover is one clock, so a block costs five clocks and not four and a quarter. A ping pong pair of staging areas would
// remove that clock and is the next change here, not a defect of this one.
//
// THE SKID BUFFER IS NOT OPTIONAL. AXI-Stream says `tdata` may change the clock after `tready`, so a beat that has been
// partly used cannot be left on the wire. Two registers hold the beat being used and the beat waiting. `tready` rises when
// the waiting slot is free OR when the used beat is about to be replaced from it, which is what keeps the rate at four
// bytes per clock instead of two.
//
// COST: registers only, about six hundred flip flops and five hundred LUT6 for the staging muxes. No block RAM, no
// arithmetic. See docs/rtl-plan.md section 5.36.
`timescale 1ns/1ps

module axis_block_asm
  import fpg4_pkg::*;
(
    input  logic        clk,
    input  logic        clr,

    // ------------------------------------------------------------------ AXI-Stream slave, 32 bits
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,
    input  logic [3:0]  s_axis_tkeep,

    // ------------------------------------------------------------------ whole blocks out
    output logic        blk_valid,
    output payload_t     blk_payload[BLOCK],
    output scale_t       blk_scale,
    input  logic        blk_ready,

    // how many beats have been taken, for the driver to check against its own count
    output logic [31:0] beats,
    output logic        last_seen
);

    localparam int unsigned BB = BLOCK + 1;     // seventeen bytes: sixteen payloads then the scale

    // ------------------------------------------------------------------ the skid buffer
    // `b0` is the beat being used, `b1` is the beat waiting, `k0` and `k1` are how many of its bytes are still valid,
    // which is what `tkeep` says and what the last beat of a transfer needs: 833 bytes is 208 beats and one byte.
    logic [31:0] b0, b1;
    logic [2:0]  k0, k1;
    logic        v0, v1;

    // ------------------------------------------------------------------ the staging area
    logic [7:0]  stage [BB];
    logic [4:0]  n;                             // bytes in the staging area, 0 to sixteen
    logic        full_q;                        // a whole block is staged and waiting to be handed over

    assign blk_valid = full_q;

    always_comb begin
        blk_scale = scale_t'(stage[BB-1]);
        for (int i = 0; i < BLOCK; i++) begin
            blk_payload[i] = payload_t'(stage[i][3:0]);
        end
    end

    // HOW MANY OF THE BEAT'S BYTES FIT IN THE BLOCK BEING FILLED. At least one always fits, because the staging area is
    // emptied when it reaches seventeen and `n` never exceeds sixteen.
    logic [4:0] room, take;
    always_comb begin
        room = 5'(BB) - n;
        take = (5'(k0) <= room) ? 5'(k0) : room;
    end

    // THE BEAT IS FINISHED THIS CLOCK, so `b1` takes its place immediately. Without this the move costs a clock and the
    // rate falls to two bytes per clock, which is half of what this block is for.
    wire beat_done = v0 && !full_q && (take != 5'd0) && (3'(k0) == 3'(take));

    // A beat can be accepted when the waiting slot is free, or when it is just about to be freed into `b0`.
    assign s_axis_tready = ~v1 | beat_done;

    // HOW MANY BYTE ENABLES ARE SET. Four adds beat a loop here because this sits in the input path.
    function automatic [2:0] count_ones(input [3:0] k);
        count_ones = 3'(k[0]) + 3'(k[1]) + 3'(k[2]) + 3'(k[3]);
    endfunction

    always_ff @(posedge clk) begin
        if (clr) begin
            v0 <= 1'b0; v1 <= 1'b0;
            k0 <= 3'd0;  k1 <= 3'd0;
            b0 <= 32'd0; b1 <= 32'd0;
            n  <= 5'd0;
            full_q    <= 1'b0;
            beats     <= 32'd0;
            last_seen <= 1'b0;
        end else begin
            // 1  HAND THE FINISHED BLOCK OVER. One clock, and during it no new bytes are taken.
            if (full_q && blk_ready) begin
                full_q <= 1'b0;
                n      <= 5'd0;
            end

            // 2  TAKE BYTES INTO THE STAGING AREA. Nothing is taken while a finished block is waiting.
            if (!full_q && v0 && (take != 5'd0)) begin
                for (int i = 0; i < 4; i++) begin
                    if (5'(i) < take) stage[n + 5'(i)] <= b0[8*i +: 8];
                end
                n <= n + take;
                if ((n + take) == 5'(BB)) full_q <= 1'b1;
            end

            // 3  DRAIN THE BEAT BEING USED. A finished beat is replaced from the waiting slot at once.
            if (beat_done) begin
                if (v1) begin
                    b0 <= b1; k0 <= k1; v1 <= 1'b0;
                end else begin
                    v0 <= 1'b0;
                    k0 <= 3'd0;
                end
            end else if (!v0 && v1) begin
                b0 <= b1; k0 <= k1; v0 <= 1'b1; v1 <= 1'b0;
            end else if (v0 && (take != 5'd0) && !full_q) begin
                b0 <= b0 >> (8 * take);
                k0 <= k0 - take;
            end

            // 4  TAKE A NEW BEAT FROM THE STREAM.
            if (s_axis_tvalid && s_axis_tready) begin
                b1 <= s_axis_tdata;
                // A BEAT WITH NO ENABLES SET IS A FULL BEAT. PYNQ's DMA sets all four, and a driver that leaves them at
                // zero must not be read as sending nothing.
                k1 <= (s_axis_tkeep == 4'd0) ? 3'd4 : count_ones(s_axis_tkeep);
                v1 <= 1'b1;
                beats <= beats + 32'd1;
                if (s_axis_tlast) last_seen <= 1'b1;
            end
        end
    end

endmodule
