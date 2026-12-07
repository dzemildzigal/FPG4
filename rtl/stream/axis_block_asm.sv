// axis_block_asm.sv
//
// One building block: it takes the wide AXI-Stream the DMA sends and hands over WHOLE BLOCKS, each one a scale code and
// sixteen payload codes.
//
// WHAT A BLOCK IS. Seventeen bytes in this order, which is the order the store file has always used:
//
//     byte 0  to byte 15   sixteen payload codes, each in the LOW FOUR BITS of its byte
//     byte 16              the scale code of the block
//
// WHY THIS BLOCK EXISTS AT ALL. The stream is 833 bytes per image and one byte of it carried one payload code, so the old
// path had to deliver one byte per clock. This block turns a beat of `BEAT` bytes into whole blocks at a rate the engine
// can actually consume.
//
// BEAT IS A PARAMETER AND IT IS THE CEILING OF THE WHOLE MACHINE. The engine takes one block per clock, so it needs
// 17 bytes per clock. Four bytes per clock gives 4/17 of a block per clock, which is 0.235, and the engine asks for
// 49 blocks in 206 clocks, which is 0.238. Measured on silicon: the stream ran at 335 MB/s of a 400 MB/s ceiling and the
// engine waited sixteen per cent of the wall time. Eight bytes per clock doubles that ceiling and takes the stream out of
// the critical path. The measurement is in docs/rtl-plan.md section 5.42.
//
// THE ALIGNMENT PROBLEM. Seventeen is odd and eight is even, so a beat almost never ends on a block boundary. The staging
// area is therefore seventeen bytes and a beat fills it from the current position, never past the end: the bytes that do
// not fit stay in the beat and go in after the block has been handed over.
//
// WHY THERE ARE TWO STAGING AREAS AND NOT ONE. One area cost a whole clock per block: while the finished block was being
// handed over, nothing could be taken, and the rate fell from 8 bytes per clock to 5.3. Measured, 4.45 clocks per block
// where 2.13 is what the width allows. Now the finished block is copied into `hold` in the same clock that it completes, so
// `stage` is free on the very next clock and the bytes keep moving. `hold` is a plain register copy, so it costs no LUT.
// `room` drops by one while `hold` is occupied, which stops a second block from completing on top of it. Measured after:
// see docs/rtl-plan.md section 5.44.
//
// THE SKID BUFFER IS NOT OPTIONAL. AXI-Stream says `tdata` may change the clock after `tready`, so a beat that has been
// partly used cannot be left on the wire. Two registers hold the beat being used and the beat waiting. `tready` rises when
// the waiting slot is free OR when the used beat is about to be replaced from it.
//
// COST: registers only. No block RAM, no arithmetic. See docs/rtl-plan.md sections 5.36, 5.37 and 5.43.
`timescale 1ns/1ps

module axis_block_asm
  import fpg4_pkg::*;
#(
    // BYTES PER BEAT. Four was the first form, eight is the shipped one, and the block only needs to be told which.
    parameter int unsigned BEAT = 8
)(
    input  logic              clk,
    input  logic              clr,

    // ------------------------------------------------------------------ AXI-Stream slave
    input  logic [BEAT*8-1:0] s_axis_tdata,
    input  logic              s_axis_tvalid,
    output logic              s_axis_tready,
    input  logic              s_axis_tlast,
    input  logic [BEAT-1:0]   s_axis_tkeep,

    // ------------------------------------------------------------------ whole blocks out
    output logic              blk_valid,
    output payload_t          blk_payload[BLOCK],
    output scale_t            blk_scale,
    input  logic              blk_ready,

    // how many beats have been taken, for the driver to check against its own count
    output logic [31:0]       beats,
    output logic              last_seen
);

    localparam int unsigned BB = BLOCK + 1;              // seventeen bytes: sixteen payloads then the scale
    localparam int unsigned KW = $clog2(BEAT + 1);       // how many bits a byte count needs, four for a beat of eight

    // ------------------------------------------------------------------ the skid buffer
    // `b0` is the beat being used, `b1` is the beat waiting, `k0` and `k1` are how many of its bytes are still valid,
    // which is what `tkeep` says and what the last beat of a transfer needs.
    logic [BEAT*8-1:0] b0, b1;
    logic [KW-1:0]     k0, k1;
    logic              v0, v1;

    // ------------------------------------------------------------------ the two staging areas
    logic [7:0]  stage [BB];                    // the block being filled
    logic [7:0]  hold  [BB];                    // the finished block, waiting to be handed over
    logic [4:0]  n;                             // bytes in `stage`, 0 to sixteen
    // REPLICATED. `have` decides how many bytes fit, and every clock enable of the staging area hangs off that answer,
    // so one net reached 272 pins spread across the die. Build 72 measured the path at 8.848 ns with 80 per cent of it
    // in wire, and nine of the ten worst paths in the design were this one register. Synthesis makes eight copies and
    // each copy drives its own small cone, which is the same fix that removed the engine clear from the top ten.
    (* max_fanout = 8 *) logic have;            // `hold` carries a whole block

    assign blk_valid = have;

    always_comb begin
        blk_scale = scale_t'(hold[BB-1]);
        for (int i = 0; i < BLOCK; i++) begin
            blk_payload[i] = payload_t'(hold[i][3:0]);
        end
    end

    // WHERE THE BLOCK ENDS, NOT HOW MUCH ROOM IS LEFT. Build 80 measured the worst path in the whole design here:
    // `n` to the clock enable of a staging byte, nine point three nanoseconds over eight levels of logic, because the
    // enable needed `take`, `take` needed `room`, `room` needed a subtract, and the enable itself was an eight term OR of
    // comparisons on `n`. Two numbers replace all of it: `endpos` is where the block stops after this beat, and the
    // positions written are the range from `n` to `endpos`. Both come out of one small add and one clamp.
    //
    // While a finished block is waiting, one byte is held back, so a second block can never complete on top of the first.
    // That is the whole cost of the second staging area.
    logic [5:0]  nk;
    logic [4:0]  endpos, take;
    logic [16:0] wmask;             // the positions written this clock, exactly `take` of them, starting at `n`
    wire  [4:0]  limit = have ? 5'(BB - 1) : 5'(BB);
    always_comb begin
        nk     = {1'b0, n} + {1'b0, k0};
        endpos = (nk >= {1'b0, limit}) ? limit : nk[4:0];
        take   = endpos - n;
        // A TERMOMETER, NOT AN OR TREE. Shifting a constant of ones UP by `n` and by `endpos` gives the range between them
        // in two shifts of a wire, and every staging byte's clock enable becomes `stage_we && wmask[i]`: one level after
        // the mask instead of eight levels before it. The first version shifted DOWN and the bench named it at once: the
        // mask came out as the positions ABOVE the block instead of the positions inside it.
        wmask  = (17'h1FFFF << n) & ~(17'h1FFFF << endpos);
    end

    // THE BEAT'S BYTES PLACED WHERE THEY LAND. This is the same selection the write used to do in its index, moved out of
    // the clock enable path and into the data path, where a multiplexer belongs.
    logic [7:0] bs [BB];
    always_comb begin
        for (int p = 0; p < BB; p++) begin
            bs[p] = '0;
            for (int i = 0; i < BEAT; i++) begin
                if (5'(p) == (n + 5'(i))) bs[p] = b0[8*i +: 8];
            end
        end
    end

    // THE STAGING AREA AS IT WILL BE AFTER THIS CLOCK, because a block that completes here must be copied WHOLE, including
    // the bytes arriving now. It is the same mux the write already needs, so it costs no extra logic.
    logic [7:0] nxt [BB];
    always_comb begin
        for (int i = 0; i < BB; i++) begin
            nxt[i] = stage[i];
            for (int j = 0; j < BEAT; j++) begin
                if ((n + 5'(j)) == 5'(i)) nxt[i] = (5'(j) < take) ? b0[8*j +: 8] : stage[i];
            end
        end
    end

    wire block_here = (take != 5'd0) && (endpos == 5'(BB));

    // THE WRITE ENABLE OF THE STAGING AREA GETS A NAME AND A FANOUT LIMIT. It drives the clock enable of all 136 bits
    // of `stage` and, through `hold`, of every bit of the handover copy. Named, because an expression inside an `if`
    // has no name to put an attribute on.
    (* max_fanout = 8 *) wire stage_we = v0 && (take != 5'd0);

    // THE BEAT IS FINISHED THIS CLOCK, so `b1` takes its place immediately. Without this the move costs a clock and the
    // rate halves.
    wire beat_done = v0 && (take != 5'd0) && (KW'(k0) == KW'(take));

    // A beat can be accepted when the waiting slot is free, or when it is just about to be freed into `b0`.
    assign s_axis_tready = ~v1 | beat_done;

    // HOW MANY BYTE ENABLES ARE SET. Adders beat a loop here because this sits in the input path.
    function automatic [KW-1:0] count_ones(input [BEAT-1:0] k);
        count_ones = '0;
        for (int i = 0; i < BEAT; i++) count_ones = count_ones + KW'(k[i]);
    endfunction

    always_ff @(posedge clk) begin
        if (clr) begin
            v0 <= 1'b0; v1 <= 1'b0;
            k0 <= '0;   k1 <= '0;
            b0 <= '0;   b1 <= '0;
            n  <= 5'd0;
            have      <= 1'b0;
            beats     <= 32'd0;
            last_seen <= 1'b0;
        end else begin
            // 1  HAND THE FINISHED BLOCK OVER. The reader takes it and `hold` is free on the next clock. No byte is lost
            //    because the bytes of the block live in `stage`, which is untouched by this.
            if (have && blk_ready) begin
                have <= 1'b0;
            end

            // 2  TAKE BYTES INTO THE STAGING AREA. This runs whether or not a finished block is waiting: that is the whole
            //    point of the second area. A block that completes here is copied whole into `hold` in this same clock.
            if (stage_we) begin
                // EVERY BYTE'S ENABLE IS THE MASK AND NOTHING ELSE. `stage_we` is one net and `wmask[i]` is one lookup
                // table away from `n`, which is the whole point of the change above.
                for (int i = 0; i < BB; i++) begin
                    if (wmask[i]) stage[i] <= bs[i];
                end
                if (block_here) begin
                    for (int i = 0; i < BB; i++) hold[i] <= nxt[i];
                    have <= 1'b1;
                    n    <= 5'd0;
                end else begin
                    n <= endpos;
                end
            end

            // 3  DRAIN THE BEAT BEING USED. A finished beat is replaced from the waiting slot at once.
            if (beat_done) begin
                if (v1) begin
                    b0 <= b1; k0 <= k1; v1 <= 1'b0;
                end else begin
                    v0 <= 1'b0;
                    k0 <= '0;
                end
            end else if (!v0 && v1) begin
                b0 <= b1; k0 <= k1; v0 <= 1'b1; v1 <= 1'b0;
            end else if (v0 && (take != 5'd0)) begin
                b0 <= b0 >> (8 * take);
                k0 <= k0 - KW'(take);
            end

            // 4  TAKE A NEW BEAT FROM THE STREAM.
            if (s_axis_tvalid && s_axis_tready) begin
                b1 <= s_axis_tdata;
                // A BEAT WITH NO ENABLES SET IS A FULL BEAT. PYNQ's DMA sets them all, and a driver that leaves them at
                // zero must not be read as sending nothing.
                k1 <= (s_axis_tkeep == '0) ? KW'(BEAT) : count_ones(s_axis_tkeep);
                v1 <= 1'b1;
                beats <= beats + 32'd1;
                if (s_axis_tlast) last_seen <= 1'b1;
            end
        end
    end

endmodule
