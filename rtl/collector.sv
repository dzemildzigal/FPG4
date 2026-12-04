`timescale 1ns/1ps

// collector: four groups of four answers become one block of sixteen.
//
// WHY THIS BLOCK EXISTS. One store address answers four values, because the store holds one bank per lane. The encoder
// needs sixteen values at once, because one scale code covers a block of sixteen and `amax16` cannot start until every
// value is present. So the four values of one address are only a quarter of a block. Something must hold them until the
// other three arrive.
//
// WHAT IT IS. A sixteen slot buffer of forty eight bit values, a two bit count of the groups that have arrived, and one
// flag that says the block is complete. That is the whole block. There is no arithmetic in it.
//
// WHAT IT IS NOT. It does not read the store. The caller owns the read, exactly as `out_stream` owns it today, and this
// block only says "send me four groups and I will tell you when I have a block". It does not encode anything and it does
// not write anything. The encoder is a separate block and the caller writes the encoded block.
//
// THE FLAG IS THE POINT. `start` is one clock, on the very clock the sixteenth value lands, so the encoder sees a block
// that is already complete and stable. `full` stays high until `done`, so a value that arrives in the middle of encoding
// cannot overwrite a slot the encoder is still reading. A value that arrives while `full` is high is dropped and COUNTED,
// because a silent drop is a lie.
//
// THE COUNTER COUNTS ARRIVALS, NOT CLOCKS. The store read has latency and the caller decides when to ask, so counting
// clocks would count time the caller never filled. `v_valid` is the only thing that advances the count.

module collector
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,             // values per arriving group, one per store lane
    parameter int unsigned BLOCK = 16             // values per encoded block, sixteen
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    v_valid,      // one group arrived, v_data is good on this clock
    input  logic signed [ACC_W-1:0] v_data[LANES],
    output logic signed [ACC_W-1:0] q[BLOCK],     // the sixteen gathered values, held until done
    output logic                    full,         // the block is complete and locked
    output logic                    start,        // one clock, the sixteenth value just landed
    input  logic                    done,         // the encoder has finished with the buffer
    output logic                    send,         // one clock, hand the encoded block on
    output logic [1:0]              groups,       // how many groups are held, for a debug read
    output logic [31:0]             drops         // values refused because the buffer was full
);

    // The group that is being filled. It is two bits because four groups make a block, and it wraps on its own, so the
    // next block needs no separate reset.
    logic [1:0] g;

    always_ff @(posedge clk) begin
        if (clr)                    g <= 2'd0;
        else if (v_valid && !full)  g <= g + 2'd1;
    end

    // THE BUFFER. The slot is `group * LANES + lane`, so group zero fills slots 0 to 3, group one fills 4 to 7, and the
    // sixteenth value lands in slot 15. It is not cleared, because it must hold the block for as long as the encoder
    // reads it. Every slot is written before `full` rises, so a stale slot cannot reach the encoder.
    always_ff @(posedge clk) begin
        if (v_valid && !full) begin
            for (int k = 0; k < LANES; k++) q[(g * LANES) + k] <= v_data[k];
        end
    end

    // THE LOCK. It rises on the clock the last group arrives and falls only when the encoder says it is done. `start`
    // is the arrival itself, so the encoder is told on the same clock the buffer fills, not one clock later.
    always_ff @(posedge clk) begin
        if (clr)                                                       full <= 1'b0;
        else if (v_valid && !full && (g == 2'(LANES - 1)))             full <= 1'b1;
        else if (done)                                                 full <= 1'b0;
    end

    // `START` IS REGISTERED, AND THAT IS A FAULT FOUND IN THE ENGINE, NOT A STYLE CHOICE. As a combinational pulse it
    // rose on the very clock the sixteenth value was written into the buffer, so the encoder sampled slots 12 to 15 on
    // the edge that was still writing them and got X. Measured in `tb_fwd_engine`: the block that reached memory had
    // twelve good payloads and four unknowns, while the same encoder fed by hand produced all sixteen. One clock of
    // delay costs nothing here, because the encoder takes fifty clocks and one block is one image.
    logic start_q;

    always_ff @(posedge clk) begin
        if (clr) start_q <= 1'b0;
        else     start_q <= v_valid && !full && (g == 2'(LANES - 1));
    end

    assign start  = start_q;
    assign send   = done && full;
    assign groups = g;

    // A DROP IS COUNTED, IN VALUES AND NOT IN GROUPS. The caller is expected to stop asking while `full` is high, so a drop
    // means the caller and this block disagree about who is in charge. The counter adds LANES per refused group, because a
    // refused group loses four values and a counter of four would understate the loss by that factor.
    always_ff @(posedge clk) begin
        if (clr)                     drops <= 32'd0;
        else if (v_valid && full)    drops <= drops + 32'(LANES);
    end

endmodule
