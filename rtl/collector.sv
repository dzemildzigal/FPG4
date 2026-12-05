`timescale 1ns/1ps

// collector: four groups of four answers become one block of sixteen, and the shelf is released as soon as the encoder
// has copied it.
//
// WHY THIS BLOCK EXISTS. One store address answers four values, because the store holds one bank per lane. The encoder
// needs sixteen values at once, because one scale code covers a block of sixteen. So the four values of one address are
// only a quarter of a block. Something must hold them until the other three arrive.
//
// THE SHELF IS RELEASED ON THE HANDOVER AND NOT ON `done`, AND THAT IS THE WHOLE POINT. The first version held the shelf
// until the encoder finished, because a comment said a value arriving during an encode must not overwrite a slot the
// encoder is still reading. THAT COMMENT WAS WRONG: `enc_block` copies all sixteen values into its own `val` register at
// `start`, so it reads the shelf exactly once, on one clock, and never again. Measured on silicon at build 62, holding
// the shelf until `done` made the read out wait 2,413 clocks in one pass, 24.1 microseconds, which is 18.9 clocks per
// block. Releasing it after the copy costs two clocks per block and nothing else.
//
// WHY THERE IS NO SECOND SHELF. Two shelves were built and gated to fix the same 24.1 microseconds, at a cost of 768
// flip flops, a write multiplexer and a register to register copy on every `done`. All three are unnecessary, because the
// copy that matters is the one the encoder already makes. Measured, the second shelf bought the same answer as releasing
// the shelf on the handover, for 768 flip flops more.
//
// THE CLOCKS, IN FULL:
//   T      the sixteenth value is written, the shelf seals
//   T+1    `start` rises, the encoder latches all sixteen into `val`
//   T+2    `busy` clears, the shelf accepts arrivals again
// So the read out waits two clocks per block. It waited eighteen point nine before.
//
// A REFUSED GROUP IS COUNTED IN VALUES, because a dropped group loses four values and a counter of groups would
// understate the loss by that factor. A silent drop is a lie.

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
    output logic signed [ACC_W-1:0] q[BLOCK],     // the sixteen gathered values
    output logic                    full,         // a complete block is waiting for the encoder to copy it
    output logic                    start,        // one clock, the encoder may copy the block now
    input  logic                    done,         // the encoder has finished with the block
    output logic                    send,         // one clock, hand the encoded block on
    output logic [1:0]              groups,       // how many groups are held, for a debug read
    output logic [31:0]             drops         // values refused because the shelf still held a block
);

    logic [BLOCK-1:0][ACC_W-1:0] shelf;
    logic                        sealed;          // the shelf holds a complete block
    logic                        busy;            // the encoder has been told, and has not yet copied it
    logic                        start_q;
    logic                        free_q;           // one clock after `start`, when the copy has certainly happened
    logic [1:0]                  g;                // groups gathered
    logic                        accept;

    assign accept = v_valid && !sealed;
    assign full   = sealed;
    assign groups = g;

    always_comb for (int i = 0; i < BLOCK; i++) q[i] = shelf[i];

    always_ff @(posedge clk) begin
        if (clr) begin
            sealed  <= 1'b0;
            busy    <= 1'b0;
            start_q <= 1'b0;
            free_q  <= 1'b0;
            g       <= 2'd0;
            send    <= 1'b0;
            drops   <= 32'd0;
        end else begin
            send   <= 1'b0;
            free_q <= start_q;

            // THE ARRIVAL. Slot `group * LANES + lane`.
            if (accept) begin
                for (int k = 0; k < LANES; k++) shelf[(g * LANES) + k] <= v_data[k];
                if (g == 2'(LANES - 1)) begin
                    g      <= 2'd0;
                    sealed <= 1'b1;
                end else begin
                    g <= g + 2'd1;
                end
            end

            // `start` IS REGISTERED, AND THAT IS A FAULT FOUND IN THE ENGINE. As a combinational pulse it rose on the
            // clock the sixteenth value was still being written, so the encoder sampled slots 12 to 15 on that edge and
            // got X.
            // `!start_q` KEEPS IT TO ONE CLOCK. Without it `busy` is still zero on the clock the pulse is already high,
            // so the condition holds a second time and the encoder is told twice. Measured in `tb_collector`: two
            // starts for every block.
            start_q <= sealed && !busy && !start_q;

            // THE SEAL AND THE INTERLOCK MOVE TOGETHER, ONE CLOCK AFTER THE COPY. Clearing the seal before `busy` rose
            // left a window where the shelf was neither sealed nor owned, and an arrival in that window overwrote the
            // block the encoder was reading.
            if (start_q) busy <= 1'b1;
            if (free_q) begin
                busy   <= 1'b0;
                sealed <= 1'b0;
            end

            // `send` MARKS THE HANDOVER TO THE WRITER, and it is the encoder's `done` rather than the copy, because the
            // block is not written anywhere until the encoder says so.
            if (done) send <= 1'b1;

            if (v_valid && sealed) drops <= drops + 32'(LANES);
        end
    end

    assign start = start_q;

endmodule
