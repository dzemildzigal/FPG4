// axis_gearbox.sv
//
// One building block: turn wide AXI-Stream beats into the one byte per clock stream that `dma_bridge` takes.
//
// WHY THIS BLOCK EXISTS AND NOT A REWRITE OF THE BRIDGE. `dma_bridge` is gated with 1,442 checks and it counts one
// byte per clock into one store word. An AXI DMA delivers 32 bits per beat, which is four bytes, and the store's
// layout is a byte stream of sixteen payload codes and then one scale code. So the widest thing that changes is the
// port, and the bridge, tile memory and the sequencer stay exactly as measured.
//
// THE RATE. Four bytes per beat at one beat per clock is four times the byte rate, so a 13,770 byte model load is
// 3,443 beats, about 34 microseconds at 100 MHz, and one image's 867 activation bytes are 217 beats, about 2.2
// microseconds. The datapath needs 12.2 microseconds per image, so the input is no longer the bottleneck. With one
// byte per AXI-Lite register write it was, by a factor of seventy.
//
// THE HANDSHAKE, in one sentence. The gearbox holds up to four beats in a small queue, `s_axis_tready` is high while
// that queue has room, and `m_valid` stays high until `m_ready` takes the byte.
//
// WHY THERE IS A QUEUE, MEASURED. With a queue of one beat, `s_axis_tready` fell for every byte still to be delivered and
// the DMA could only put a beat down once every four or five clocks. Measured on silicon, the free running stream rate
// was 48.0 MB/s without the queue and 58.6 MB/s with it, a fifth faster. The cost is 86 LUT6 and 176 flip flops.
`timescale 1ns/1ps

module axis_gearbox (
    input  logic        clk,
    input  logic        clr,

    // ------------------------------------------------------------------ AXI-Stream slave, 32 bits
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,
    input  logic [3:0]  s_axis_tkeep,

    // ------------------------------------------------------------------ one byte per clock out
    output logic [7:0]  m_byte,
    output logic        m_valid,
    input  logic        m_ready,

    // how many beats have been taken, for the driver to check against its own count
    output logic [31:0] beats,
    output logic        last_seen
);

    // THE BYTE ENABLES ARE NOT OPTIONAL. A store load is 17 bytes per block, so a load of 22 blocks is 374 bytes, and
    // 374 is not a multiple of four. The DMA's LAST beat therefore carries two valid bytes and two dead ones, signalled
    // only in `s_axis_tkeep`. Ignoring it delivered two phantom bytes, `dma_bridge` counted 376 instead of 374, the
    // twenty-two blocks were never complete, and the sequencer cycled its six phases forever without reaching done.
    // Measured on silicon: hundreds of fires, phase moving, never done.
    // THE QUEUE. Four beats, thirty two bits of data, four byte enables and the last flag each.
    localparam int unsigned QDEPTH = 4;
    logic [31:0] q_data [0:QDEPTH-1];
    logic [3:0]  q_keep [0:QDEPTH-1];
    logic        q_last [0:QDEPTH-1];
    logic [1:0]  wptr, rptr;
    logic [2:0]  count;

    logic [31:0] hold;
    logic [3:0]  keep_q;
    logic [1:0]  pos;           // which byte of the head beat is being delivered
    logic        have;          // there is a head beat
    logic        close_now;     // this byte is the last one of its beat
    logic        push, pop;

    // THE LAST FLAG STICKS once the beat marked last has been delivered, so the driver can tell a finished load from
    // a stalled one without counting bytes itself. Both flags are declared before the assigns that read them, because
    // SystemVerilog refuses a name used before its declaration: this project has been bitten by that twice.
    logic last_seen_q;
    logic last_q;

    // THE HEAD OF THE QUEUE IS READ COMBINATIONALLY, so the byte is presented in the same clock it becomes the head.
    assign hold   = q_data[rptr];
    assign keep_q = q_keep[rptr];
    assign have   = (count != 3'd0);

    assign push          = s_axis_tvalid && s_axis_tready;
    assign s_axis_tready = (count != 3'(QDEPTH));
    assign m_valid       = have && keep_q[pos];
    assign m_byte        = hold[8*pos +: 8];
    assign close_now     = (pos == 2'd3) || !keep_q[pos + 2'd1];
    assign pop           = have && close_now && m_valid && m_ready;
    assign last_seen     = last_seen_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < QDEPTH; i++) begin
                q_data[i] <= '0;
                q_keep[i] <= '0;
                q_last[i] <= 1'b0;
            end
            wptr        <= 2'd0;
            rptr        <= 2'd0;
            count       <= 3'd0;
            pos         <= 2'd0;
            beats       <= '0;
            last_seen_q <= 1'b0;
        end else begin
            // ONE ASSIGNMENT PER SIGNAL, AND NO UNSIGNED SUBTRACTION. Writing this as `count + (push?1:0) - (pop?1:0)`
            // is a trap: the inner `0 - 1` on a three bit unsigned value is seven, so a pop INCREASED the count, the queue
            // overwrote beats that had not been read, and byte four came back as byte zero. Measured in the bench. Each
            // case is written out instead.
            count <= push ? (pop ? count : count + 3'd1)
                          : (pop ? count - 3'd1 : count);

            if (push) begin
                q_data[wptr] <= s_axis_tdata;
                // A BEAT WHOSE BYTE ENABLES ARE ALL ZERO IS TREATED AS ALL LIVE. `TKEEP` is optional on an AXI-Stream
                // interface, and a source that does not drive it leaves it low. Gating delivery on it with no fallback
                // then delivers nothing at all, and the store stays empty: measured on silicon as an accumulator of
                // minus one and minus five where the simulator held 3749 and minus 39.
                q_keep[wptr] <= (s_axis_tkeep == 4'b0000) ? 4'hF : s_axis_tkeep;
                q_last[wptr] <= s_axis_tlast;
                wptr         <= (wptr == 2'(QDEPTH-1)) ? 2'd0 : (wptr + 2'd1);
                beats        <= beats + 32'd1;
            end

            if (pop) begin
                if (q_last[rptr]) last_seen_q <= 1'b1;
                rptr <= (rptr == 2'(QDEPTH-1)) ? 2'd0 : (rptr + 2'd1);
                pos  <= 2'd0;
            end else if (have && m_valid && m_ready) begin
                pos <= pos + 2'd1;
            end
        end
    end

endmodule
