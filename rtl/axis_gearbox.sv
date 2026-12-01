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
// THE HANDSHAKE, in one sentence. `s_axis_tready` is high only when the gearbox holds no byte, so a beat is taken
// only when all four of its bytes can be delivered, and `m_valid` stays high until `m_ready` takes the byte.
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
    logic [31:0] hold;
    logic [3:0]  keep_q;
    logic [1:0]  pos;           // which byte of `hold` is being delivered
    logic        have;          // `hold` holds a beat that is not finished
    logic        close_now;     // this byte is the last one of its beat

    // THE LAST FLAG STICKS once the beat marked last has been delivered, so the driver can tell a finished load from
    // a stalled one without counting bytes itself. Both flags are declared before the assigns that read them, because
    // SystemVerilog refuses a name used before its declaration: this project has been bitten by that twice.
    logic last_seen_q;
    logic last_q;

    assign s_axis_tready = !have;
    assign m_valid       = have && keep_q[pos];
    assign m_byte        = hold[8*pos +: 8];
    assign close_now     = (pos == 2'd3) || !keep_q[pos + 2'd1];
    assign last_seen     = last_seen_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            hold         <= '0;
            pos          <= 2'd0;
            have         <= 1'b0;
            beats        <= '0;
            last_q       <= 1'b0;
            last_seen_q  <= 1'b0;
        end else begin
            if (s_axis_tvalid && s_axis_tready) begin
                hold   <= s_axis_tdata;
                // A BEAT WHOSE BYTE ENABLES ARE ALL ZERO IS TREATED AS ALL LIVE. `TKEEP` is optional on an AXI-Stream
                // interface, and a source that does not drive it leaves it low. Gating delivery on it with no fallback
                // then delivers nothing at all, and the store stays empty: measured on silicon as an accumulator of
                // minus one and minus five where the simulator held 3749 and minus 39.
                keep_q <= (s_axis_tkeep == 4'b0000) ? 4'hF : s_axis_tkeep;
                pos    <= 2'd0;
                have   <= 1'b1;
                beats  <= beats + 32'd1;
                last_q <= s_axis_tlast;
            end else if (have && m_valid && m_ready) begin
                if (close_now) begin
                    have <= 1'b0;               // the live bytes are gone, take the next beat
                    if (last_q) last_seen_q <= 1'b1;
                end else begin
                    pos <= pos + 2'd1;
                end
            end else if (have && !m_valid) begin
                have <= 1'b0;                   // a beat whose first live byte is already past cannot happen, and this
                                                // leaves no way to stall forever if it did
            end
        end
    end

endmodule
