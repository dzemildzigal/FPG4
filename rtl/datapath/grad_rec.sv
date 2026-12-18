// grad_rec.sv
//
// WHERE THE TWO HALVES MEET. `dgemm` answers sixteen gradient values for one block, four lanes at a time. This block puts
// those sixteen values into the record's `g` field, at ADR-049's offset, for every block of a tensor.
//
// WHY IT IS ITS OWN BLOCK AND NOT PART OF A WRITER. The optimizer reads `g` out of a record and never asks where it came
// from (ADR-049). The gradient is produced by a machine that has just finished a reduction, and that machine's last act
// is a burst of four lanes over four clocks. Between the two there is exactly one thing to get right — sixteen values of
// forty-eight bits into twelve words of sixty-four — and it is the kind of thing that is wrong by one element silently.
// So it is a block with a bench, and the bench checks it against the same fixture the optimizer's bench reads.
//
// THE ENDIANNESS IS THE LAYOUT'S, NOT OURS. `g` is elements contiguous inside the field, field padded to a word: element i
// sits at bit `i*GW` of the record's `g` field. A block of sixteen fills twelve words exactly (16 x 48 = 768 = 12 x 64),
// so the padding is nought here and the arithmetic is a straight copy.
//
// FOUR BEATS A RECORD. A lane set is four elements; a block is sixteen; four clocks carry one record's gradient. The word
// count is what advances the address and the record count is what advances the stride — two counters, two names, because
// confusing them is fault 157 and it cost four blind runs.

`timescale 1ns/1ps

module grad_rec
  import fpg4_pkg::*;
#(
    parameter int unsigned N     = 16,
    parameter int unsigned GW    = 48,
    parameter int unsigned AW    = 32,
    parameter int unsigned LANES = 4
)(
    input  logic                 clk,
    input  logic                 clr,

    // ONE TENSOR. Every count and address is latched when `start` arrives, so a run acts on its own numbers only.
    input  logic                 start,
    input  logic                 stall,             // the DDR record master cannot take another record yet: freeze
    input  logic [AW-1:0]        base,              // the tensor's first record
    input  logic [AW-1:0]        stride,            // words from one record to the next
    input  logic [15:0]          nrec,              // blocks of sixteen values
    input  logic [15:0]          goff,              // the gradient's first word in this layout: 20 weight, 26 bias

    // THE REDUCTION'S ANSWERS. One beat is one lane set; four beats make a block.
    input  logic                 vld,
    input  logic [LANES*GW-1:0]  lane_g,

    output logic                 wr_en,
    output logic [AW-1:0]        wr_addr,
    output logic [63:0]          wr_data,

    output logic [15:0]          dbg_rec,
    output logic [3:0]           dbg_beat,
    output logic                 ready,      // the block is at a beat and will take one this clock
    output logic                 busy,
    output logic                 done
);

    localparam int NWORD = (N * GW) / 64;           // twelve words for sixteen values of forty-eight bits
    // Training records are sixteen values. For LANES <= 16 the take width is LANES and the writer takes N/LANES
    // beats. For LANES > 16 the engine produces a wider take; the record writer still assembles sixteen values from
    // the low slice until the stage-2 streamed training path replaces this fixed record interface.
    localparam int TAKEW = (LANES < N) ? LANES : N;
    localparam int BEATS = (LANES < N) ? (N / LANES) : 1;

    typedef enum logic [2:0] { S_IDLE, S_TAKE, S_SHOW, S_WRITE, S_NEXT, S_DONE } state_e;
    state_e state_q;

    logic [AW-1:0] base_q, stride_q;
    // NO MULTIPLY IN THE ADDRESS PATH. `base + rec * stride + goff + wcnt` grew a multiplier under MAX_DSP 0 and
    // became the worst path of build 3 (12 levels, 11.2 ns, `u_dw/wr_addr2 -> rec_mem ADDRARDADDR`). The record base
    // steps by `stride` once per record, and the word address steps by one per word, so `wr_addr` is a register.
    logic [AW-1:0] rec_base_q;
    logic [AW-1:0] addr_q;
    logic [15:0]   goff_q;
    logic [15:0]   nrec_q, rec_q;
    logic [3:0]    beat_q;
    logic [N*GW-1:0] hold_q;
    logic [3:0]    wcnt_q;
    logic [N*GW-1:0] hold_next;

    // Shift-register assembly: each take enters the high slice and the old data moves down one slice. After BEATS
    // takes slice0 is the first beat. No dynamic write index -> no 4-way write mux across 768 bits.
    generate
        if (TAKEW == N) begin : g_full
            assign hold_next = lane_g[N*GW-1:0];
        end else begin : g_part
            assign hold_next = {lane_g[TAKEW*GW-1:0], hold_q[N*GW-1:TAKEW*GW]};
        end
    endgenerate

    assign dbg_rec  = rec_q;
    assign dbg_beat = beat_q;
    assign busy     = (state_q != S_IDLE) && (state_q != S_DONE);
    // A CALLER MUST NOT PRESENT A BEAT THE BLOCK CANNOT TAKE. Twelve words go out between one record's last beat and the
    // next record's first, and a caller that presents during those clocks loses the beat and never knows.
    // While `stall` is high the block is frozen: no beat is taken and no word is written, and both hold their state.
    assign ready    = (state_q == S_TAKE) && !stall;

    always_ff @(posedge clk) begin
        if (clr) begin
            state_q  <= S_IDLE;
            base_q   <= '0;
            stride_q <= '0;
            goff_q   <= '0;
            nrec_q   <= '0;
            rec_q    <= '0;
            beat_q   <= '0;
            wcnt_q   <= '0;
            rec_base_q <= '0;
            addr_q   <= '0;
            hold_q   <= '0;
        end else begin
            // A NEW RUN STARTS FROM `done` AS WELL AS FROM IDLE. A block that only listens for `start` while idle runs
            // one tensor and hangs on the second, and the caller sees a bus that never becomes ready rather than an error.
            if (start && (state_q == S_IDLE || state_q == S_DONE)) begin
                base_q   <= base;
                stride_q <= stride;
                goff_q   <= goff;
                nrec_q   <= nrec;
                rec_q    <= '0;
                beat_q   <= '0;
                rec_base_q <= base;
                addr_q   <= base + AW'(goff);
                state_q  <= (nrec == '0) ? S_DONE : S_TAKE;
            end else if (stall && (state_q != S_IDLE) && (state_q != S_DONE)) begin
                // FROZEN BY THE RECORD MASTER. Placed after the start clause and before every transition, so a
                // stalled writer keeps its counters, its address and its place inside a record.
                state_q <= state_q;
            end else unique case (state_q)
                S_IDLE: begin
                    state_q <= S_IDLE;
                end
                // one lane set a clock: the sixteenth value is the last beat of the block
                S_TAKE: begin
                    if (vld) begin
                        hold_q <= hold_next;
                        if (beat_q == 4'(BEATS - 1)) begin
                            beat_q  <= '0;
                            wcnt_q  <= '0;
                            state_q <= S_SHOW;              // the last beat is in a REGISTER on the next clock (fault 149)
                        end else begin
                            beat_q <= beat_q + 4'(1);
                        end
                    end
                end
                S_SHOW: state_q <= S_WRITE;
                // twelve words: the count separates words, the record separates strides
                S_WRITE: begin
                    wcnt_q <= wcnt_q + 4'(1);
                    addr_q <= addr_q + AW'(1);
                    if (wcnt_q == 4'(NWORD - 1)) state_q <= S_NEXT;
                end
                S_NEXT: begin
                    if (rec_q + 16'(1) == nrec_q) begin
                        state_q <= S_DONE;
                    end else begin
                        rec_q      <= rec_q + 16'(1);
                        rec_base_q <= rec_base_q + stride_q;
                        addr_q     <= rec_base_q + stride_q + AW'(goff_q);
                        state_q    <= S_TAKE;
                    end
                end
                S_DONE: state_q <= S_DONE;
                default: state_q <= S_IDLE;
            endcase
        end
    end

    assign wr_en   = (state_q == S_WRITE) && !stall;
    assign wr_addr = addr_q;
    // Select the word by wcnt_q instead of shifting 768 bits every clock. The shift mux cost 569 LUT per
    // instance; the load now drives the register through its CE and the word mux is the only logic.
    assign wr_data = hold_q[{wcnt_q, 6'b0} +: 64];

    assign done    = (state_q == S_DONE);

endmodule
