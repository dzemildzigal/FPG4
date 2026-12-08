// out_stream.sv
//
// One building block: it walks the accumulator store and pushes every answer out on an AXI-Stream.
//
// WHY THIS BLOCK EXISTS. Until now the processing system read the answers one word at a time: it wrote an address to
// `OUT_SEL` and then read four registers, and it did that two thousand and forty eight times. Measured on silicon, one
// read of a register costs about fifteen microseconds through PYNQ, and the whole read out cost twenty three point seven
// milliseconds against two point five milliseconds of compute. This block hands the same two thousand and forty eight
// words to a DMA channel in twenty microseconds, so the read out stops being the cost.
//
// WHAT ONE WORD IS. The engine's `out_path` produces four accumulators per address, one per lane. The processing system
// was reading the LOW THIRTY TWO BITS of each, and this block sends exactly the same thing, so the model answer and the
// comparison do not change. The four words go out in lane order, then the next address.
//
// WHY IT IS PACED BY `req` AND NOT BY A READY. `out_path` takes a request pulse and answers two clocks later. The walker
// therefore asks for one address, waits for the answer, and only then offers the four words. It is six clocks per address
// and that is thirty microseconds for a whole run of images, which is not the limit anywhere.
//
// `tlast` MARKS THE LAST WORD OF THE LAST IMAGE, so the DMA channel closes the transfer on it and the software can wait
// for one completion instead of counting words.
`timescale 1ns/1ps

module out_stream
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 11,
    parameter int unsigned LANES = 4
)(
    input  logic                    clk,
    input  logic                    clr,
    // THE NAME IS `stall` AND NOT `hold`, BECAUSE THIS FILE ALREADY HAS A `hold` ARRAY: the four answers it keeps while
    // they are sent. Adding a port called `hold` made every use of the array a port read and the synthesis failed on
    // eight lines at once. My fault for naming a new port without reading the file.
    input  logic                    stall,          // the encoder cannot take another group yet
    input  logic                    start,          // one clock pulse: stream `img_n * acc_words` addresses
    input  logic [7:0]              img_n,          // images the last run produced, zero means none
    input  logic [AW-1:0]           acc_words,      // addresses one image uses
    // DOES THIS WALK END THE TRANSFER. `tlast` marks the last word of the last image of the batch, and only that word
    // may carry it. Model mode walks ONE IMAGE PER LAYER, so the walk that ends the batch is the last layer's walk of
    // the last image: `fwd_top` knows which one that is and says so here, and this block latches it at `start` so the
    // answer cannot change under the walk it belongs to.
    input  logic                    ends_packet,
    // BACK PRESSURE FROM THE ENCODER. The collector holds one block and refuses a group while the encoder is busy, so a
    // walk that never waits loses half its groups: measured on silicon, 256 of 512 groups accepted and 1,024 values
    // dropped. While `stall` is high this block keeps its address and asks again later. It costs one clock per block and
    // nothing at all when the encoder is off, because `stall` is zero then.

    // the read channel, shared with the register poke path. `fwd_top` decides who owns it.
    output logic                    o_req,
    output logic [AW-1:0]           o_addr,
    // THE ADDRESS INSIDE THE IMAGE, the same walk with the image boundary taken out. A batch reads addresses flat across
    // every image, and anything that belongs to ONE image - the bias, and nothing else today - must not see the flat one.
    output logic [AW-1:0]           o_addr_in,
    input  logic                    o_valid,
    input  logic signed [ACC_W-1:0] o_data[LANES],

    // the stream out
    output logic                    m_valid,
    output logic [31:0]             m_data,
    output logic                    m_last,
    input  logic                    m_ready,

    output logic                    busy,
    output logic [31:0]             sent,           // words sent since `clr`, for the register file
    // CLOCKS SPENT WAITING FOR THE ENCODER. Build 61 measured the read out at 102 us with the encoder on and 77 us with
    // it off, and 25 us of that had no cause: no group was refused, so no number in the design could say whether the
    // wait was real or a measurement artefact. This counter is the cause. A stall costs exactly one of these clocks per
    // clock it holds, so `stalls` times 10 ns is the time the encoder took away from the read out, and nothing else.
    output logic [31:0]             stalls
);

    // ------------------------------------------------------------------ the state
    typedef enum logic [1:0] {
        IDLE  = 2'd0,        // waiting for `start`
        ASK   = 2'd1,        // one request pulse for `addr`
        WAIT  = 2'd2,        // the read channel is answering
        SEND  = 2'd3         // pushing this address's four words out
    } state_e;

    state_e             st;
    logic [AW-1:0]      addr;             // the address being read, flat across the whole batch
    logic [AW-1:0]      addr_in;          // and the same walk with the image boundary taken out
    logic [AW-1:0]      words;            // addresses one image uses, latched at start
    logic [AW-1:0]      w_left;           // addresses left in this image
    logic [7:0]         left;             // images still to walk, a counter and not a product
    logic [1:0]         lane;             // which of the four words is on the stream
    logic signed [ACC_W-1:0] hold[LANES]; // the answer, held while it is sent
    logic [31:0]        sent_q;
    logic [31:0]        stalls_q;
    logic               last_packet;      // this walk ends the transfer, latched at `start`

    // NO MULTIPLY IN THIS BLOCK. `img_n * acc_words` is two variables, so the synthesiser built a DSP48 for it and the
    // area report read one digital signal processor where the rule is zero. A counter per image removes it, and the
    // comparison is then against a register that already exists.
    // THE ADDRESS IS FLAT AND NEVER RESETS, because the store holds every image one after another: image i starts at
    // address i * acc_words. A per image counter that reset the address walked the same four addresses three times and
    // the bench read 0 where it wanted 50. Two counters, `w_left` inside the image and `left` across images, give the
    // flat address without a multiply.
    logic last_addr, walk_end, last_word;
    assign last_addr = (w_left == AW'(1));
    // TWO DIFFERENT QUESTIONS, AND FOLDING THEM INTO ONE ENDED A WALK NOWHERE. `walk_end` says this address is the last
    // of the walk, and it is what returns the machine to idle. `last_word` says the last beat of the TRANSFER, and it is
    // only true when this walk is the one that ends the packet. A walk that does not end the packet still has to stop:
    // measured, the walk ran forever, `ro_sent` reached eighty seven thousand words and the boundary never went quiet.
    assign walk_end  = (lane == 2'(LANES - 1)) && last_addr && (left == 8'd1);
    // A WALK ENDS THE BATCH WHEN IT IS ASKED TO, so a batch of B images raises `tlast` once and not once per image.
    assign last_word = walk_end && last_packet;

    // A WORD IS THE LOW THIRTY TWO BITS of one accumulator. The sign is carried by bit thirty one, because the
    // accumulator is narrower than the answer needs and the software sign extends it exactly as it does today.
    assign m_data = hold[lane][31:0];

    // `tlast` IS COMBINATIONAL, BECAUSE IT MUST BE TRUE ON THE SAME CLOCK AS THE WORD IT MARKS. Registered, it rose one
    // clock after the final word, which is the clock `m_valid` had already gone low, so the DMA channel never saw a last
    // beat and the transfer never completed. `m_valid` is the register; the marking is not.
    assign m_last = m_valid && last_word;

    always_ff @(posedge clk) begin
        if (clr) begin
            st     <= IDLE;
            addr   <= '0;
            words  <= '0;
            w_left <= AW'(1);
            left   <= 8'd1;
            lane   <= '0;
            o_req  <= 1'b0;
            o_addr <= '0;
            addr_in <= '0;
            m_valid <= 1'b0;
            last_packet <= 1'b1;
            sent_q  <= 32'd0;
            stalls_q <= 32'd0;
            for (int k = 0; k < LANES; k++) hold[k] <= '0;
        end else begin
            o_req <= 1'b0;                       // it is a one clock pulse, so it is cleared every clock and set below
            case (st)
                IDLE: begin
                    m_valid <= 1'b0;
                    // `img_n` of zero would mean no images, so it means one, the same rule the engine uses.
                    if (start) begin
                        words  <= acc_words;
                        w_left <= acc_words;
                        left   <= (img_n == 8'd0) ? 8'd1 : img_n;
                        addr  <= '0;
                        addr_in <= '0;
                        lane  <= '0;
                        last_packet <= ends_packet;
                        st    <= ASK;
                    end
                end

                ASK: begin
                    // IT WAITS HERE RATHER THAN DROPPING THE ADDRESS. `addr` does not move until the request is issued, so
                    // holding costs the encoder's busy time and nothing else.
                    if (!stall) begin
                        o_req  <= 1'b1;
                        o_addr <= addr;
                        st     <= WAIT;
                    end else begin
                        stalls_q <= stalls_q + 32'd1;   // one clock held, one count
                    end
                end

                WAIT: begin
                    if (o_valid) begin
                        for (int k = 0; k < LANES; k++) hold[k] <= o_data[k];
                        lane    <= '0;
                        m_valid <= 1'b1;         // offered on the very next clock, not two clocks later
                        st      <= SEND;
                    end
                end

                SEND: begin
                    m_valid <= 1'b1;
                    // THE WORD IS TAKEN WHEN BOTH SIDES AGREE, AND `m_valid` MUST BE PART OF THAT TEST. It was not,
                    // and the lane advanced on the first clock of SEND, one clock before `m_valid` rose, so lane zero of
                    // every address was skipped and the words were shifted by one: the bench read 1, 2, 3, 11, 12, 13
                    // where it wanted 0, 1, 2, 3, 10, 11. Fifty two words sent where sixty were due.
                    if (m_valid && m_ready) begin
                        sent_q <= sent_q + 32'd1;
                        if (lane == 2'(LANES - 1)) begin
                            m_valid <= 1'b0;
                            lane    <= '0;
                            if (walk_end) st <= IDLE;
                            else begin
                                st    <= ASK;
                                addr  <= addr + 1'b1;      // flat, across every image
                                if (last_addr) begin
                                    addr_in <= '0;          // back to the first address of the next image
                                    w_left <= words;
                                    left   <= left - 8'd1;
                                end else begin
                                    addr_in <= addr_in + 1'b1;
                                    w_left <= w_left - 1'b1;
                                end
                            end
                        end else begin
                            lane <= lane + 2'd1;
                        end
                    end
                end

                default: st <= IDLE;
            endcase
        end
    end

    assign o_addr_in = addr_in;
    assign busy  = (st != IDLE);
    assign sent   = sent_q;
    assign stalls = stalls_q;

endmodule
