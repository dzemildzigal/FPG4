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
// asks for one address, waits for the answer, and only then offers the four words. It is six clocks per address.
//
// THE NEXT REQUEST GOES OUT ON THE CLOCK THE LAST WORD OF THE PREVIOUS ADDRESS IS TAKEN. The four states are idle, ask,
// wait, send, and the ask state cost one whole clock between one address and the next: nothing was being waited for, the
// machine was just bying the pulse. Issuing it from `send` itself removes that clock and nothing else. It is deliberately
// NOT more than that: a request put out EARLIER than the last word would land its group in the collector while the
// collector might already be sealed for the encoder, and a refused group is four values thrown away. Measured on the
// wide join bench: the deeper version asks every four clocks and the collector refuses groups; this one asks every five.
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
    input  logic [15:0]             img_n,          // images the last run produced, zero means none
    input  logic [AW-1:0]           acc_words,      // addresses one image uses
    // WHERE THIS IMAGE'S ANSWERS ARE. The engine owns the region ring and hands the walk the base it wrote with, so the
    // rule that decides where an answer lives exists in one block and not two. In one layer mode the base is zero and the
    // walk is flat over the whole batch, which is what it always did.
    input  logic [AW-1:0]           base,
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
    // Group lane stream from out_path for LANES > 4. Each valid group carries four lanes, written as two
    // 64-bit pairs into a distributed FIFO and sent as two beats. A narrow build leaves these tied low.
    input  logic                    ser_valid,
    input  logic [7:0]              ser_idx,
    input  logic signed [ACC_W-1:0] ser_data[4],

    // the stream out. TWO WORDS PER BEAT, because the DMA's S2MM stream is sixty four bits wide: with a thirty two bit
    // port the four words of one address took four clocks and the port carried half of what the channel can take. The low
    // half of the beat is the lower lane, so the byte order in memory is exactly what a thirty two bit channel wrote and
    // the software comparison does not change.
    output logic                    m_valid,
    output logic [63:0]             m_data,
    output logic                    m_last,
    input  logic                    m_ready,

    output logic                    busy,
    output logic [31:0]             sent,           // words sent since `clr`, for the register file
    // CLOCKS SPENT WAITING FOR THE ENCODER. Build 61 measured the read out at 102 us with the encoder on and 77 us with
    // it off, and 25 us of that had no cause: no group was refused, so no number in the design could say whether the
    // wait was real or a measurement artefact. This counter is the cause. A stall costs exactly one of these clocks per
    // clock it holds, so `stalls` times 10 ns is the time the encoder took away from the read out, and nothing else.
    output logic [31:0]             stalls,
    // THE WALK'S OWN CLOCKS SINCE `clr`. The run measures about 250 idle clocks an image, and the plan aimed at them on the
    // strength of a model that said the walk is 175 of them. A first reading of the descriptors said eleven addresses and
    // not thirty five, and this counter was added to settle it. `tb_board_path` settled it first: the walk is 199 clocks,
    // 16 + 16 + 3 addresses (`rtl-plan` 5.71 outcome, fault 45). The counter stays because it is the board's own reading.
    output logic [31:0]             clocks_busy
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
    logic [15:0]        left;             // images still to walk, a counter and not a product
    localparam int unsigned LIDXW = (LANES > 2) ? $clog2(LANES) : 1;
    localparam int unsigned NPAIR = (LANES >= 2) ? (LANES / 2) : 1;
    localparam int unsigned PIDXW = (NPAIR > 1) ? $clog2(NPAIR) : 1;
    localparam int unsigned PBUF_N = (LANES > 4) ? NPAIR : (2 * NPAIR);
    localparam int unsigned PBUF_B1 = (LANES > 4) ? 0 : NPAIR;
    logic [LIDXW-1:0]   lane;             // which word pair is on the stream
    // THE SECOND ANSWER SLOT. One request goes out while the previous address is still being sent, so its answer arrives
    // before there is a send path free for it. `ans` holds it, and `req_out` says one request is in the air so a second
    // is never asked for on top of it.
    logic               pending, req_out, o_valid_d;
    logic               send_bank;        // which bank is on the stream; the other receives the next answer
    // At LANES > 4 the group out_path takes LANES/4 clocks to answer and the sender takes
    // LANES/2 beats. The next answer can land while the previous send is still running; a
    // pending flag marks one completed next answer in the FIFO.
    logic [63:0]        pbuf[0:PBUF_N-1];
    // WIDE GROUP FIFO. Each entry holds four lanes (two 64-bit beats); LANES/2 entries hold two addresses.
    // Read and write pointers wrap at LANES/2 (a power of two for the lane counts built).
    localparam int unsigned FDEPTH = (LANES > 4) ? (LANES / 2) : 1;
    (* ram_style = "distributed" *) logic [127:0] fifo[0:FDEPTH-1];
    logic [127:0]      fifo_rd;
    logic [LIDXW-1:0]  wr_ptr, rd_ptr;
    logic               early_now, load_wait, load_any;
    logic               load_bank0, load_bank1;
    // THE ADDRESS THAT BELONGS TO THE ANSWER ON ITS WAY, WHICH IS NOT THE ADDRESS BEING SENT. `o_addr_in` feeds the bias
    // adder, and the bias must be the one for the answer `out_path` is producing right now. Once a request is in the air
    // while the previous words are still going out, those two addresses are different: measured on the narrow join bench,
    // every logit was off by a few counts because each answer wore its neighbour's bias.
    logic [AW-1:0]      req_in;
    logic [23:0]        sent_q;
    logic [15:0]        stalls_q;
    logic [15:0]        busy_q;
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
    // THE LAST BEAT OF AN ADDRESS, which is lane two now and not lane three: two words leave on every beat, so an
    // address is two beats and the walk ends on the second of them. Left at `LANES - 1` the walk never ended: measured,
    // `tlast` never rose, the walker stayed busy, and it asked for one address more than the walk had.
    wire last_beat = (lane == LIDXW'(LANES - 2));
    assign walk_end  = last_beat && last_addr && (left == 16'd1);
    // A WALK ENDS THE BATCH WHEN IT IS ASKED TO, so a batch of B images raises `tlast` once and not once per image.
    assign last_word = walk_end && last_packet;

    // A WORD IS THE LOW THIRTY TWO BITS of one accumulator. The sign is carried by bit thirty one, because the
    // accumulator is narrower than the answer needs and the software sign extends it exactly as it does today.
    // THE BEAT IS TWO WORDS, and the low half is the lower lane: a sixty four bit write of {word1, word0} lands word0 at
    // the lower address on a little endian bus, which is the order the thirty two bit channel produced byte for byte.
    // TWO BANKS OF 64-BIT BEATS, ONE STREAM MUX. Pair p of a bank is {lane 2p+1, lane 2p}; the bank writes
    // fixed slices of o_data. The stream index is {send_bank, pair}, so one mux selects the current beat.
    logic [PIDXW-1:0] pair_idx;
    logic [LIDXW-1:0] stream_idx;
    assign pair_idx   = PIDXW'(lane >> 1);
    assign stream_idx = send_bank ? LIDXW'(int'(NPAIR) + int'(pair_idx)) : LIDXW'(pair_idx);
    wire [LIDXW-1:0] mux_idx = stream_idx;
    assign fifo_rd = fifo[int'(rd_ptr)];
    assign m_data     = (LANES > 4) ? (lane[1] ? fifo_rd[127:64] : fifo_rd[63:0]) : pbuf[int'(mux_idx)];

    // `tlast` IS COMBINATIONAL, BECAUSE IT MUST BE TRUE ON THE SAME CLOCK AS THE WORD IT MARKS. Registered, it rose one
    // clock after the final word, which is the clock `m_valid` had already gone low, so the DMA channel never saw a last
    // beat and the transfer never completed. `m_valid` is the register; the marking is not.
    assign m_last = m_valid && last_word;

    assign early_now  = o_valid && !o_valid_d && (st != WAIT);
    assign load_wait  = (st == WAIT) && o_valid;
    assign load_any   = early_now || load_wait;
    assign load_bank0 = load_any && send_bank;
    assign load_bank1 = load_any && !send_bank;
    // For LANES > 4 the serial FIFO carries the data and the old register bank is unused.
    wire load_eff0 = (LANES > 4) ? 1'b0 : load_bank0;
    wire load_eff1 = (LANES > 4) ? 1'b0 : load_bank1;

    always_ff @(posedge clk) begin
        if (clr) begin
            st     <= IDLE;
            addr   <= '0;
            words  <= '0;
            w_left <= AW'(1);
            left   <= 16'd1;
            lane   <= '0;
            req_in <= '0;
            pending <= 1'b0;
            send_bank <= 1'b0;
            req_out <= 1'b0;
            o_valid_d <= 1'b0;
            o_req  <= 1'b0;
            o_addr <= '0;
            addr_in <= '0;
            m_valid <= 1'b0;
            last_packet <= 1'b1;
            sent_q  <= 24'd0;
            stalls_q <= 16'd0;
            // `busy_q` IS NOT CLEARED HERE. It has its own block below, and a register written by two `always_ff` blocks
            // is fault 38: the synthesiser refuses it with MDRV-1 after the whole gate has passed. `check_drivers.py`
            // named this line the first time it ran.
        end else begin
            o_req <= 1'b0;                       // it is a one clock pulse, so it is cleared every clock and set below
            // AN ANSWER THAT ARRIVES WHILE THE SEND PATH IS BUSY IS KEPT IN THE OTHER BANK, NOT LOST.
            // Only one request is ever in the air, so one pending bank is enough.
            o_valid_d <= o_valid;
            if (early_now) begin
                if ((LANES <= 4) || (st == SEND)) pending <= 1'b1;
                req_out <= 1'b0;
            end
            case (st)
                IDLE: begin
                    m_valid <= 1'b0;
                    // `img_n` of zero would mean no images, so it means one, the same rule the engine uses.
                    if (start) begin
                        pending <= 1'b0;
                        send_bank <= 1'b0;
                        req_out <= 1'b0;
                        words  <= acc_words;
                        w_left <= acc_words;
                        left   <= (img_n == 16'd0) ? 16'd1 : img_n;
                        addr  <= base;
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
                        req_in <= addr_in;
                        st     <= WAIT;
                    end else begin
                        stalls_q <= stalls_q + 16'd1;   // one clock held, one count
                    end
                end

                WAIT: begin
                    if (o_valid) begin
                        lane       <= '0;
                        m_valid    <= 1'b1;      // offered on the very next clock, not two clocks later
                        req_out    <= 1'b0;
                        pending    <= 1'b0;
                        send_bank  <= ~send_bank; // the bank loaded by load_bank0/load_bank1
                        st         <= SEND;
                    end
                end

                SEND: begin
                    m_valid <= 1'b1;
                    // THE WORD IS TAKEN WHEN BOTH SIDES AGREE, AND `m_valid` MUST BE PART OF THAT TEST. It was not,
                    // and the lane advanced on the first clock of SEND, one clock before `m_valid` rose, so lane zero of
                    // every address was skipped and the words were shifted by one: the bench read 1, 2, 3, 11, 12, 13
                    // where it wanted 0, 1, 2, 3, 10, 11. Fifty two words sent where sixty were due.
                    if (m_valid && m_ready) begin
                        // TWO WORDS LEAVE ON EVERY BEAT NOW, so the counter that the register file reports counts words
                        // and not beats. A reading that silently halved would look like a lost half of the run.
                        sent_q <= sent_q + 24'd2;
                        if (last_beat) begin
                            m_valid <= 1'b0;
                            lane    <= '0;
                            if (walk_end) st <= IDLE;
                            else begin
                                addr  <= addr + 1'b1;      // flat, across every image
                                if (last_addr) begin
                                    addr_in <= '0;          // back to the first address of the next image
                                    w_left <= words;
                                    left   <= left - 16'd1;
                                end else begin
                                    addr_in <= addr_in + 1'b1;
                                    w_left <= w_left - 1'b1;
                                end
                                // THE NEXT GROUP IS ALREADY IN HAND WHEN THE PREVIOUS ONE FINISHED, so the send path
                                // never goes idle between two addresses. The other bank holds it.
                                if (pending || early_now) begin
                                    send_bank <= ~send_bank;
                                    pending   <= 1'b0;
                                    m_valid   <= 1'b1;
                                end else if (req_out) begin
                                    // A REQUEST IS IN THE AIR, so the answer is coming: wait for it.
                                    st <= WAIT;
                                end else begin
                                    // NOTHING WAS ASKED FOR, because the encoder refused the early request. Waiting here
                                    // would wait forever: measured on the wide join bench, the walk stopped half way
                                    // through the sixteen address layer with nothing in the air.
                                    st <= ASK;
                                end
                            end
                        end else begin
                            // ONE REQUEST WHILE THE SEND PATH IS STILL SENDING. It goes out as soon as the collector
                            // has a free buffer. The old condition tested only lane zero; with a double-buffered
                            // collector a stall can clear in the middle of the 32-beat wide send, so retry on every
                            // non-last beat until the request is accepted.
                            if (!req_out && !pending && !early_now && !stall && !(last_addr && left == 16'd1)) begin
                                o_req   <= 1'b1;
                                o_addr  <= addr + 1'b1;
                                req_in  <= last_addr ? {AW{1'b0}} : (addr_in + 1'b1);
                                req_out <= 1'b1;
                            end
                            // TWO WORDS A BEAT, so the lane index steps by two: nought, then two, then the address is
                            // done. The early request for the next address still goes out on the first beat, which is
                            // where it always went.
                            lane <= lane + LIDXW'(2);
                        end
                    end
                end

                default: st <= IDLE;
            endcase
        end
    end

    assign o_addr_in = req_in;
    assign busy  = (st != IDLE);

    // THE WIDE GROUP FIFO. One serial group carries four lanes and writes two 64-bit pairs. The stream
    // emits the low pair on the first beat and the high pair on the second beat, so the read pointer advances
    // only after the high pair is taken.
    always_ff @(posedge clk) begin
        if (clr) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
        end else if (start && (st == IDLE)) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
        end else if (LANES > 4) begin
            if (ser_valid) begin
                fifo[int'(wr_ptr)] <= { {ser_data[3][31:0], ser_data[2][31:0]},
                                        {ser_data[1][31:0], ser_data[0][31:0]} };
                if (int'(wr_ptr) == int'(FDEPTH - 1)) wr_ptr <= '0;
                else                                  wr_ptr <= wr_ptr + 1'b1;
            end
            if ((st == SEND) && m_valid && m_ready && lane[1]) begin
                if (int'(rd_ptr) == int'(FDEPTH - 1)) rd_ptr <= '0;
                else                                  rd_ptr <= rd_ptr + 1'b1;
            end
        end
    end

    // THE ANSWER BUFFER. Each beat loads from fixed slices of o_data. LANES <= 4 keeps two banks.
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < PBUF_N; k++) pbuf[k] <= '0;
        end else begin
            if (load_eff0) begin
                for (int p = 0; p < NPAIR; p++)
                    pbuf[p] <= {o_data[2*p + 1][31:0], o_data[2*p][31:0]};
            end
            if (load_eff1) begin
                for (int p = 0; p < NPAIR; p++)
                    pbuf[PBUF_B1 + p] <= {o_data[2*p + 1][31:0], o_data[2*p][31:0]};
            end
        end
    end

    // ONE COUNT PER CLOCK THE WALK IS NOT IDLE, which is exactly the window the overlap can steal back.
    always_ff @(posedge clk) begin
        if (clr)                 busy_q <= 16'd0;
        else if (st != IDLE)     busy_q <= busy_q + 16'd1;
    end
    assign clocks_busy = {16'd0, busy_q};
    assign sent   = {8'd0, sent_q};
    assign stalls = {16'd0, stalls_q};

endmodule
