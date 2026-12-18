// axil_regs.sv
//
// One building block: the register file the processing system writes and reads with AXI4-Lite.
//
// WHY THIS EXISTS. `fwd_engine` has plain ports. The processing system cannot reach a plain port. It reaches an
// address, an address reaches this block, and this block drives the engine's ports. That is the whole job.
//
// WHAT AXI4-LITE IS, in the fewest words that are true. Five channels, each with a valid and a ready wire:
//   AW write address   W write data   B write response   AR read address   R read data and response
// A transfer happens on a clock when its valid and its ready are both high. This slave takes one outstanding
// write and one outstanding read, which the specification allows and the processing system waits for.
//
// THE REGISTER MAP, sixteen words inside a 64 byte window:
//
//   0x00  ID        read   the constant 0x46504734, the four letters FPG4, so a driver can see what it found
//   0x04  CTRL      write  bit 0 starts a run, bit 1 clears
//   0x08  STATUS    read   bit 0 busy, bit 1 done, bit 2 an accumulator write was seen
//   0x0C  D_KB      write  blocks along the reduction axis
//   0x10  D_N       write  outputs in this layer
//   0x14  D_M       write  rows
//   0x18  D_AC_BASE write  first activation block address
//   0x1C  D_WC_BASE write  first weight block address
//   0x20  D_P_EXP   write  the layer's point, SIGNED, low nine bits
//   0x24  DESC_IDX  write  bits [3:0] which descriptor entry, bits [5:4] which of its three words
//   0x28  DESC_DATA write  one word of that entry. These two were the store poke, retired by `axis_block_asm`
//   0x2C  FIRES     read   how many times the lanes were told to add
//   0x30  OUT_SEL   write  which accumulator word to read, and writing it asks the engine for it
//   0x34  OUT0      read   accumulator lane 0, low 32 bits
//   0x38  OUT1      read   accumulator lane 1
//   0x3C  OUT2      read   accumulator lane 2
//   0x40  OUT3      read   accumulator lane 3
//   0x44  PHASE     read   which of the six sequencer phases is running, for a stall
//   0xE8  ENC_BASE  write  where the first encoded block is written in the tile memory
//   0xEC  ENC_BLOCKS read  how many blocks the encoder has finished
//   0xF0  ENC_FLAGS read   bit 0 a block is waiting to be written, bits 15:8 blocks that clipped, bits 23:16 values dropped
//   0x90  RO_STALLS read  clocks the read out held its address because the encoder was busy
//   0xF4  ENC_DROPS read   the drop counter at full width. The eight bits in ENC_FLAGS truncate, and the first board run
//                          read thirty three where the truth was unknown
//   0xF8  ENC_GROUPS read  how many groups the collector accepted, so a block shortfall names its cause
//   0xFC  ENC_LOST  read   blocks the encoder finished while the previous one was still unwritten
//
// THE ADDRESS PORT IS SEVEN BITS because 0x40 and 0x44 are above the sixteen word window. It was six bits, and the
// consequence on silicon was that a read of 0x40 arrived as 0x00 and returned the identifier register.
//
// WHY THE POINT IS A REGISTER. It is written once per layer and used a thousand times per layer, so a register costs
// one address and nothing else. In `lane.sv` the point is a SUBTRACT and not a shift amount, so a runtime value
// costs the subtractor that is already in the design and no throughput at all.
`timescale 1ns/1ps

module axil_regs
  import fpg4_pkg::*;
#(
    parameter int unsigned AW = 8,
    parameter int unsigned LANES = 4
)(
    input  logic        clk,
    input  logic        clr,

    input  logic [7:0]  s_axil_awaddr,
    // PROT IS MAPPED BUT UNUSED. The standard calls it the protection type and it marks a privileged or secure
    // access. This slave has one address space and one page, so there is nothing to protect and the bits are dropped.
    input  logic [2:0]  s_axil_awprot,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [7:0]  s_axil_araddr,
    input  logic [2:0]  s_axil_arprot,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready,

    output logic [7:0]  d_kb,
    output logic [7:0]  d_n,
    output logic [7:0]  d_m,
    output logic [AW-1:0] d_ac_base,
    output logic [AW-1:0] d_wc_base,
    output logic signed [8:0] d_p_exp,
    output logic        start,
    output logic        relu_en,     // CTRL bit 2, the run time activation choice
    output logic        enc_en,      // CTRL bit 3, gather sixteen answers and encode them
    output logic        enc_up,      // CTRL bit 4, the scale rule. ADR-032
    output logic [AW-1:0] enc_base,  // 0xE8, where the encoded blocks go
    input  logic [31:0] enc_blocks,  // 0xEC
    input  logic [31:0] enc_clips,
    input  logic [31:0] enc_drops,
    input  logic [31:0] enc_groups,
    input  logic [31:0] enc_lost,
    input  logic [31:0] ro_stalls,
    input  logic        enc_pend_w,  // is a finished block waiting for the write port
    input  logic        acc_over,    // sticky, the batch does not fit the accumulator store: `0xF0` bit 1
    input  logic [31:0] ro_clocks_busy,  // clocks the read out walk itself spent: `0x98`
    output logic        eng_clr,
    input  logic        busy,
    input  logic        done,
    input  logic        acc_we_seen,
    input  logic [7:0]  fires,
    input  logic [2:0]  phase,      // the sequencer phase, so a stall has an address

    output logic        st_we,
    output logic [AW-1:0] st_addr,
    output logic [31:0] st_data,

    // THE READ OUT STREAM. `ro_go` is a one clock pulse from a write to 0xDC. `ro_busy` and `ro_sent` come back at
    // 0xE0 and 0xE4, so the software can tell a finished stream from one that is still walking the store.
    output logic        ro_go,
    input  logic        ro_busy,
    input  logic [31:0] ro_sent,

    output logic        o_req,
    output logic [AW-1:0] o_addr,
    input  logic signed [ACC_W-1:0] o_data[LANES],
    input  logic                    o_valid,
    input  logic [31:0]             words_loaded,
    input  logic [31:0]             st_pulses,
    input  logic [31:0]             acc_bytes,
    input  logic [71:0]             dbg_word,
    input  logic signed [ACC_W-1:0] raw_acc,
    input  logic [31:0]             fires32,
    input  logic [31:0]             acc_stats,
    input  logic [31:0]             busy_cycles,
    input  logic [31:0]             wr_pulses,
    input  logic [31:0]             first_fire,
    input  logic [31:0]             bridge_bytes,
    input  logic [31:0]             tick_eng,
    input  logic [31:0]             tick_top,
    input  logic [31:0]             wl_cycles,
    input  logic [31:0]             wl_tuples,
    input  logic [7:0]              start_pulses,
    input  logic [7:0]              clr_pulses,
    output logic [AW-1:0]           dbg_addr,
    output logic                    dbg_req,

    // the bias, four accumulators at a time, written by the processing system before a layer runs
    // THE RING DESCRIPTOR. The base of window zero, the blocks in one window, and how many windows the ring holds.
    // Zero windows means the bridge free runs, which is how a store load still loads.
    output logic [AW-1:0]           win_base,
    output logic [AW-1:0]           win_blk,
    output logic [4:0]              win_n,
    // SIXTEEN BITS, AND THE EIGHT THAT WERE HERE SET THE BATCH SIZE OF EVERY RUN. One activation image is 833 bytes of
    // stream, so a run of the whole MNIST test set needs an image count of ten thousand, and eight bits ends at two
    // hundred and fifty five. The count is a run's own description and not a wide field: sixty five thousand images is a
    // run of 786 thousand result words, so sixteen bits is the width the software can fill and the read out can empty.
    output logic [15:0]             img_n,       // images one start runs, zero or one means one
    output logic [AW-1:0]           acc_words,   // accumulator words one image uses
    input  logic [4:0]              win_credits,
    input  logic [4:0]              win_w,
    input  logic [15:0]             win_bcnt,
    input  logic [31:0]             wait_cycles,   // clocks the engine waited for the stream
    input  logic [31:0]             idle_cycles,   // clocks between two automatic runs
    input  logic [31:0]             noreq_cycles,  // the subset of those with nothing pending at all
    input  logic [31:0]             tick32,
    input  logic [31:0]             last_run_at,
    input  logic [31:0]             done_at,
    output logic                    bw_en,
    output logic [AW-1:0]           bw_addr,
    output logic signed [ACC_W-1:0] bw_data[LANES],
    // WIDE-LANE BIAS STREAM: one value per host write, so the flat bias memory needs
    // no LANES-wide register bank in this block.
    output logic                    bw_lane_we,
    output logic [AW-1:0]           bw_lane_addr,
    output logic [6:0]              bw_lane_idx,
    output logic signed [ACC_W-1:0] bw_lane_data,

    // ---------------------------------------------------------------- the per layer descriptor, section 5.62
    // THE TABLE IS FILLED THROUGH TWO ADDRESSES THAT WERE ALREADY THERE. The eight bit window is full, so the write
    // reuses 0x24 and 0x28: `0x28` was the store poke, which `axis_block_asm` retired, and `0x24` was the word it
    // loaded. Writing 0x24 says which entry and which of the three words, writing 0x28 hands over the thirty two bits.
    output logic                    model_en,    // CTRL bit 5: walk the whole model instead of one layer
    output logic                    desc_we,     // one clock wide, the word below is valid
    output logic [3:0]              desc_layer,  // which entry
    output logic [1:0]              desc_word,   // which of the four words: 0..3
    output logic [31:0]             desc_data,   // the word itself
    input  logic [3:0]              mlayer       // the layer now running, for the read back
);

    localparam logic [31:0] ID_VALUE = 32'h4650_4734;   // "FPG4"

    logic [31:0] regs[16];
    logic [AW-1:0] enc_base_r;   // 0xE8, a plain register and not one of the sixteen, because the window is full

    // ------------------------------------------------------------------ the two handshakes
    // The address and the data of a write arrive on two channels, so the slave holds whichever came first.
    logic        aw_held, w_held;
    logic [7:0]  aw_addr_q;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;

    // THE WRITE HAPPENS WHEN BOTH HALVES ARE PRESENT. This wire is declared before the block that reads it, because
    // SystemVerilog rejects a name used before its declaration: measured, `identifier 'do_write' is used before its
    // declaration`.
    wire do_write = aw_held && w_held;

    always_ff @(posedge clk) begin
        if (clr) begin
            aw_held  <= 1'b0;
            w_held   <= 1'b0;
            aw_addr_q <= '0;
            w_data_q <= '0;
            w_strb_q <= '0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin
                aw_held   <= 1'b1;
                aw_addr_q <= s_axil_awaddr;
            end
            if (s_axil_wvalid && s_axil_wready) begin
                w_held   <= 1'b1;
                w_data_q <= s_axil_wdata;
                w_strb_q <= s_axil_wstrb;
            end
            if (do_write) begin
                aw_held <= 1'b0;
                w_held  <= 1'b0;
            end
        end
    end

    assign s_axil_awready = !aw_held && !s_axil_bvalid;
    assign s_axil_wready  = !w_held  && !s_axil_bvalid;

    assign s_axil_bresp = 2'b00;                                 // OKAY, and there is no error path here, because
    assign s_axil_rresp = 2'b00;                                 // inventing one would hide a wrong address

    // ------------------------------------------------------------------ the register file and the two pulses
    logic st_pend, req_pend;

    // THE INSTRUMENT SITS WHERE THE DECODE IS. A write to 0x28 read back correctly from its register while a counter in
    // `fwd_top` stayed at zero, so the next question is whether `do_write` fires at all and what address it saw. These
    // two words answer it from inside the block that makes the decision.
    logic [31:0] dw_count;
    logic [7:0]  aw_last;

    // THE STORE READ BACK. Writing `0x5C` sets the block index and asks the engine for that one store word. The word
    // itself is read from the three registers above the window, because it is seventy two bits.
    logic [AW-1:0] dbg_addr_r;
    logic          dbg_pend;

    // THE BIAS HAS A PATH FROM THE PROCESSING SYSTEM. It was tied to zero in `fwd_top`, so a board run could never
    // reproduce the simulator's comparison: the engine's answer was the accumulator alone, and the vector file's
    // expected element is the accumulator plus the bias. Measured, every element differed by exactly its bias.
    logic                    bias_pend;
    logic [AW-1:0]           bias_addr_r;
    logic [6:0]              bias_lane_q;
    logic [31:0]             bias_lo_r;
    // THE RING DESCRIPTOR LIVES HERE, because the descriptor belongs to the register file and the bridge only reads it.
    // `win_n` zero means the bridge free runs, which is how a store load still loads.
    logic [AW-1:0]           win_base_r;
    logic [AW-1:0]           win_blk_r;
    logic [4:0]              win_n_r;
    logic [15:0]             img_n_r;
    logic [AW-1:0]           acc_words_r;
    logic                    ro_pend;
    logic signed [ACC_W-1:0] bias_d[LANES];

    always_ff @(posedge clk) begin
        if (clr) begin
            s_axil_bvalid <= 1'b0;
            st_pend       <= 1'b0;
            req_pend      <= 1'b0;
            dw_count  <= '0;
            aw_last   <= '0;
            dbg_addr_r <= '0;
            dbg_pend   <= 1'b0;
            bias_pend  <= 1'b0;
            bias_addr_r <= '0;
            bias_lane_q <= 7'd0;
            bias_lo_r   <= 32'd0;
            bw_lane_we   <= 1'b0;
            bw_lane_addr <= '0;
            bw_lane_idx  <= 7'd0;
            bw_lane_data <= '0;
            if (LANES <= 4) begin
                for (int k = 0; k < LANES; k++) bias_d[k] <= '0;
            end
            for (int i = 0; i < 16; i++) regs[i] <= '0;
            enc_base_r <= '0;
            // FIVE REGISTERS THAT WERE NEVER RESET, and silicon hid it for a year. `win_n_r` decides whether the bridge
            // free runs, so `s_ready` is a function of it; on silicon a flop powers up to nought and the store load works
            // before the driver writes the ring registers, which is exactly what `board/acc10k.py` relies on. In
            // simulation they are X, `s_ready` is X, and the byte assembler deadlocks on the third block. The bench is
            // right and the design was relying on power-up state: `rtl-plan` 5.72, fault 43.
            win_base_r  <= '0;
            win_blk_r   <= '0;
            win_n_r     <= '0;
            img_n_r     <= '0;
            acc_words_r <= '0;
        end else begin
            // BVALID IS HELD UNTIL BREADY. AXI requires it, and pulsing it for one clock drops the response
            // whenever the master is one cycle late. Measured on silicon: two of three hundred and seventy four store
            // writes completed, the store never filled, and every comparison read zero. The read channel already held
            // RVALID until RREADY; this is the same rule on the write channel.
            if (do_write)                                 s_axil_bvalid <= 1'b1;
            else if (s_axil_bvalid && s_axil_bready)       s_axil_bvalid <= 1'b0;
            st_pend       <= 1'b0;
            req_pend      <= 1'b0;
            dbg_pend      <= 1'b0;
            bias_pend     <= 1'b0;
            bw_lane_we    <= 1'b0;
            ro_pend       <= 1'b0;      // one clock wide, like `start`
            if (do_write) begin
                // BYTE STROBES ARE HONOURED, because a driver that writes one byte must not clear the other three.
                // THE REGISTER FILE IS SIXTY FOUR BYTES, SO ONLY THE LOW SIX ADDRESS BITS MAY REACH IT. The decode
                // used to test the top bit alone, and then 0x5C aliased onto 0x1C, so every debug read set D_WC_BASE
                // to the address it was reading. Measured on silicon: D_WC_BASE read 784 after one debug read, and the
                // next run computed with the wrong weight blocks.
                if (!aw_addr_q[7] && !aw_addr_q[6]) begin
                    for (int b = 0; b < 4; b++) begin
                        if (w_strb_q[b]) regs[aw_addr_q[5:2]][8*b+:8] <= w_data_q[8*b+:8];
                    end
                end
                // THE TWO PULSES. Writing the store data loads one store word, and writing the accumulator select
                // asks the engine for one output word. Each pulse is one clock wide and follows its write by one.
                dw_count <= dw_count + 32'd1;
                aw_last  <= aw_addr_q;
                st_pend    <= (aw_addr_q == 8'h28);
                req_pend   <= (aw_addr_q == 8'h30);
                dbg_addr_r <= w_data_q[AW-1:0];
                dbg_pend   <= (aw_addr_q == 8'h5C);
                // THE BIAS WINDOW. One address register, eight data registers, two per lane, and a write that pulses
                // the engine's bias strobe for one clock. Nothing else touches the bias store.
                if (aw_addr_q == 8'h80) begin bias_addr_r <= w_data_q[AW-1:0]; bias_lane_q <= 7'd0; end
                if (aw_addr_q == 8'hA4) bias_pend   <= 1'b1;
                // INDEXED BIAS STREAM (all lane counts): write word address, then (LO,HI) per lane. The last lane's
                // HI write pulses bw_en once, so all LANES bias values land in the store together.
                if (aw_addr_q == 8'h40) begin bias_addr_r <= w_data_q[AW-1:0]; bias_lane_q <= 7'd0; end
                if (aw_addr_q == 8'h44) begin
                    if (LANES <= 4) bias_d[int'(bias_lane_q)][31:0] <= w_data_q;
                    else            bias_lo_r <= w_data_q;
                end
                if (aw_addr_q == 8'h48) begin
                    if (LANES <= 4) begin
                        bias_d[int'(bias_lane_q)][ACC_W-1:32] <= w_data_q[15:0];
                        if (int'(bias_lane_q) + 1 >= int'(LANES)) begin
                            bias_lane_q <= 7'd0;
                            bias_pend   <= 1'b1;
                        end else begin
                            bias_lane_q <= bias_lane_q + 7'd1;
                        end
                    end else begin
                        // One flat-memory write per lane value. The AXI writes are
                        // far apart, so the next one cannot collide with this pulse.
                        bw_lane_we   <= 1'b1;
                        bw_lane_addr <= bias_addr_r;
                        bw_lane_idx  <= bias_lane_q;
                        bw_lane_data <= {w_data_q[15:0], bias_lo_r};
                        if (int'(bias_lane_q) + 1 >= int'(LANES)) bias_lane_q <= 7'd0;
                        else                                       bias_lane_q <= bias_lane_q + 7'd1;
                    end
                end
                // THE RING DESCRIPTOR IS WRITTEN BEFORE THE CLEAR, so the bridge resets straight into ring mode.
                if (aw_addr_q == 8'hAC) win_base_r <= w_data_q[AW-1:0];
                if (aw_addr_q == 8'hB0) win_blk_r  <= w_data_q[AW-1:0];
                if (aw_addr_q == 8'hB4) win_n_r    <= w_data_q[4:0];
                if (aw_addr_q == 8'hBC) img_n_r    <= w_data_q[15:0];
                if (aw_addr_q == 8'hC0) acc_words_r <= w_data_q[AW-1:0];
                if (aw_addr_q == 8'hDC) ro_pend     <= 1'b1;
                if (aw_addr_q == 8'hE8) enc_base_r  <= w_data_q[AW-1:0];
                if (LANES <= 4) begin
                    for (int k = 0; k < 4; k++) begin
                        if (k < LANES) begin
                            if (aw_addr_q == 8'h84 + 8'd8*k) bias_d[k][31:0]          <= w_data_q;
                            if (aw_addr_q == 8'h88 + 8'd8*k) bias_d[k][ACC_W-1:32]    <= w_data_q[15:0];
                        end
                    end
                end
            end else if (regs[1][0]) begin
                // START IS A COMMAND, NOT A LEVEL, SO IT CLEARS ITSELF. The processing system holds the bit high for
                // as long as it takes to issue the next write, which is microseconds, and the sequencer read that as
                // a fresh run every clock. Measured on silicon: one hundred and fifty six fires where the model gives
                // twelve, and every accumulator overwritten many times, so every output read near zero. One clock
                // later the bit is zero and the run happens once. `clr` stays a level on purpose: a reset held by
                // software is a reset.
                regs[1][0] <= 1'b0;
            end
        end
    end

    assign st_we    = st_pend;
    assign dbg_addr = dbg_addr_r;
    assign dbg_req  = dbg_pend;
    assign win_base = win_base_r;
    assign win_blk  = win_blk_r;
    assign win_n    = win_n_r;
    assign img_n    = img_n_r;
    assign acc_words = acc_words_r;
    assign bw_en    = (LANES <= 4) ? bias_pend : 1'b0;
    assign bw_addr  = bias_addr_r;
    generate
        if (LANES <= 4) begin : g_bw_narrow
            always_comb for (int k = 0; k < LANES; k++) bw_data[k] = bias_d[k];
        end else begin : g_bw_wide
            always_comb for (int k = 0; k < LANES; k++) bw_data[k] = '0;
        end
    endgenerate
    assign st_addr = regs[9][AW-1:0];
    assign st_data = w_data_q;

    assign ro_go   = ro_pend;

    assign o_req   = req_pend;
    assign o_addr  = regs[12][AW-1:0];
    assign enc_base = enc_base_r;

    assign start    = regs[1][0];                                // held, so a driver clears it or rewrites CTRL

    // LEVER EIGHT. `eng_clr` used to be `regs[1][1] | clr` straight out of the register, and that one net drove the
    // clear pin of every accumulator bank, every bias bank and every output register. Build 70 measured it as the
    // worst path in the design: 9.293 ns, of which 8.837 ns was ROUTE, at ZERO logic levels. A path with no logic is
    // a wiring problem, not an arithmetic problem, and one net cannot be made shorter when it has a thousand loads.
    //
    // So the clear gets its own register and the register is allowed to be copied. `max_fanout` tells synthesis to
    // build as many copies as it needs so that no copy carries more than 32 loads. Each copy is a separate net with
    // its own route, so no single net has to reach across the whole die. The clear is a level the driver holds, so
    // one clock of delay changes nothing it can see.
    //
    // LEVER NINE. Build 94 measured the cost of that fix and it was 9.313 ns, the worst path in the design: the CTRL
    // clear bit to one of the copies, with `fo=75` on ONE net and 8.857 ns of route on it and no logic at all. The
    // copies have to sit near their loads, their loads are spread over the whole die, so the net that feeds the copies
    // is as long as the die. Copying a register does not help when the net that FEEDS the copies is the long one.
    //
    // So the copies are fed by a tree and not by one net. Stage one is a small number of registers, each copied so
    // that the CTRL bit drives a handful of loads; stage two is the many copies, each fed by one of the stage one
    // registers. Every net in the tree is short. The cost is one more clock of latency on a signal the software holds
    // for microseconds, and no bench and no driver can see it: nothing in the tree has a timing requirement.
    //
    // `clr` stays inside the OR, so the AXI reset still clears the engine. It reaches the engine two clocks later than
    // the register write, and every bench drives `clr` for many clocks, so nothing waits on it.
    logic                     eng_clr_src;
    (* max_fanout = 12 *) logic eng_clr_m;
    (* max_fanout = 32 *) logic eng_clr_q;

    assign eng_clr_src = regs[1][1] | clr;

    always_ff @(posedge clk) eng_clr_m <= eng_clr_src;
    always_ff @(posedge clk) eng_clr_q <= eng_clr_m;

    assign eng_clr  = eng_clr_q;
    assign relu_en  = regs[1][2];                                // CTRL bit 2: activation on. Off is a plain GEMM
    assign enc_en   = regs[1][3];                                // CTRL bit 3: the encoder gathers and encodes
    assign enc_up   = regs[1][4];                                // CTRL bit 4: the scale rule of the encoder, ADR-032
    assign model_en = regs[1][5];                                // CTRL bit 5: run the whole model, one entry per layer

    // THE DESCRIPTOR WRITE PORT. `regs[9]` is the entry and the word, latched by the write to 0x24. The data is the word
    // that arrived with the write to 0x28, and `st_pend` is that write, one clock wide. So this costs two comparators
    // that were already there and no storage of its own.
    assign desc_layer = regs[9][3:0];
    assign desc_word  = regs[9][5:4];
    assign desc_data  = w_data_q;
    assign desc_we    = st_pend;

    assign d_kb      = regs[3][7:0];
    assign d_n       = regs[4][7:0];
    assign d_m       = regs[5][7:0];
    assign d_ac_base = regs[6][AW-1:0];
    assign d_wc_base = regs[7][AW-1:0];
    assign d_p_exp   = regs[8][8:0];

    // ------------------------------------------------------------------ the read channel
    assign s_axil_arready = !s_axil_rvalid;

    logic [7:0] ar_addr_q;

    // THE ACCUMULATOR ANSWER IS LATCHED, BECAUSE IT IS ONLY VALID FOR ONE CLOCK.
    //
    // The stores answer one clock after `o_req`, and `o_req` is a one clock pulse raised by the write to OUT_SEL. The
    // read mux used to expose the live `o_data` bus, so a read of OUT0 that happened even a few clocks later returned
    // whatever the bus held at that instant. Measured on silicon: minus one, minus five, then zeros, where the
    // simulator read 3749 and minus 39. The answer is latched here on `o_valid` and stays until the next request.
    logic signed [ACC_W-1:0] out_q[LANES];
    always_ff @(posedge clk) begin
        if (o_valid) begin
            for (int k = 0; k < LANES; k++) out_q[k] <= o_data[k];
        end
    end

    // THE PHASE IS REGISTERED BEFORE THE READ MUX. Read combinationally it ran from the sequencer's phase counter,
    // across the whole read mux, to the AXI read data port, and the block design measured minus 0.347 ns. A debug value
    // one clock stale is worth any amount of slack.
    logic [2:0] phase_q;
    always_ff @(posedge clk) phase_q <= phase;

    always_ff @(posedge clk) begin
        if (clr) begin
            s_axil_rvalid <= 1'b0;
            ar_addr_q     <= '0;
        end else if (s_axil_arvalid && s_axil_arready) begin
            ar_addr_q     <= s_axil_araddr;
            s_axil_rvalid <= 1'b1;
        end else if (s_axil_rready) begin
            s_axil_rvalid <= 1'b0;
        end
    end

    // THE READ MUX. Only the status word and the four accumulator words change without the processing system
    // writing them. Everything else is the register file itself.
    always_comb begin
        // THE TWO ADDRESSES ABOVE THE SIXTEEN WORD WINDOW ARE TESTED FIRST, ON THE FULL ADDRESS. Testing them after
        // the `[5:2]` cases was a fault, because 0x40 has bits [5:2] equal to zero and hit the identifier branch: the
        // read of lane 3 returned 0x46504734 on silicon. The same would have happened to 0x44.
        if      (ar_addr_q == 8'h40)      s_axil_rdata = out_q[3][31:0];
        // BITS [11:8] ARE THE LAYER NOW RUNNING. A model run is a loop, and without this word the only way to tell
        // which layer a stall belongs to is to guess.
        else if (ar_addr_q == 8'h44)      s_axil_rdata = {20'd0, mlayer, 5'd0, phase_q};
        // HOW MANY STORE WORDS THE BRIDGE HAS COUNTED. This is the number that says whether a load arrived at all,
        // and it is the first thing to read when the engine answers zero.
        else if (ar_addr_q == 8'h48)      s_axil_rdata = words_loaded;
        else if (ar_addr_q == 8'h4C)      s_axil_rdata = st_pulses;
        else if (ar_addr_q == 8'h50)      s_axil_rdata = acc_bytes;
        else if (ar_addr_q == 8'h54)      s_axil_rdata = dw_count;
        else if (ar_addr_q == 8'h58)      s_axil_rdata = {25'd0, aw_last};
        else if (ar_addr_q == 8'h5C)      s_axil_rdata = {{(32-AW){1'b0}}, dbg_addr_r};
        else if (ar_addr_q == 8'h60)      s_axil_rdata = dbg_word[31:0];
        else if (ar_addr_q == 8'h64)      s_axil_rdata = dbg_word[63:32];
        else if (ar_addr_q == 8'h68)      s_axil_rdata = {24'd0, dbg_word[71:64]};
        else if (ar_addr_q == 8'h6C)      s_axil_rdata = raw_acc[31:0];
        else if (ar_addr_q == 8'h70)      s_axil_rdata = {{(32-ACC_W+32){1'b0}}, raw_acc[ACC_W-1:32]};
        else if (ar_addr_q == 8'h74)      s_axil_rdata = acc_stats;
        else if (ar_addr_q == 8'hA8)      s_axil_rdata = busy_cycles;
        else if (ar_addr_q == 8'hC4)      s_axil_rdata = wait_cycles;
        else if (ar_addr_q == 8'hC8)      s_axil_rdata = idle_cycles;
        else if (ar_addr_q == 8'hCC)      s_axil_rdata = noreq_cycles;
        else if (ar_addr_q == 8'hD0)      s_axil_rdata = tick32;
        else if (ar_addr_q == 8'hD4)      s_axil_rdata = last_run_at;
        else if (ar_addr_q == 8'hD8)      s_axil_rdata = done_at;
        else if (ar_addr_q == 8'hE0)      s_axil_rdata = {ro_sent[15:0], 15'd0, ro_busy};
        else if (ar_addr_q == 8'hE4)      s_axil_rdata = ro_sent;
        // THE RING STATE IN ONE WORD: the windows waiting, the window being filled, and the blocks done in it. A
        // stalled byte count with zero credits says the stream stopped for flow control, not that it was lost.
        // [31:16] blocks done in the window being filled, [12:8] windows waiting, [4:0] the window being filled.
        else if (ar_addr_q == 8'hB8)      s_axil_rdata = {win_bcnt, 3'd0, win_credits, 3'd0, win_w};
        else if (ar_addr_q == 8'h78)      s_axil_rdata = {clr_pulses, start_pulses, tick_eng[7:0], tick_top[7:0]};
        else if (ar_addr_q == 8'h7C)      s_axil_rdata = first_fire;
        else if (ar_addr_q == 8'hEC)      s_axil_rdata = enc_blocks;
        // BIT 1 IS THE STORE OVERFLOW FLAG. The word had seven spare bits between the pend flag and the clip count, and a
        // batch that does not fit its store is exactly the kind of thing that must be readable and not inferred.
        else if (ar_addr_q == 8'hF0)      s_axil_rdata = {8'd0, enc_drops[7:0], enc_clips[7:0], 6'd0, acc_over, enc_pend_w};
        else if (ar_addr_q == 8'h90)      s_axil_rdata = ro_stalls;
        // THE WALK'S OWN CLOCKS. `0xC8` says how many clocks an image wastes; this says how much of that is the walk. The
        // simulation answered before the register was ever built: `tb_board_path` reads 199 clocks an image, 91 + 91 + 17
        // for 16, 16 and 3 addresses at 5 clocks each, so the plan's 175 stood (`rtl-plan` 5.71 outcome, fault 45).
        else if (ar_addr_q == 8'h98)      s_axil_rdata = ro_clocks_busy;
        else if (ar_addr_q == 8'h9C)      s_axil_rdata = wl_cycles;
        else if (ar_addr_q == 8'hA0)      s_axil_rdata = wl_tuples;
        else if (ar_addr_q == 8'hF4)      s_axil_rdata = enc_drops;
        else if (ar_addr_q == 8'hF8)      s_axil_rdata = enc_groups;
        else if (ar_addr_q == 8'hFC)      s_axil_rdata = enc_lost;
        else if (ar_addr_q[5:2] == 6'd0)  s_axil_rdata = ID_VALUE;
        else if (ar_addr_q[5:2] == 6'd2)  s_axil_rdata = {29'd0, acc_we_seen, done, busy};
        else if (ar_addr_q[5:2] == 6'd11) s_axil_rdata = {24'd0, fires};
        else if (ar_addr_q[5:2] == 6'd13) s_axil_rdata = out_q[0][31:0];
        else if (ar_addr_q[5:2] == 6'd14) s_axil_rdata = out_q[1][31:0];
        else if (ar_addr_q[5:2] == 6'd15) s_axil_rdata = out_q[2][31:0];
        else                              s_axil_rdata = regs[ar_addr_q[5:2]];
    end

endmodule
