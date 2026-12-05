// fwd_top.sv
//
// One building block: the whole forward engine seen from the processing system. It is `fwd_engine` plus
// `axil_regs`, and nothing else. Everything the processing system can do is a register write or a register read.
//
// WHY NO CHANGE TO `fwd_engine` WAS NEEDED. The engine already takes its store as a byte stream on `s_valid` and
// `s_data`, and `dma_bridge` turns that stream into tile memory writes. So a register write of one byte into a
// FIFO-shaped pulse is already the store load path, and the counting is already done by `words_loaded`. An AXI write
// is about a microsecond, so 374 bytes of store take under half a millisecond, ONCE per layer, and never per image.
//
// WHY THE POINT IS STILL A PARAMETER IN THIS FILE. Making it a runtime value means changing `lane`, which is the
// adopted block with 102,219 checks behind it. That change is one subtract that already exists, but it must be
// re-gated before it ships, and this file is the first light on the board. Section 5.12 of the plan records it.
//
// ONE RULE OF THIS FILE. Every input that comes from the processing system crosses into the clock domain of the
// processing system's own AXI clock. On this part the PS clock and the fabric clock are the same 100 MHz source in
// the block design that instantiates this module, so there is no synchroniser here and there is nothing to
// synchronise. If the block design ever uses a different fabric clock, this comment becomes wrong and the design
// becomes wrong with it.
`timescale 1ns/1ps

module fwd_top
  import fpg4_pkg::*;
#(
    // THE TILE MEMORY IS TWO THOUSAND BLOCKS NOW, NOT ONE THOUSAND. The weight store is 784 blocks and the ring needs
    // room above it: with 1,024 blocks only four windows of 49 fit, the DMA stopped at every fourth image, and the
    // restart cost about five microseconds per image. With 2,048 blocks twenty four windows fit and the DMA runs for
    // thirteen kilobytes before it stops.
    parameter int unsigned AW    = 11,
    parameter int unsigned DEPTH = 2048,
    parameter int unsigned LANES = 4,
    parameter logic signed [8:0] P_EXP = 9'sd40
)(
    input  logic        clk,
    input  logic        clr,

    // ------------------------------------------------------------------ AXI4-Lite from the processing system
    input  logic [7:0]  s_axil_awaddr,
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

    // ------------------------------------------------------------------ AXI-Stream in, for the DMA
    // THE STREAM IS THE REAL STORE LOAD PATH. The register byte is kept for a single poke during bring up, and the
    // stream carries the model: sixteen payload bytes then one scale byte per block, four bytes per beat.
    input  logic [63:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,
    input  logic [7:0]  s_axis_tkeep,
    output logic [31:0] axis_beats,
    output logic        axis_last_seen,

    // ------------------------------------------------------------------ AXI-Stream out, for the S2MM DMA channel
    // ONE THIRTY TWO BIT WORD PER CLOCK, the low half of one accumulator at a time, in lane order, with `tlast` on the
    // last word of the last image. The processing system used to read four registers two thousand and forty eight times
    // and that cost twenty three point seven milliseconds against two point five milliseconds of compute.
    output logic [31:0] m_axis_result_tdata,
    output logic        m_axis_result_tvalid,
    input  logic        m_axis_result_tready,
    output logic        m_axis_result_tlast
);

    // ------------------------------------------------------------------ the register file to the engine
    logic [7:0] d_kb, d_n, d_m;
    logic [AW-1:0] d_ac_base, d_wc_base;
    logic signed [8:0] d_p_exp;
    logic start, eng_clr;
    logic busy, done, acc_we_seen;
    logic [7:0] fires;
    logic [2:0] phase;

    logic        st_we;
    logic [AW-1:0] st_addr;
    logic [31:0] st_data;

    logic        o_req;
    logic [AW-1:0] o_addr;
    // THE WALKER AND THE REGISTER POKE SHARE ONE READ CHANNEL, and exactly one of them owns it at a time.
    logic        ro_req, ro_busy, ro_go;
    logic [AW-1:0] ro_addr;
    logic [31:0] ro_sent;
    logic        eng_req;
    logic [AW-1:0] eng_addr;
    logic signed [ACC_W-1:0] o_data[LANES];

    // ------------------------------------------------------------------ the engine to the register file
    logic        s_ready;
    logic [31:0] words_loaded;
    logic [31:0] st_pulses;      // declared here because the register file reads it
    logic [31:0] acc_bytes;

    // A FREE RUNNING TICK ON EACH SIDE OF THE MODULE BOUNDARY. `tick_top` is here and `tick_eng` is inside the engine.
    // If one moves and the other stays at zero, the engine in the bitstream is older than the source and the fault is in
    // the build, not in the logic. This is a measurement of the build, not a feature.
    logic [31:0] tick_top;
    always_ff @(posedge clk) tick_top <= tick_top + 32'd1;

    // HOW MANY TIMES WAS THE RUN ASKED FOR, AND HOW MANY TIMES WAS THE ENGINE CLEARED. Twelve fires is a case. One
    // hundred and forty four fires is a case run twelve times, and only two things can ask for that: a `start` that
    // stays high, or a `clr` that keeps restarting the walk.
    logic [7:0] start_pulses, clr_pulses;
    always_ff @(posedge clk) begin
        if (start)   start_pulses <= start_pulses + 8'd1;
        if (eng_clr) clr_pulses   <= clr_pulses + 8'd1;
    end

    // the three read back wires between the engine and the register file
    logic [71:0]             dbg_word;
    logic signed [ACC_W-1:0] raw_acc;
    logic [31:0]             fires32;
    logic [31:0]             acc_stats;
    logic [31:0]             busy_cycles;
    logic [31:0]             wr_pulses;
    logic [31:0]             first_fire;
    logic [31:0]             bridge_bytes;
    logic [31:0]             tick_eng;
    logic [AW-1:0]           dbg_addr;
    logic                    dbg_req;
    logic        o_valid;
    logic [AW-1:0] o_addr_out;

    // THE BIAS COMES FROM THE REGISTER FILE, NOT FROM A TIE TO ZERO. Declared here because the register file instance
    // below drives it.
    logic                    bw_en;
    logic [AW-1:0]           bw_addr;
    logic signed [ACC_W-1:0] bw_data[LANES];

    // A WINDOW IS RELEASED WHEN THE RUN THAT READ IT HAS FINISHED, NOT WHEN IT STARTS. Releasing it at `start` frees
    // the very window the engine is about to read, and the bridge then refills it while the engine reads it. Measured
    // on silicon: with the transfer finished every image matched, and with the stream still running the first walk was
    // right and the rest were wrong. The engine now raises `run_done` once per run, including every run of a single
    // start, so the release follows the runs and not the starts.
    logic [AW-1:0] win_base, win_blk;
    logic [7:0]    img_n;
    logic [AW-1:0] ac_base_dbg;
    logic [AW-1:0] acc_words;
    logic [31:0]   wait_cycles;
    logic [31:0]   idle_cycles;
    logic [31:0]   noreq_cycles;
    logic [31:0]   tick32, last_run_at, done_at;
    logic          run_done;
    logic [15:0]   win_bcnt;
    logic [4:0]    win_n, win_credits, win_w;
    logic          relu_en;                      // CTRL bit 2, the activation choice the user sets at run time
    logic          enc_en, enc_up;               // CTRL bits 3 and 4, the encoder and its scale rule
    logic [AW-1:0] enc_base;                     // 0xE8, where the encoded blocks land
    logic [31:0]   enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
    logic          enc_hold;
    logic [31:0]   ro_stalls;
    logic          enc_pend_w;

    axil_regs #(.AW(AW), .LANES(LANES)) u_regs (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(s_axil_awaddr), .s_axil_awprot(s_axil_awprot), .s_axil_awvalid(s_axil_awvalid), .s_axil_awready(s_axil_awready),
        .s_axil_wdata(s_axil_wdata), .s_axil_wstrb(s_axil_wstrb), .s_axil_wvalid(s_axil_wvalid),
        .s_axil_wready(s_axil_wready), .s_axil_bresp(s_axil_bresp), .s_axil_bvalid(s_axil_bvalid),
        .s_axil_bready(s_axil_bready),
        .s_axil_araddr(s_axil_araddr), .s_axil_arprot(s_axil_arprot), .s_axil_arvalid(s_axil_arvalid), .s_axil_arready(s_axil_arready),
        .s_axil_rdata(s_axil_rdata), .s_axil_rresp(s_axil_rresp), .s_axil_rvalid(s_axil_rvalid),
        .s_axil_rready(s_axil_rready),
        .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base), .d_wc_base(d_wc_base), .d_p_exp(d_p_exp),
        .start(start), .relu_en(relu_en), .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .ro_stalls(ro_stalls), .enc_pend_w(enc_pend_w),
        .eng_clr(eng_clr), .busy(busy), .done(done), .acc_we_seen(acc_we_seen), .fires(fires), .phase(phase),
        .st_we(st_we), .st_addr(st_addr), .st_data(st_data),
        .o_req(o_req), .o_addr(o_addr), .o_data(o_data), .o_valid(o_valid), .words_loaded(words_loaded),
        .st_pulses(st_pulses), .acc_bytes(acc_bytes),
        .dbg_word(dbg_word), .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles), .dbg_addr(dbg_addr), .dbg_req(dbg_req),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng), .tick_top(tick_top),
        .start_pulses(start_pulses), .clr_pulses(clr_pulses),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data), .wait_cycles(wait_cycles),
        .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_credits(win_credits), .win_w(win_w),
        .win_bcnt(win_bcnt), .img_n(img_n), .acc_words(acc_words),
        .ro_go(ro_go), .ro_busy(ro_busy), .ro_sent(ro_sent));

    // THE STORE LOAD IS ONE BYTE AT A TIME, AND THE BRIDGE ASSIGNS THE ADDRESSES. The engine's stream takes the
    // sixteen payload codes first and then the scale code, seventeen bytes per block, and `dma_bridge` counts them.
    //
    // TWO SOURCES, ONE STREAM. The AXI-Stream gearbox is the real path and it delivers a byte per clock at four
    // bytes per beat. The register byte stays for a single poke during bring up. The stream wins when both are
    // present, because a model load and a poke must never interleave inside a block.
    logic        gb_valid, gb_ready;
    payload_t    gb_block[BLOCK];
    scale_t      gb_scale;

    axis_block_asm #(.BEAT(8)) u_gearbox (
        .clk(clk), .clr(clr),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
        .blk_valid(gb_valid), .blk_payload(gb_block), .blk_scale(gb_scale), .blk_ready(gb_ready),
        .beats(axis_beats), .last_seen(axis_last_seen));

    logic s_valid;
    // THE REGISTER BYTE PATH CANNOT LOAD A STORE AND IS KEPT ONLY FOR A SINGLE POKE.
    //
    // An AXI write cannot be held off once it has been accepted, and `dma_bridge` takes one byte per clock. So a byte
    // written through ST_DATA while the bridge is busy is DROPPED, and a store loaded that way is silently short.
    // Measured on silicon: the sequencer cycles its six phases forever and never reaches done, because the block
    // count never finishes. A store load goes through the stream, where `s_axis_tready` provides the back pressure.
    // THE REGISTER POKE PATH IS RETIRED. It could never load a store, because an AXI write cannot be held off and a
    // block is seventeen bytes. A block now arrives whole from the assembler, so there is nothing to poke byte by byte.
    assign s_valid  = gb_valid;
    assign gb_ready = s_ready;

    // THE LOAD PATH IS COUNTED SO A FAILURE NAMES ITSELF. Three numbers answer it: how many times the register strobe
    // fired, how many bytes the stream actually handed over, and how many words the bridge packed. Zero everywhere
    // means the write never reached the strobe. Strobe without accepted bytes means the bridge held `s_ready` low.
    // Accepted bytes without words means the packing is wrong.
    always_ff @(posedge clk) begin
        if (eng_clr) begin
            st_pulses <= '0;
            acc_bytes <= '0;
        end else begin
            if (st_we)              st_pulses <= st_pulses + 32'd1;
            if (s_valid && s_ready) acc_bytes <= acc_bytes + 32'd17;   // one block is seventeen bytes of stream
        end
    end

    // THE WALKER WINS THE READ PORT WHILE IT RUNS. Two masters, one port: a run of images has just finished and the store
    // is not changing, so the walker reads it. The register poke stays for a single value during bring up.
    assign eng_req  = ro_busy ? ro_req : o_req;
    assign eng_addr = ro_busy ? ro_addr : o_addr;

    out_stream #(.AW(AW), .LANES(LANES)) u_out (
        .clk(clk), .clr(clr),
        .start(ro_go), .img_n(img_n), .acc_words(acc_words), .stall(enc_hold), .stalls(ro_stalls),
        .o_req(ro_req), .o_addr(ro_addr), .o_valid(o_valid), .o_data(o_data),
        .m_valid(m_axis_result_tvalid), .m_data(m_axis_result_tdata), .m_last(m_axis_result_tlast),
        .m_ready(m_axis_result_tready),
        .busy(ro_busy), .sent(ro_sent));

    fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES), .P_EXP(P_EXP)) u_engine (
        .clk(clk), .clr(eng_clr), .s_valid(s_valid), .s_block(gb_block), .s_scale(gb_scale), .s_ready(s_ready),
        .base_addr('0), .words_loaded(words_loaded),
        // ONE FINISHED RUN RELEASES ONE WINDOW. The bridge may then refill it, because the engine is done with it.
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(run_done),
        .d_img_n(img_n), .run_done(run_done), .d_acc_words(acc_words),
        .win_credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt), .wait_cycles(wait_cycles),
        .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at), .ac_base_dbg(ac_base_dbg),
        .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base), .d_wc_base(d_wc_base), .d_p_exp(d_p_exp),
        .relu_en(relu_en), .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_hold(enc_hold), .enc_pend(enc_pend_w),
        .start(start), .busy(busy), .done(done),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .o_req(eng_req), .o_addr(eng_addr), .o_valid(o_valid), .o_addr_out(o_addr_out), .o_data(o_data),
        .fires(fires), .phase(phase), .acc_we_seen(acc_we_seen),
        .dbg_addr(dbg_addr), .dbg_req(dbg_req), .dbg_word(dbg_word), .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng));

endmodule
