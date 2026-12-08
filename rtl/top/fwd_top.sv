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
    parameter int unsigned AW    = 12,
    parameter int unsigned DEPTH = 4096,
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
    output logic [63:0] m_axis_result_tdata,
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
    logic [AW-1:0] ro_addr_in;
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
    // SIXTEEN BITS: 0xBC CARRIES THE IMAGE COUNT OF A RUN, and eight bits forced a transfer every two hundred and fifty
    // five images. See `axil_regs` for the width's own reason.
    logic [15:0]   img_n;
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

    // ------------------------------------------------------------------ the per layer descriptor (section 5.62)
    // THE TABLE IS THE MODEL. The processing system fills it once, twenty four register writes for eight layers, and
    // from then on the engine walks the whole model on one `start`. The entry is ninety six bits in three words, and
    // `desc_ram` spends no block RAM on it: see the note in that file for the three forms and their costs.
    logic          model_en;                     // CTRL bit 5
    logic          desc_we;                      // the write pulse for the table
    logic [3:0]    desc_layer;
    logic [1:0]    desc_word;
    logic [31:0]   desc_data;
    desc_t         desc_q;                       // the entry of the layer now running
    logic [3:0]    mlayer;                       // the layer now running
    logic [7:0]    layer_stall;                  // clocks the layer boundary waited, saturating
    logic          img_done;                     // one clock per finished image, for the ring
    logic          batch_done;                   // one clock per finished batch, which starts the read out
    logic [AW-1:0] e_acc_base;                   // where this image's answers are: the walk reads this
    logic          e_acc_over;                   // sticky, the batch does not fit the accumulator store

    // THE RUN VALUES. In model mode each of these comes from the descriptor entry of the layer being run. In single
    // layer mode it comes from the register the processing system wrote, which is the behaviour every existing bench
    // and every earlier board run was built on. The mux is the whole difference between the two modes.
    logic [7:0]       e_kb, e_n, e_m;
    logic [AW-1:0]    e_ac, e_wc, e_enc_base, e_bias_base, e_acc_words;
    logic signed [8:0] e_p_exp;
    logic             e_relu, e_enc, e_up, e_last;

    // THE WAY OUT AND THE LAYER BOUNDARY. In model mode the read out is started by the walk itself, once per layer, and
    // only the last layer's answers reach the DMA. `quiet` is what the layer loop waits on: it says the read out has
    // drained and the encoder holds no unwritten block.
    logic          ro_start;
    logic [31:0]   ro_clocks_busy;                // how many clocks the walk itself spent, for the idle split
    logic          ro_tlast;                     // this walk ends the packet
    logic          batch_last_img;               // this walk is the last image of the batch
    logic [1:0]    ro_flush;
    logic          quiet_w;
    logic          out_mvalid;
    logic          out_ok;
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
        .model_en(model_en), .desc_we(desc_we), .desc_layer(desc_layer), .desc_word(desc_word),
        .desc_data(desc_data), .mlayer(mlayer),
        .start(start), .relu_en(relu_en), .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .ro_stalls(ro_stalls), .enc_pend_w(enc_pend_w),
        .acc_over(e_acc_over), .ro_clocks_busy(ro_clocks_busy),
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

    // ------------------------------------------------------------------ the descriptor and the run values
    desc_ram #(.ENTRIES(DESC_ENTRIES)) u_desc (
        .clk(clk), .we(desc_we), .wr_layer(desc_layer), .wr_word(desc_word), .wr_data(desc_data),
        .rd_layer(mlayer), .q(desc_q));

    // THE MUX IS ITS OWN BLOCK, so a bench can prove the mux that ships rather than a copy of it. See `run_sel.sv`.
    run_sel #(.AW(AW)) u_sel (
        .model_en(model_en), .desc(desc_q),
        .r_kb(d_kb), .r_n(d_n), .r_m(d_m), .r_ac(d_ac_base), .r_wc(d_wc_base), .r_acc_words(acc_words),
        .r_p_exp(d_p_exp), .r_relu(relu_en), .r_enc(enc_en), .r_up(enc_up),
        .e_kb(e_kb), .e_n(e_n), .e_m(e_m), .e_ac(e_ac), .e_wc(e_wc), .e_bias(e_bias_base),
        .e_acc_words(e_acc_words), .e_p_exp(e_p_exp), .e_relu(e_relu), .e_enc(e_enc), .e_up(e_up), .e_last(e_last));

    // THE ENCODER'S OWN BASE IS NOT A SELECTED VALUE. It is a per layer field and it has no single layer register of its
    // own beyond 0xE8, so it keeps the same two way choice, written once.
    assign e_enc_base = model_en ? desc_q.enc_base : enc_base;

    // ONE WALK AFTER EVERY LAYER, ONE IMAGE LONG. THIS IS THE CONTRACT, AND IT WAS BROKEN FROM BUILD 82 TO 89.
    //
    // In model mode a walk is not only the way the answers leave: it is the way the NEXT LAYER GETS ITS INPUT. The walk
    // reads the accumulator store, `out_path` adds the bias and the activation, and the collector and the encoder turn
    // that into one block that lands in the tile memory, which is what layer one reads. So a walk that does not run after
    // layer zero leaves layer one reading stale memory, and every later layer does the same.
    //
    // Build 80 started a walk on every `run_done` and was bit identical to Python on one hundred and twenty eight images.
    // Build 82 changed the start to once per batch, which reads layer zero's answers, then layer one's answers over the
    // top of them, then layer two's - and the encoder saw one block instead of one per layer. Measured on build 89 on
    // silicon, with the encoder counters read at the end of the run: `blocks 0, groups 0`. Build 80's own log line for
    // the same model says four blocks.
    //
    // THE BATCH IS STILL ONE TRANSFER. `out_stream` walks one image per layer, and only the walk of the LAST layer of the
    // LAST image raises `tlast` (`batch_last_img`), so the direct memory access block closes one packet for the batch and
    // the processing system arms once. `img_n` is one here because one walk covers one image; the batch lives in the
    // engine's own image counter, not in the walk.
    // The engine's own copies of the walking run's facts, used by the read out and by nothing else.
    logic [AW-1:0] eng_words, eng_base;
    logic          eng_last;
    logic [AW-1:0] enc_base_run;   // the engine's latched encoder base, kept for the bench
    // THE ANSWER BASE IS ALREADY THE RUN'S OWN: the engine registers it at the run's last layer, long before the walk.
    assign eng_base = e_acc_base;

    assign ro_start  = model_en ? run_done : ro_go;
    // THE LAST BEAT BELONGS TO THE RUN, NOT TO THE ADDRESS. `e_last` is the last bit of the layer the descriptor is
    // addressing NOW, and with two contexts that is the other context's layer by the time this run's words stream out.
    // Measured: six beats out of ninety six, because only the first image's last layer was still being addressed when its
    // read out ran. `eng_last` is the copy the engine took on the clock the run was taken, the same copy `img_done` uses.
    assign ro_tlast  = model_en ? (e_last && batch_last_img) : 1'b1;

    // THE BOUNDARY IS QUIET WHEN NOTHING IS IN FLIGHT. Two clocks, because the read out needs one clock to raise `busy`
    // after it is asked: testing `busy` on the asking clock would read a machine that has not started yet, and the loop
    // would move on with the answers still in the store.
    always_ff @(posedge clk) begin
        if (clr)                 ro_flush <= 2'd0;
        else if (ro_start)       ro_flush <= 2'd1;
        else if (ro_flush == 2'd1) ro_flush <= 2'd2;
        else if (ro_flush == 2'd2 && !ro_busy) ro_flush <= 2'd0;
    end

    // THE BOUNDARY IS NOT QUIET ON THE CLOCK THE WALK IS ASKED FOR. `run_done` is registered one clock after the
    // sequencer finishes, and the loop enters its drain state on that clock. On that clock the read out has not been asked
    // yet, so `ro_flush` is still nought and nothing is pending: `quiet` reads true, the loop leaves the drain state, and
    // the descriptor address moves to layer nought of the next image BEFORE the walk of the finished run starts. The walk
    // then sees the wrong layer's fields: measured in `tb_board_path`, `e_last` was nought at every one of twelve walk
    // starts, so only the first image's answers ever reached the stream (six beats out of ninety six), and the engine's
    // copy `run_last_q` was the only value that still described the run. One clock of fence, and the drain is measured
    // after the read out has been asked for.
    assign quiet_w = (ro_flush == 2'd0) && !enc_pend_w && !enc_hold && !run_done;

    // ONLY THE LAST LAYER REACHES THE DMA. The earlier layers feed the encoder and nothing else, so their answers must
    // not appear on the result stream. `out_stream` still walks them, which keeps its own counting honest.
    assign out_ok = !model_en || e_last;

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

    // ONE IMAGE PER LAYER IN MODEL MODE. The loop above the read out is the layer, and each layer's answers are read
    // back before the next layer starts, so the read out always walks exactly one image.
    out_stream #(.AW(AW), .LANES(LANES)) u_out (
        .clk(clk), .clr(clr),
        // `acc_words` IS THE WALK'S STRIDE AND NOT THE ENGINE'S LATCHED COUNT. Measured: the engine's copy read three
        // where the walk needs sixteen, and the whole path stopped with nought beats out. Reverted to the descriptor's
        // value, which `tb_board_path` proves at 881.0 arithmetic and twelve words out for the three layer model.
        .start(ro_start), .img_n(model_en ? 16'd1 : img_n), .acc_words(e_acc_words), .ends_packet(ro_tlast),
        .base(model_en ? eng_base : {AW{1'b0}}),
        .stall(enc_hold), .stalls(ro_stalls),
        .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid), .o_data(o_data),
        .m_valid(out_mvalid), .m_data(m_axis_result_tdata), .m_last(m_axis_result_tlast),
        .m_ready(m_axis_result_tready),
        .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));

    assign m_axis_result_tvalid = out_mvalid && out_ok;

    fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES), .P_EXP(P_EXP)) u_engine (
        .clk(clk), .clr(eng_clr), .s_valid(s_valid), .s_block(gb_block), .s_scale(gb_scale), .s_ready(s_ready),
        .base_addr('0), .words_loaded(words_loaded),
        // ONE FINISHED RUN RELEASES ONE WINDOW. The bridge may then refill it, because the engine is done with it.
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(img_done),
        .d_img_n(img_n), .run_done(run_done), .img_done(img_done), .batch_done(batch_done), .d_acc_words(acc_words),
        .acc_base_o(e_acc_base), .acc_over(e_acc_over),
        .run_words_o(eng_words), .run_last_o(eng_last), .run_enc_o(enc_base_run),
        .model_en(model_en), .desc_last(desc_q.last), .d_bias_base(e_bias_base),
        .quiet(quiet_w), .mlayer(mlayer), .stall(layer_stall),
        .win_credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt), .wait_cycles(wait_cycles),
        .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at), .ac_base_dbg(ac_base_dbg),
        .d_kb(e_kb), .d_n(e_n), .d_m(e_m), .d_ac_base(e_ac), .d_wc_base(e_wc), .d_p_exp(e_p_exp),
        .relu_en(e_relu), .enc_en(e_enc), .enc_up(e_up), .enc_base(e_enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_hold(enc_hold), .enc_pend(enc_pend_w),
        .batch_last_img(batch_last_img),
        .start(start), .busy(busy), .done(done),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .o_req(eng_req), .o_addr(eng_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid), .o_addr_out(o_addr_out),
        .o_data(o_data),
        .fires(fires), .phase(phase), .acc_we_seen(acc_we_seen),
        .dbg_addr(dbg_addr), .dbg_req(dbg_req), .dbg_word(dbg_word), .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng));

endmodule
