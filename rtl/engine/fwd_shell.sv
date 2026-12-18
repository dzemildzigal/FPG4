// fwd_engine.sv
//
// The whole forward engine of one layer, wired from the blocks below it. This file adds NO arithmetic and no
// memory of its own: it is the descriptor registers, the four instantiations, and the bus that joins them.
//
// WHAT A LAYER RUN IS. The tile memory holds the encoded weights and the encoded activation of one layer. The
// descriptor says how many blocks along the reduction axis, how many output elements, how many input rows, and
// where the two areas start. `start` begins the walk, the sequencer reads the tile memory five blocks per step,
// the four lanes reduce sixteen multiplies each, the accumulators land in the store, and `done` says the layer is
// finished. `o_req` then reads the store back through the bias and out.
//
// THE DESCRIPTOR IS FIVE REGISTERS AND NOT A STRUCTURE IN MEMORY. A memory descriptor is the next step, and it
// belongs with the DMA that fetches it, not here. These five are what such a fetch would load.
`timescale 1ns/1ps

// fwd_shell: the STREAMING SHELL. Everything the inference path needs around the one engine: the stream loader, the
// descriptor loop, the bias store, the way out, the read out join and the encoder feedback. It owns NO arithmetic,
// NO walker and NO store: the one engine is `stage_seq` inside `train_top`, and this shell drives its forward pass
// (`st_mode = 0`, 1-D blocks of sixteen) and writes its blocks through the store's flat block port.
//
// WHAT LEAVES THIS FILE TO THE ONE ENGINE:
//   eng_start, eng_kb/n/m, eng_ac_base, eng_wc_base, eng_acc_base, eng_p_exp   the walk's description
//   eng_rd_en, eng_rd_addr -> eng_rd_data                                       the answer read port (out_stream)
//   st_we, st_addr, st_block, st_scale                                          the store write port (bridge and encoder)
//   eng_busy, eng_done, eng_walk_busy, tap_*                                    the engine's state and taps
//
// The `dbg` store peek left this file with the store: it belongs to the engine that owns the memory now.
module fwd_shell
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 12,     // twelve bits for four thousand blocks
    // THE ACCUMULATOR DEPTH IS NOT THE TILE DEPTH. It holds the answers, four 48 bit accumulators per word, and 1,024
    // words covers 256 images of sixteen outputs. Tying it to the tile depth doubled it for nothing and cost 24 block
    // RAM tiles.
    parameter int unsigned ACC_DEPTH = 1024,
    // THE BIAS STORE IS ITS OWN DEPTH. It only ever holds the bias words the host wrote (`bias3.txt` is 35 words; the
    // widest layer of the 784-64-64-10 model has 16). 256 words = 1,024 bias values. Addresses above 255 wrap: the host
    // must keep bias word addresses below 256. At ACC_DEPTH it cost 6 block RAM tiles for 35 used words.
    parameter int unsigned BIAS_DEPTH = 256,
    // THE STRIDE OF ONE IMAGE'S REGION IN THE ACCUMULATOR STORE, and it is not `acc_words`. `acc_words` is the words the
    // LAST layer walks, which is twelve for the fixture, while layers zero and one each write sixteen: every layer of an
    // image writes from the image's own base. A region of `acc_words` therefore hands the next image addresses that this
    // image's own first two layers are still using, and it is harmless only while one image runs at a time.
    // SIXTEEN ADDRESSES IS SIXTY FOUR OUTPUTS, the widest layer this array can hold (`rtl-plan` 5.68, precondition one).
    parameter int unsigned ACC_RGN = 16,
    // THE STRIDE OF ONE IMAGE'S REGION IN THE ENCODER'S OUTPUT, in blocks. A region holds every block the model encodes
    // for one image: two encoded layers of four blocks is eight. (Precondition three.)
    parameter int unsigned ENC_RGN = 8,
    parameter int unsigned LANES = 4,
    parameter scale_fmt_e FMT    = SCALE_UE6M2
)(
    input  logic                    clk,
    input  logic                    clr,

    // the store arrives as a byte stream, seventeen beats per block, through the bridge
    input  logic                    s_valid,
    // A WHOLE BLOCK PER CLOCK, NOT A BYTE. See `axis_block_asm`: seventeen bytes of the stream arrive together.
    input  payload_t                s_block[BLOCK],
    input  scale_t                  s_scale,
    output logic                    s_ready,
    input  logic [AW-1:0]           base_addr,
    // THE RING, carried straight through to the bridge. `win_n` zero is a store load.
    input  logic [AW-1:0]           win_base,
    input  logic [AW-1:0]           win_blk,
    input  logic [4:0]              win_n,
    input  logic                    win_start,
    output logic [4:0]              win_credits,
    output logic [4:0]              win_w,
    output logic [15:0]             win_bcnt,
    // THE ACTIVATION BASE THIS RUN ACTUALLY USED. The gate records it at the start of every run, because a run that
    // starts one clock too early reads the PREVIOUS window and nothing else in the design shows it.
    output logic [AW-1:0]           ac_base_dbg,
    // HOW MANY CLOCKS THE ENGINE SPENT WAITING FOR THE STREAM. Without this number the difference between twelve
    // microseconds of arithmetic and nineteen and a half microseconds per image is a guess, and guessing cost three
    // wrong theories and two builds.
    output logic [31:0]             wait_cycles,
    output logic [31:0]             idle_cycles,
    output logic [31:0]             noreq_cycles,
    output logic [31:0]             tick32,      // a free clock counter, cleared by `clr`
    output logic [31:0]             last_run_at, // the clock of the final finished run
    output logic [31:0]             done_at,     // the clock the processing system could first have seen `done`
    output logic [31:0]             words_loaded,

    // the descriptor
    input  logic [7:0]              d_kb,
    input  logic [7:0]              d_n,
    input  logic [7:0]              d_m,
    input  logic [AW-1:0]           d_ac_base,
    input  logic [AW-1:0]           d_wc_base,
    input  logic                    d_wstream,   // batched streamed-weight walk for this run
    input  logic [31:0]             d_w_base,    // DDR byte base of this layer's packed weight view (descriptor word 3)
    input  logic signed [8:0]       d_p_exp,     // the layer point, from the descriptor
    // THE NEXT LAYER'S POINT, for the requantisation between layers (`rtl-plan` 5.89 option two). Equal to the layer's
    // own point when there is no next layer, so the shift is zero there.
    input  logic signed [8:0]       d_p_next,
    // HOW MANY IMAGES ONE START RUNS. Zero or one means one image per start, which is the old behaviour and every
    // existing script and bench keeps it. Above one the engine advances the activation window itself.
    // THE IMAGE COUNT IS SIXTEEN BITS. Eight bits made a batch of two hundred and fifty five the largest a single
    // transfer could carry, and the MNIST test set is ten thousand images, so the processing system paid forty one
    // batch setups for a run that needs one.
    input  logic [15:0]             d_img_n,
    input  logic [AW-1:0]           d_acc_words,  // accumulator words one image uses, for the offset of the next one
    // THE LAYER WALK. This block needs two facts from the descriptor that the run registers do not carry: whether the
    // entry it is running ends the model, and where this layer's bias starts in the bias store.
    input  logic                    model_en,    // CTRL bit 5: walk the whole model instead of one layer
    input  logic                    desc_last,   // the entry now addressed ends the model
    input  logic [AW-1:0]           d_bias_base, // first bias word of this layer
    input  logic                    quiet,       // the way out and the encoder hold nothing. Built in `fwd_top`
    output logic                    run_done,    // one clock per finished run, for the ring
    output logic                    img_done,    // one clock per finished image, for the ring's window release
    output logic [AW-1:0]           acc_base_o,  // where this image's answers are, for the read out walk
    // THE WALK NEEDS THREE FACTS ABOUT THE LAYER IT WALKS, and they must be the FACTS OF THE RUN and not of the address the
    // loop has reached. With one context those are the same value. With two they are not. See `rtl-plan` 5.78.
    output logic [AW-1:0]           run_words_o, // accumulator addresses this layer produced
    output logic                    run_last_o,  // this layer is the last of the model
    output logic [AW-1:0]           run_enc_o,   // where this layer's encoder blocks go
    output logic                    acc_over,    // sticky: this batch does not fit the store
    output logic                    batch_done,  // one clock per finished BATCH, the only thing that may start a read out
    // THE WALK IS THE LAST IMAGE OF THE BATCH, as a level, for the walk that is running now. `img_cnt` counts images
    // finished, and it is only ever advanced by the LAST layer of an image, so during the last layer's walk of image i
    // it reads i. `fwd_top` needs this to raise `tlast` once per batch and not once per image.
    output logic                    batch_last_img,
    output logic [3:0]              mlayer,      // the layer being run, which is also its descriptor index
    output logic [7:0]              stall,       // clocks the layer boundary waited, saturating at 255
    input  logic                    relu_en,     // the run time activation choice
    input  logic                    start,
    output logic                    busy,
    output logic                    done,

    // the bias, loaded by the processing system, four elements per address
    input  logic                    bw_en,
    input  logic [AW-1:0]           bw_addr,
    input  logic signed [ACC_W-1:0] bw_data[LANES],
    input  logic                    bw_lane_we,
    input  logic [AW-1:0]           bw_lane_addr,
    input  logic [6:0]              bw_lane_idx,
    input  logic signed [ACC_W-1:0] bw_lane_data,

    // the way out
    input  logic                    o_req,
    input  logic [AW-1:0]           o_addr,
    input  logic [AW-1:0]           o_addr_in,    // the same address with the image boundary taken out, for the bias
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr_out,
    output logic signed [ACC_W-1:0] o_data[LANES],
    // Group lane stream for the wide output stream (LANES > 4). It is also the collector's tap.
    output logic                    o_ser_valid,
    output logic [7:0]              o_ser_idx,
    output logic signed [ACC_W-1:0] o_ser_data[4],

    // THE READ BACK PORTS. `raw_acc` is one accumulator lane before the bias and before the way out, so a wrong answer
    // names itself as arithmetic or as the output stage. `fires32` counts sequencer fires without the eight bit wrap of
    // the bench port.
    output logic signed [ACC_W-1:0] raw_acc,
    output logic [31:0]             fires32,
    output logic [31:0]             acc_stats,
    output logic [31:0]             busy_cycles,
    output logic [31:0]             wr_pulses,
    output logic [31:0]             first_fire,
    output logic [31:0]             bridge_bytes,
    output logic [31:0]             tick_eng,
    output logic [7:0]              fires,      // how many fires the sequencer issued, for the bench
    output logic [2:0]              phase,      // the sequencer phase, for the bench
    output logic                    acc_we_seen,// one pulse per accumulator write, for the bench

    // ---------------------------------------------------------------- the encoder, added 2026-12-04
    // THE ENCODER TURNS THIS LAYER'S SIXTEEN ANSWERS INTO THE NEXT LAYER'S INPUT BLOCK. It gathers from the way out, so
    // the values it sees already have the bias, the saturation and the activation. ADR-046, and the block is only
    // wired, not proven on silicon yet.
    input  logic                    enc_en,     // CTRL bit 3: gather sixteen answers and encode them
    input  logic                    enc_up,     // CTRL bit 4: the scale rule, 0 nearest, 1 at or above. ADR-032
    input  logic [AW-1:0]           enc_base,   // where the first encoded block is written in the tile memory
    output logic [31:0]             enc_blocks, // how many blocks the encoder finished
    output logic [31:0]             enc_clips,  // how many of those blocks had a value above six scale units
    output logic [31:0]             enc_drops,  // values refused because the sixteen slot buffer was full
    output logic [31:0]             enc_groups, // how many groups the collector accepted, so a shortfall names itself
    output logic [31:0]             enc_lost,   // blocks the encoder finished while the previous one was still unwritten
    output logic                    enc_hold,   // the collector is full, so the read out must wait
    output logic                    enc_pend,   // a finished block is waiting to be written

    // ---------------------------------------------------------------- THE SHARED ENCODER AND MAXIMUM UNIT
    // ONE `enc_block` AND ONE `amax16p` SERVE THIS PATH AND THE TRAINING STAGE (`encoder/enc_share.sv`). These ports
    // carry the collector's block, its maximum, and the encoder's answer.
    output logic signed [8:0]        sh_enc_p_exp,
    output logic                     sh_enc_start,
    output logic                     sh_enc_up,
    output logic signed [ACC_W-1:0]  sh_enc_v[BLOCK],
    output logic                     sh_enc_vs[BLOCK],
    output logic signed [ACC_W-1:0]  sh_enc_amax,
    output logic                     sh_enc_amax_ok,
    input  logic                     sh_enc_amax_take,
    input  payload_t                 sh_enc_p[BLOCK],
    input  scale_t                   sh_enc_scale,
    input  logic                     sh_enc_clip,
    input  logic                     sh_enc_done,
    output logic                     sh_max_start,
    output logic                     sh_max_valid,
    output logic                     sh_max_last,
    output logic signed [ACC_W-1:0]  sh_max_v[4],
    output logic                     sh_max_clr,
    input  logic signed [ACC_W-1:0]  sh_amax_mag,
    input  logic signed [ACC_W-1:0]  sh_mag_now[4],
    input  logic                     sh_amax_done,

    // ---------------------------------------------------------------- THE ONE ENGINE
    output logic                    eng_start,
    output logic [7:0]              eng_kb, eng_n, eng_m,
    output logic                    eng_wstream,
    // The streaming layer-major controller asks the top to load one layer.
    output logic                    wload_start,
    output logic [31:0]             wload_tiles,
    output logic [7:0]              wload_kb,
    output logic [31:0]             wload_base,
    output logic [31:0]             wload_beats,
    output logic [31:0]             wload_pbeats,   // beats per HP port: 6 * tiles = 3 * groups
    output logic [31:0]             wload_poff,     // byte offset between port substreams: 48 * tiles
    output logic [AW-1:0]           eng_ac_base, eng_wc_base,
    output logic [14:0]             eng_acc_base,
    output logic signed [8:0]       eng_p_exp,
    input  logic                    eng_busy,       // the stage runs (start .. done)
    input  logic                    eng_done,       // one clock pulse, the walk finished
    input  logic                    eng_walk_busy,  // the walker itself: the arithmetic clocks
    output logic                    eng_rd_en,
    output logic [14:0]             eng_rd_addr,
    input  logic signed [ACC_W-1:0] eng_rd_data[LANES],
    output logic                    st_we,
    output logic [14:0]             st_addr,
    output payload_t                st_block[BLOCK],
    output scale_t                  st_scale,
    input  logic                    tap_lane_valid, tap_lane_last, tap_acc_we,
    input  logic [14:0]             tap_acc_addr,
    input  logic signed [ACC_W-1:0] tap_acc0,
    input  logic [31:0]             tap_first_fire,
    input  logic [7:0]              tap_fires,
    input  logic [2:0]              tap_phase
);

    // ------------------------------------------------------------------ the tile memory and its loader
    logic          wr_en;
    logic [AW-1:0] wr_addr;
    payload_t      wr_block[BLOCK];
    scale_t        wr_scale;

    // ONE WRITE PORT, TWO OWNERS. The processing system streams weights and activations in through the bridge. The encoder
    // writes the block it just made. The bridge wins a tie, so a download in flight is never damaged, and the encoder
    // holds its block until the port is free. `enc_pend` is that hold, and it is readable, because a block that never
    // lands must not be silent.
    logic                     enc_we;
    logic                     enc_pend_q;
    logic [AW-1:0]            enc_idx;
    logic                     tile_we;
    logic [AW-1:0]            tile_addr;
    logic [AW-1:0]            enc_addr_q;   // where the block now in `enc_block` goes, decided when it was made
    payload_t                 tile_block[BLOCK];
    scale_t                   tile_scale;
    payload_t                 enc_block[BLOCK];
    scale_t                   enc_scale;

    assign enc_we     = enc_pend_q && !wr_en;
    assign tile_we    = wr_en | enc_we;
    // THE BLOCK'S ADDRESS IS DECIDED WHEN THE BLOCK IS MADE, NOT WHEN IT LANDS. `enc_base` is the CURRENT descriptor's
    // field, and the descriptor moves on as soon as the layer boundary lets it, so an address computed at the write
    // would be the NEXT layer's base. Measured: the first layer's block, with the right sixteen codes and the right
    // scale, landed at address nought, and the second layer read a stale weight block as its activation.
    assign tile_addr  = wr_en ? wr_addr : enc_addr_q;
    assign tile_block = wr_en ? wr_block : enc_block;
    assign tile_scale = wr_en ? wr_scale : enc_scale;

    dma_bridge #(.AW(AW)) u_bridge (
        .clk(clk), .clr(clr), .base_addr(base_addr), .s_valid(s_valid), .s_block(s_block), .s_scale(s_scale), .s_ready(s_ready),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale), .words(words_loaded),
        .nbytes(bridge_bytes),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(win_start),
        .credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt));

    // THE STORE IS NOT HERE. The one engine owns it. The bridge's blocks and the encoder's blocks land in it through
    // `st_*`, one whole block per clock, in the same flat block numbering the walker reads.
    assign st_we    = tile_we;
    assign st_addr  = 15'(tile_addr);
    assign st_block = tile_block;
    assign st_scale = tile_scale;

    // THE TICK INSIDE THE ENGINE. Its only job is to prove which source this netlist came from.
    always_ff @(posedge clk) tick_eng <= tick_eng + 32'd1;

    // DID THE STORE EVER GET WRITTEN, AND WITH WHAT. The bridge counted twenty two words, but a count of gathered words
    // is not a count of memory writes, and a gathered word of zeros writes zeros. These two answer both.
    always_ff @(posedge clk) begin
        if (clr) begin
            wr_pulses <= '0;
        end else if (wr_en) begin
            wr_pulses <= wr_pulses + 32'd1;
        end
    end

    // ------------------------------------------------------------------ the taps from the ONE engine
    // The one engine's own lanes and accumulator writes, carried as inputs. The internal names are the old ones, so the
    // diagnostics below and the gates that probe them read the same wires.
    logic          lane_valid, lane_last, acc_we;
    logic [AW-1:0] acc_addr;
    logic signed [ACC_W-1:0] acc_first;
    assign lane_valid = tap_lane_valid;
    assign lane_last  = tap_lane_last;
    assign acc_we     = tap_acc_we;
    assign acc_addr   = tap_acc_addr[AW-1:0];
    assign acc_first  = tap_acc0;

    // ------------------------------------------------------------------ the layer walk
    // ONE SMALL BLOCK DECIDES WHICH LAYER OF WHICH IMAGE RUNS NEXT. `layer_seq` holds that loop, because two counters and
    // a boundary wait is a thing a reader can check on its own. This file supplies the three facts the loop cannot know:
    // whether the ring has a window for the next run, when the previous walk finished, and where each image's activation
    // starts.
    //
    // A RUN IS OFFERED, NOT ORDERED. `want` is a level that says a run is wanted and `ready` says the machine can take
    // one. The two are ANDed into `run_start`, which is the one clock wide `start` the sequencer needs AND the `ack` the
    // loop waits for. A start that the ring cannot feed is therefore never counted as taken, which is the fault that
    // once made the loop drop an image and run the next one twice.
    wire seq_busy = eng_busy;
    wire run_start;
    wire ready;
    wire want;
    logic [3:0] mlayer_old;
    logic layer_done;
    logic [3:0] old_mlayer_unused;

    // THE TWO COUNTERS OF THE LOOP ARE DECLARED BEFORE THE ASSIGNS THAT READ THEM, because this flow rejects a name used
    // before its declaration. `img_adv` in particular is an input to `ready` below.
    // TWO CONTEXTS, SO EVERY POINTER THAT FOLLOWS THE IMAGE HAS TWO COPIES.
    localparam int unsigned CTX = 2;
    logic [4:0]    win_idx[CTX];
    logic [AW-1:0] ac_off[CTX];
    logic [AW-1:0] ac_base_eff;
    logic [AW-1:0] acc_img_off[CTX];
    logic [1:0]    acc_region[CTX];  // which of the four regions each context owns, wrapping
    logic [1:0]    rgn_nxt;
    logic          img_adv;
    logic          layer_busy;

    // THE DESCRIPTOR IS READ ONE CLOCK AHEAD OF THE RUN, AND A MEASURED PATH IS THE REASON. Build 74 closed at +0.206 ns
    // and the whole of that path began at the layer counter: `layer_reg` -> the distributed descriptor read -> the
    // activation base adder -> the tile address -> the lane register, ten levels, 9.421 ns. The layer counter changes
    // once per layer, so one clock of latency at a layer boundary is the cheapest register in the design. The fields are
    // captured on every clock and not on an edge the run chooses, so the first run of a start is never delayed: the
    // descriptor is written by the processing system before `start`, and `run_start` is at least one clock after `start`.
    // THE WALK AND THE ENCODER READ THE LAYER'S FIELDS, NOT THE LOOP'S. `p_exp`, the activation choice, the encoder's
    // enable and scale rule, the bias base and the encoder base all came from registers that follow `mlayer`, so during a
    // walk they describe whichever layer the loop has reached and not the layer whose answers are being read. That is
    // correct only because the loop waits for the walk (`quiet`), which is fault 21's gate. These seven registers make
    // the fields facts of the run, taken on the clock the run starts, so a loop that moves on cannot change what a walk
    // is reading. They are the first precondition of the overlap, and they change nothing while the schedule is serial.
    // ONE SET OF FIELDS PER CONTEXT: a single set is safe only while a walk blocks every run.
    logic signed [8:0] w_p_exp[CTX];
    logic signed [ACC_W-1:0] w_mask[CTX];
    logic [1:0]        w_rq_mode[CTX];
    logic              w_relu[CTX], w_enc_en[CTX], w_enc_up[CTX];
    logic [AW-1:0]     w_bias_base[CTX], w_ac_base[CTX];

    logic              slot;      // the context with the run in flight, from the loop (ack picks the new one)
    logic              ctx_q;     // the loop's context register: equal to `slot` on every clock but the ack clock
    logic              adv_slot;  // the context the image pulse belongs to, from the loop
    logic [1:0]        img_step;  // images one context steps, from the loop

    logic [7:0]        r_kb, r_n, r_m;
    logic              r_wstream;
    logic [15:0]       r_img_n;
    logic [AW-1:0]     r_ac_base, r_wc_base, r_acc_words, r_bias_base;
    logic signed [8:0] r_p_exp, r_p_next;
    // THE REQUANTISATION MASK IS A FACT OF THE RUN: made from the two registered points when the run's fields are
    // latched and kept in a register, so the data path sees one AND gate. Declared here because the freeze block below
    // reads it; the flow rejects a name used before its declaration.
    logic signed [9:0]       rq_d;
    logic [5:0]              rq_amt;
    logic signed [ACC_W-1:0] rq_mask_c;
    logic [1:0]              rq_mode_c;
    assign rq_d   = $signed({r_p_next[8], r_p_next}) - $signed({r_p_exp[8], r_p_exp});
    assign rq_amt = (rq_d <= 10'sd0) ? 6'd0 : (rq_d >= 10'sd48) ? 6'd48 : 6'(rq_d);
    always_comb begin
        for (int i = 0; i < ACC_W; i++) rq_mask_c[i] = (rq_amt > 6'(i));
    end
    assign rq_mode_c = (rq_d <= 10'sd0) ? 2'd0 : (rq_d >= 10'sd48) ? 2'd2 : 2'd1;
    logic              r_last;
    // EVERY FACT A RUN ACTS ON IS TAKEN ON ONE EDGE, THE EDGE THE RUN IS TAKEN, AND NOWHERE ELSE. `r_acc_words`,
    // `desc_last`, the encoder base and the accumulator region all follow the descriptor address, and that address is
    // free to move the moment the run is taken. Reading them later is faults 55, 57 and 59 found three times.
    logic              run_last_q;
    logic [AW-1:0]     run_words_q;
    logic [AW-1:0]     run_enc_q;
    // Two bits wide, so this addition IS the wrap at four regions. It must not be widened before it wraps.
    logic [1:0]        rgn_nxt_w;
    assign rgn_nxt_w = acc_region[adv_slot] + img_step[1:0];
    assign rgn_nxt   = rgn_nxt_w;
    logic [3:0]        r_layer;
    logic [AW-1:0]     run_enc_base;   // this run's encoder base, so a landing block cannot read a moved descriptor
    logic              desc_vld;

    // ---- STREAMING LAYER-MAJOR SCHEDULE (5.191.7). When the descriptor has wsrc&order, one start runs a batch of G
    // images layer by layer: load the layer's weight tiles, walk all G images in one batched run, read out and encode
    // all G images, then the next layer. The old image-outer loop stays untouched when this mode is not selected.
    localparam logic [2:0] SW_IDLE = 3'd0, SW_DESC = 3'd1, SW_PRE = 3'd2, SW_ARM = 3'd3,
                           SW_WALK = 3'd4, SW_QUIET = 3'd5, SW_DONE = 3'd6, SW_MUL = 3'd7;
    logic        stream_q;
    logic [2:0]  sw_state;
    logic [3:0]  s_layer;
    logic [15:0] s_img_n;
    logic [15:0] s_rel_left;
    logic        s_done_q;
    logic        sw_arm_ok, sw_go_q;
    logic [8:0]  s_outb9;
    logic [11:0] tiles_q;
    logic [11:0] mul_a_q;
    logic [4:0]  mul_b_q;
    logic [16:0] beats_q;
    logic [16:0] pbeats_q;
    logic [31:0] poff_q;
    logic [7:0]  kb_q_ld;
    logic [31:0] base_q_ld;
    logic [31:0] r_w_base;
    logic        old_run_done;
    logic        old_img_done;

    // `img_adv` IS PART OF `ready`, AND IT COSTS ONE CLOCK PER IMAGE. The window offset below is a register, and the
    // loop's `img_adv` reaches it one clock after the loop asked for the next image. A run that started on that clock
    // would latch the PREVIOUS window: measured on silicon once already, image three answered from window two. So a run
    // is not ready while the offset is still moving. One clock per image, and only at an image boundary.
    // `desc_vld` IS THE PRICE OF THAT REGISTER, AND IT IS ONE CLOCK PER LAYER. The captured fields belong to the layer
    // address the counter held last clock. When the loop moves to the next layer the fields are one layer behind, so the
    // run waits one clock for them. Layer zero never pays it, because the counter does not move on the first run.
    assign desc_vld  = (r_layer == mlayer);
    assign ready     = ((win_n == 5'd0) || (win_credits != 5'd0)) && !seq_busy && !img_adv && desc_vld;
    // STREAM GO: descriptor fields for the current layer are captured, the boundary is quiet, and the engine is idle.
    // ceil(r_n / 16) without a 9-bit add: the high nibble plus one when the low nibble is non-zero.
    assign s_outb9   = {4'b0000, r_n[7:4]} + {8'd0, (|r_n[3:0])};
    // Layer 0 waits until all G activation windows are in the ring: the batched walk reads every image's window
    // inside each output group, so all G windows must be present before the first fire. The tile count and beat count
    // are registered in SW_DESC and SW_PRE, so the only logic before the read master and loader inputs is a mux.
    wire ring_ok = (s_layer != 4'd0) || (win_n == 5'd0) || (win_credits >= s_img_n[4:0]);
    // THE ARM CONDITION IS REGISTERED BEFORE IT DRIVES THE START PORTS.
    // In the old shape `sel_q` in layer_seq fed `w_enc_en[ctx_q]`, `enc_pend`,
    // `quiet`, this condition, `wload_start` (fanout 130) and the stage FSM
    // enable in one clock: 8.315 ns at LANES=32, -0.568 ns slack. The registered
    // pulse adds one clock per layer and puts a register in front of the fanout.
    assign sw_arm_ok = stream_q && (sw_state == SW_ARM) && desc_vld && quiet && !seq_busy && !s_done_q && ring_ok;
    always_ff @(posedge clk) begin
        if (clr) sw_go_q <= 1'b0;
        else     sw_go_q <= sw_arm_ok;
    end
    assign run_start = stream_q ? sw_go_q : (want && ready);
    assign wload_start = sw_go_q;
    assign wload_tiles = 32'(tiles_q);
    assign wload_kb    = kb_q_ld;
    assign wload_base  = base_q_ld;
    assign wload_beats = 32'(beats_q);
    assign wload_pbeats = 32'(pbeats_q);
    assign wload_poff   = poff_q;

    always_ff @(posedge clk) begin
        // FROZEN FROM THE RUN'S START UNTIL THE BOUNDARY IS QUIET AGAIN, and tracking otherwise. `quiet` is the design's
        // own name for "the walker is idle and the encoder holds nothing", so at the moment it is true no walk can be
        // reading these registers and following the loop is safe. That is why this rule survives the overlap: it freezes
        // for exactly the window in which a walk or a finished block needs the layer's fields.
        if (run_start || quiet) begin
            w_p_exp[slot]     <= r_p_exp;
            w_mask[slot]      <= rq_mask_c;
            w_rq_mode[slot]   <= rq_mode_c;
            w_relu[slot]      <= relu_en;
            w_enc_en[slot]    <= enc_en;
            w_enc_up[slot]    <= enc_up;
            w_bias_base[slot] <= r_bias_base;
            w_ac_base[slot]   <= r_ac_base;
        end
        r_kb         <= d_kb;
        r_n          <= d_n;
        r_m          <= d_m;
        r_wstream    <= d_wstream;
        r_w_base     <= d_w_base;
        r_ac_base    <= d_ac_base;
        r_wc_base    <= d_wc_base;
        r_p_exp      <= d_p_exp;
        r_p_next     <= d_p_next;
        r_img_n      <= d_img_n;
        r_acc_words  <= d_acc_words;
        r_bias_base  <= d_bias_base;
        r_last       <= desc_last;
        r_layer      <= mlayer;
        if (clr) run_last_q <= 1'b0;
        else if (run_start) run_last_q <= desc_last;
        if (clr) run_words_q <= '0;
        else if (run_start) run_words_q <= r_acc_words;
        if (clr) run_enc_q <= '0;
        else if (run_start) run_enc_q <= enc_base + (AW'(acc_region[slot]) * AW'(ENC_RGN));
    end

    // THE ACTIVATION OF AN IMAGE. Layer zero reads the ring, so its base moves by one window per image. A layer above
    // zero reads what the encoder wrote, and the encoder writes per image region (`enc_base + region * ENC_RGN`), so
    // the reader adds THE SAME region offset to the descriptor's `ac_base`. The offset was missing (rtl-plan 5.81 step
    // two, S1 wrote the offset on the write side only): images with a region other than nought read region nought's
    // blocks, so on silicon image one answered with image zero's logits and no bench saw it because none checked a
    // value. `mlayer` is zero in single layer mode, so nothing changes there.
    // THE TWO FIELDS THE ARITHMETIC READS ON THE STARTING CLOCK ARE MUXED, AND THE LATCH IS ONE CLOCK LATE.
    // `forward_seq` latches `ac_base` on the same edge as `run_start`, and the lanes read `p_exp` while they fire, so on
    // that edge the register below has not been written yet. Reading the live value while the run is starting and the
    // latch while it runs gives: live on the start edge, frozen for the whole run, frozen again during the walk after it.
    // Measured without the mux: `tb_fwd_model` read its layer zero activation from the base of the previous run and every
    // other element came back nought.
    wire [AW-1:0]     ac_base_now = seq_busy ? w_ac_base[ctx_q] : r_ac_base;
    wire signed [8:0] p_exp_now   = seq_busy ? w_p_exp[ctx_q]   : r_p_exp;
    assign ac_base_eff = ac_base_now + ((mlayer == 4'd0) ? ac_off[slot]
                                                       : (AW'(acc_region[slot]) * AW'(ENC_RGN)));
    assign ac_base_dbg = ac_base_eff;

    // EVERY IMAGE KEEPS ITS OWN ANSWERS, IN BOTH MODES. In single layer mode this always stepped, because the answers of
    // every image had to survive until the processing system read them. Model mode held it at zero, because the read out
    // ran at the end of every IMAGE and emptied the store before the next one - which is also why model mode could not
    // batch: a batch of B images would have written all B answers on top of each other.
    //
    // With the read out started once per RUN and walking `img_n * acc_words` addresses flat, the two sides now agree:
    // image i's answers sit at `i * acc_words` and the stream reads address zero upward through the whole batch. The step
    // is one register and one add, and it happens on the clock the image finishes, so it never sits in an address path.
    // THE RING WRAP IS MODULO `win_n`, NOT TO ZERO. The context step is two images, so from the last slot of an odd
    // context (slot eleven of twelve) the next slot is one (11 + 2 - 12), not zero. Wrapping to zero read the wrong
    // window: images 13 and 15 of a sixteen image batch answered with windows 12 and 14's answers (found by the value
    // check in `tb_board_path`). The wrapped index is at most one, so its activation offset is zero or one window.
    logic [5:0] widx_sum, widx_wrap;
    logic       widx_ovf;
    assign widx_sum  = {1'b0, win_idx[adv_slot]} + {4'b0, img_step};
    assign widx_wrap = widx_sum - {1'b0, win_n};
    assign widx_ovf  = (win_n != 5'd0) && (widx_sum >= {1'b0, win_n});

    always_ff @(posedge clk) begin
        if (clr || start) begin
            // AT THE START CONTEXT ZERO OWNS IMAGE ZERO AND CONTEXT ONE OWNS IMAGE ONE, one window and one region
            // apart. Without this the second context read image zero's window.
            win_idx[0]     <= 5'd0;
            win_idx[1]     <= 5'd1;
            ac_off[0]      <= '0;
            ac_off[1]      <= win_blk;
            acc_img_off[0] <= '0;
            acc_img_off[1] <= AW'(ACC_RGN);
            acc_region[0]  <= 2'd0;
            acc_region[1]  <= 2'd1;
        end else if (img_adv) begin
            // `win_n` OF ZERO MEANS THE RING IS OFF, and then the offset must never wrap.
            win_idx[adv_slot] <= widx_ovf ? widx_wrap[4:0] : widx_sum[4:0];
            ac_off[adv_slot]  <= widx_ovf
                                 ? ((widx_wrap[4:0] == 5'd0) ? {AW{1'b0}} : AW'(win_blk))
                                 : (ac_off[adv_slot] + ((img_step == 2'd2) ? AW'(2 * win_blk) : AW'(win_blk)));
            // THE COUNTER MOVES HERE AND ONLY HERE, and nothing that writes reads it live: `acc_write_base` took its copy
            // at the start of the walk. A batch needs the step, a single layer always had it, and neither wants it under
            // a write that is still in flight.
            // FOUR REGIONS IN MODEL MODE, AND THE POINTER WRAPS AT THE FOURTH. The store holds `ACC_DEPTH` words, which is
            // a hundred and two regions of twelve, and a batch is two hundred and sixty images, so the images cannot all
            // have their own region and must not: the wrap is what lets the batch be longer than the store.
            //
            // THE WRAP IS SAFE TODAY BECAUSE THE WALK IS SERIAL. Image i's three walks all finish, and the layer loop
            // waits for them (`quiet`), before image i plus one starts arithmetic. So the words image i plus four writes
            // have been read and thrown away. The moment two images are in flight that argument dies, and the credit that
            // has to replace it is written down in `rtl-plan` 5.68. Nothing enforces it yet, and that is why this build
            // does not overlap anything.
            // THE REGION IS THE ONLY COUNTER AND THE BASE IS DERIVED FROM IT.
            acc_region[adv_slot]  <= rgn_nxt;
            acc_img_off[adv_slot] <= AW'(rgn_nxt) * AW'(ACC_RGN);
        end
    end

    // DOES THE BATCH FIT? Two questions, one per mode, and the answer is sticky so the processing system reads it at the
    // end of the run instead of having to catch it on the clock it happened.
    //
    //   model mode  four regions of `acc_words` must fit, or the wrap lands on a region that is still being read
    //   one layer   every image gets its own region, and the `img_adv` clause below catches the image that would not fit
    //
    // NO MULTIPLY. `img_n * acc_words` is two variables and the synthesiser builds a DSP48 for it, which the rule forbids;
    // the per image test is one add against the end of the store and it catches the same thing one image later, before
    // anything is written.
    //
    // `ACC_DEPTH` is the accumulator store's depth. Without this flag an oversized batch wraps and the answers are wrong
    // with nothing to say why, which is the fault class this project has paid for most often.
    logic acc_over_q;
    always_ff @(posedge clk) begin
        if (clr || start) acc_over_q <= 1'b0;
        else if (start && model_en && ((AW'(ACC_RGN) << 2) > AW'(ACC_DEPTH))) acc_over_q <= 1'b1;
        else if (img_adv && ((AW'(rgn_nxt) * AW'(ACC_RGN)) > AW'(ACC_DEPTH))) acc_over_q <= 1'b1;
    end
    assign acc_over = acc_over_q;

    // THE IMAGES FINISHED INSIDE THIS RUN, counted where the answer slot needs it.
    logic [15:0] img_cnt;

    // THE ANSWER BASE IS LATCHED WHEN THE WALK THAT WRITES IT STARTS, NOT READ LIVE WHILE IT WRITES.
    //
    // `acc_img_off` USED TO BE FORCED TO ZERO IN MODEL MODE, and that is why the three layer run was bit identical to
    // Python: with one image per run the base could not move, so every image wrote and read addresses nought to two. The
    // moment a batch needed the base to move, it became a live value on the write path, and `img_adv` - which moves the
    // base at the image boundary - fires one clock BEFORE the last accumulator writes of that image commit. Measured:
    // image zero's answers landed one slot late, every read out after that saw empty addresses, and the only number that
    // showed it was `acc_stats`, whose highest write address stayed at layer zero's fifteen.
    //
    // SO THE WRITE PATH GETS ITS OWN REGISTER, TAKEN AT THE START OF THE LAST LAYER'S WALK. Everything the walk writes
    // uses one value that cannot move under it, and the live counter is free to step whenever it likes.
    logic [AW-1:0] acc_write_base;

    // MODEL MODE STEPS THE BASE NOW, AND THAT IS THE CHANGE THIS BUILD IS. It used to pin the base to zero, which was
    // sound while the walk ran after every layer of every image: the store was emptied between images, so every image could
    // use address zero. It is not sound the moment two images are in flight, because image two's layer zero would land on
    // the words image one's walk is reading. The step was already built and already correct for single layer mode; model
    // mode was the only thing refusing it.
    //
    // A BATCH IS NOW LIMITED BY THE STORE AND NOT BY NOTHING: `img_n * acc_words` must fit, which is `acc_img_off` plus one
    // region. The flag is sticky and readable in `0xF0` bit 9, so a batch that is too big for the store says so instead of
    // quietly wrapping onto image zero.
    // EVERY LAYER'S READ OUT NEEDS IT, NOT ONLY THE LAST LAYER'S. The read out walk runs on every run, because the
    // encoder gathers layers zero and one from it. With the base latched only when `desc_last`, image one's layer zero
    // read out started at image zero's region and encoded image zero's answers into image one's blocks. The engine
    // writes EVERY layer at `acc_img_off[slot]` (eng_acc_base below), so the walk reads there on every run.
    always_ff @(posedge clk) begin
        if (clr || start)    acc_write_base <= '0;
        else if (run_start)  acc_write_base <= acc_img_off[slot];
    end

    // THE WALK READS WHERE THE ENGINE WROTE, so the base leaves this block on a wire and not as a live counter. It is the
    // value the last walk used, taken at the same clock the walk was given it, so the two cannot disagree.
    assign acc_base_o  = acc_write_base;
    assign run_words_o = run_words_q;
    assign run_last_o  = run_last_q;
    assign run_enc_o   = run_enc_q;


    // ONE CLOCK PER FINISHED RUN, AND ONE PER FINISHED IMAGE. The ring releases a window per IMAGE and not per run: a
    // three layer model runs three walks against one window, so releasing on every finished walk would hand the bridge
    // two windows that the engine never read.
    logic seq_done, seq_done_d;
    assign seq_done = eng_done;
    assign run_done = seq_done & ~seq_done_d;
    assign old_run_done = run_done;
    assign old_img_done = run_done && (model_en ? run_last_q : 1'b1);
    assign img_done = stream_q ? (s_rel_left != 16'd0) : old_img_done;

    // THE BATCH ENDS ON ITS LAST IMAGE, AND THAT IS THE ONLY EVENT THAT MAY START A READ OUT. `run_done` fires once per
    // LAYER, so wiring it to the read out started a walk after every layer of every image: measured on build 82, twelve
    // images at one hundred and forty four words produced `ro_sent` 3220 words, twenty two walks of the batch instead of
    // one, and only image zero matched because the other eleven were read out while their arithmetic was still running.
    //
    // `img_cnt` counts finished images inside the run. The rule for a count of zero is the same one the engine uses for
    // `img_n`: zero means one image, never none.
    always_ff @(posedge clk) begin
        if (clr || start) img_cnt <= 16'd0;
        else if (img_done) img_cnt <= img_cnt + 16'd1;
    end

    assign batch_done = stream_q ? ((sw_state == SW_QUIET) && quiet && r_last)
                                 : (img_done && ((img_cnt + 16'd1) >= ((r_img_n == 16'd0) ? 16'd1 : r_img_n)));
    assign batch_last_img = stream_q ? 1'b1
                                     : ((img_cnt + 16'd1) >= ((r_img_n == 16'd0) ? 16'd1 : r_img_n));

    always_ff @(posedge clk) begin
        if (clr) seq_done_d <= 1'b0;
        else     seq_done_d <= seq_done;
    end

    // WAITING FOR A WINDOW. Every clock the loop wants a run and the ring has none is a clock the arithmetic could not
    // use. That number is the one reading that says whether the stream or the engine sets the pace.
    logic [31:0] wait_q;
    assign wait_cycles = wait_q;
    always_ff @(posedge clk) begin
        if (clr) wait_q <= '0;
        else if (want && !ready) wait_q <= wait_q + 32'd1;
    end

    // WHERE THE CLOCKS BETWEEN TWO WALKS GO. `idle_cycles` counts every clock the loop is busy and the walk is not, and
    // `noreq_cycles` counts the subset where nothing is pending at all. The first is the price of the loop, the second
    // is the part of it that no signal explains, which is what makes it worth counting.
    logic [31:0] idle_q, noreq_q;
    assign idle_cycles  = idle_q;
    assign noreq_cycles = noreq_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            idle_q  <= '0;
            noreq_q <= '0;
        end else begin
            if (layer_busy && !seq_busy)          idle_q  <= idle_q  + 32'd1;
            if (layer_busy && !seq_busy && !want) noreq_q <= noreq_q + 32'd1;
        end
    end

    // ------------------------------------------------------------------------------------------------------------
    // THE THREE MOMENTS, STAMPED ON THE SAME CLOCK. `busy_cycles` says how many clocks the arithmetic used. It does not
    // say WHEN. These three stamps do, and the difference between them is the whole answer to "where does the wall time
    // go":
    //   tick32      the clock now
    //   last_run_at the clock of the final finished run, so the gap to `done_at` is time inside this engine
    //   done_at     the clock `done` first rose, so the gap to `tick32` when the processing system reads it is time
    //               inside the processing system and not in the fabric at all
    // ------------------------------------------------------------------------------------------------------------
    logic [31:0] tick_q, lastrun_q, doneat_q;
    logic        done_d;
    assign tick32      = tick_q;
    assign last_run_at = lastrun_q;
    assign done_at     = doneat_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            tick_q    <= '0;
            lastrun_q <= '0;
            doneat_q  <= '0;
            done_d    <= 1'b0;
        end else begin
            tick_q <= tick_q + 32'd1;
            done_d <= done;
            if (run_done)     lastrun_q <= tick_q;
            if (done & ~done_d) doneat_q <= tick_q;
        end
    end

    // THE LOOP ITSELF. `done` is set in the decision state of `layer_seq` and cleared by `start`, so it cannot glitch. An
    // earlier version wrote it combinationally and the processing system read half finished accumulators.
    layer_seq #() u_layers (
        // IMAGE COUNT IS THE ONE FIELD THAT MAY NOT BE THE REGISTERED COPY. `layer_seq` latches it on the clock
        // `start` arrives, and a driver may set the count and assert `start` in the same clock, so the registered copy
        // would hand the loop the previous count. Measured: a two image start ran one image, twelve fires where
        // twenty four were wanted. The count is read once per start, so it is on no timing path that matters.
        .clk(clk), .clr(clr), .start(start && !(model_en && d_wstream)), .model_en(model_en), .img_n(d_img_n),
        .desc_last(r_last),
        .ack(want && ready), .run_done(run_done), .quiet(quiet),
        .want(want), .layer(mlayer_old), .img(), .img_adv(img_adv), .slot(slot), .ctx_q(ctx_q),
        .adv_slot(adv_slot),
        .img_step(img_step),
        .busy(layer_busy), .done(layer_done), .stall(stall));

    assign mlayer = stream_q ? s_layer : mlayer_old;

    // THE STREAMING CONTROLLER. One layer at a time over G images. `sw_go` starts the weight loader and the walk in
    // the same clock; the walker itself waits at a supergroup boundary until loader.super_loaded says the supergroup is
    // in the lane window.
    always_ff @(posedge clk) begin
        if (clr) begin
            stream_q   <= 1'b0;
            sw_state   <= SW_IDLE;
            s_layer    <= 4'd0;
            s_img_n    <= 16'd1;
            s_rel_left <= 16'd0;
            s_done_q   <= 1'b0;
            tiles_q    <= 12'd0;
            beats_q    <= 17'd0;
            pbeats_q   <= 17'd0;
            poff_q     <= 32'd0;
            kb_q_ld    <= 8'd0;
            base_q_ld  <= 32'd0;
            mul_a_q    <= 12'd0;
            mul_b_q    <= 5'd0;
        end else if (start) begin
            if (model_en && d_wstream) begin
                stream_q   <= 1'b1;
                sw_state   <= SW_DESC;
                s_layer    <= 4'd0;
                s_img_n    <= (d_img_n == 16'd0) ? 16'd1 : d_img_n;
                s_rel_left <= 16'd0;
                s_done_q   <= 1'b0;
                tiles_q    <= 12'd0;
                beats_q    <= 17'd0;
                pbeats_q   <= 17'd0;
                poff_q     <= 32'd0;
                kb_q_ld    <= 8'd0;
                base_q_ld  <= 32'd0;
                mul_a_q    <= 12'd0;
                mul_b_q    <= 5'd0;
            end else begin
                stream_q <= 1'b0;
                sw_state <= SW_IDLE;
                s_done_q <= 1'b0;
                s_rel_left <= 16'd0;
            end
        end else if (stream_q) begin
            if (s_rel_left != 16'd0) s_rel_left <= s_rel_left - 16'd1;
            case (sw_state)
                SW_DESC: if (desc_vld) begin
                    // Shift-add the tile count: kb times the number of output blocks. No variable multiplier.
                    tiles_q   <= 12'd0;
                    mul_a_q   <= 12'(r_kb);
                    mul_b_q   <= s_outb9[4:0];
                    kb_q_ld   <= r_kb;
                    base_q_ld <= r_w_base;
                    sw_state  <= SW_MUL;
                end
                SW_MUL: begin
                    if (mul_b_q == 5'd0) begin
                        sw_state <= SW_PRE;
                    end else begin
                        if (mul_b_q[0]) tiles_q <= tiles_q + mul_a_q;
                        mul_a_q <= mul_a_q << 1;
                        mul_b_q <= mul_b_q >> 1;
                    end
                end
                SW_PRE: begin
                    // Total beats = 18*tiles. Each of the three HP ports reads its own 3-beat chunk of every group:
                    // 6 beats per tile = 48 bytes per tile. The three port bases are layer base, +poff, +2*poff.
                    beats_q  <= (17'(tiles_q) << 4) + (17'(tiles_q) << 1);
                    pbeats_q <= (17'(tiles_q) << 2) + (17'(tiles_q) << 1);
                    poff_q   <= (32'(tiles_q) << 5) + (32'(tiles_q) << 4);
                    sw_state <= SW_ARM;
                end
                SW_ARM: if (sw_arm_ok) sw_state <= SW_WALK;
                SW_WALK: begin
                    if (eng_done) begin
                        sw_state <= SW_QUIET;
                        if (s_layer == 4'd0) s_rel_left <= s_img_n;
                    end
                end
                SW_QUIET: begin
                    if (quiet) begin
                        if (r_last) begin
                            s_done_q <= 1'b1;
                            sw_state <= SW_DONE;
                        end else begin
                            s_layer <= s_layer + 4'd1;
                            sw_state <= SW_DESC;
                        end
                    end
                end
                SW_DONE: ;
                default: sw_state <= SW_IDLE;
            endcase
        end
    end

    assign done = stream_q ? s_done_q : layer_done;
    assign eng_wstream = stream_q ? 1'b1 : r_wstream;

    // THE FORWARD WALK, WITH THE FORWARD STRIDES. This engine's own runs are the forward pass; the training mode is what
    // supplies the swapped pair, and a tied zero here means the inference path is unchanged bit for bit.
    // the accumulator and bias stores' answer buses
    logic signed [ACC_W-1:0] acc_rd[LANES];
    logic signed [ACC_W-1:0] bias_rd[LANES];

    // THE ENGINE IS NOT HERE EITHER. It is the ONE `stage_seq` in `train_top`, driven through its forward-pass port:
    // the walk's description goes out, the answer read port comes in, and the block writes go out through `st_*`.
    assign eng_start    = run_start;
    assign eng_kb       = r_kb;
    assign eng_n        = r_n;
    assign eng_m        = r_m;
    assign eng_ac_base  = ac_base_eff;
    assign eng_wc_base  = r_wc_base;
    assign eng_acc_base = 15'(acc_img_off[slot]);
    assign eng_p_exp    = p_exp_now;
    assign eng_rd_en    = o_req;
    assign eng_rd_addr  = 15'(o_addr);
    assign busy         = eng_walk_busy || (stream_q && !s_done_q);   // streaming batch in flight until its done
    assign fires        = tap_fires;
    assign phase        = tap_phase;
    always_comb begin
        for (int l = 0; l < LANES; l++) acc_rd[l] = eng_rd_data[l];
    end

    // THIS LAYER'S BIAS STARTS AT ITS OWN BASE. One store holds the bias of every layer, one after another, because the
    // processing system writes them all once and then leaves. The read address is the store word the read out is on plus
    // that base, so layer two reads its own four words and not layer one's.
    //
    // THE BIAS ADDRESS IS INSIDE THE IMAGE, NOT INSIDE THE BATCH, AND THE READ OUT HANDS OVER BOTH. `o_addr` counts flat
    // across every image, so on the second image of a batch it read bias word one where word zero was due: measured at
    // bench speed in `tb_fwd_model`, the four answers of the second image were off by seven hundred and ninety two in a
    // plus minus plus minus pattern, which is one bias vector read one word to the right. A counter here would have fixed
    // this case and broken on the next one, because the address belongs to the read out: it is the only block that knows
    // where an image ends.
    assign acc_we_seen = acc_we;

    // ------------------------------------------------------------------ the way out
    // The two stores answer one clock after `o_req`, so out_path is told to look one clock after the request.
    logic req_d;
    always_ff @(posedge clk) begin
        if (clr) req_d <= 1'b0;
        else     req_d <= o_req;
    end

    logic                     out_ser_valid;
    logic [7:0]               out_ser_idx;
    logic signed [ACC_W-1:0]  out_ser_data[4];
    assign o_ser_valid = out_ser_valid;
    assign o_ser_idx   = out_ser_idx;
    always_comb for (int k = 0; k < 4; k++) o_ser_data[k] = out_ser_data[k];

    generate
        if (LANES <= 4) begin : g_bias_narrow
            logic signed [ACC_W-1:0] bias_grp_zero[4];
            always_comb for (int k = 0; k < 4; k++) bias_grp_zero[k] = '0;
            acc_store #(.AW(AW), .LANES(LANES), .DEPTH(BIAS_DEPTH), .DISTRIB(1'b1)) u_bias (
                .clk(clk), .wr_en(bw_en), .wr_addr(bw_addr), .wr_data(bw_data), .rd_en(o_req),
                .rd_addr(o_addr_in + w_bias_base[ctx_q]), .rd_data(bias_rd));
            out_path #(.AW(AW), .LANES(LANES)) u_out (
                .clk(clk), .clr(clr), .relu_en(w_relu[ctx_q]), .req(req_d), .req_addr(o_addr),
                .bias(bias_rd), .bias_grp(bias_grp_zero), .acc(acc_rd),
                .o_valid(o_valid), .o_addr(o_addr_out), .o_data(o_data),
                .ser_valid(out_ser_valid), .ser_idx(out_ser_idx), .ser_data(out_ser_data));
        end else begin : g_bias_wide
            // FOUR BLOCK-RAM BANKS, EACH 256 WORDS BY 48 BITS. Bank b holds lanes with lane[1:0] == b.
            // One address reads four bias values for a lane group, matching the four shared read-out paths.
            localparam int unsigned BIAS_FLAT_AW = 10;
            localparam int unsigned BIAS_LSH     = $clog2(LANES);
            localparam int unsigned BIAS_NG      = LANES / 4;
            (* ram_style = "block" *) logic signed [ACC_W-1:0] bias_b0 [0:255];
            (* ram_style = "block" *) logic signed [ACC_W-1:0] bias_b1 [0:255];
            (* ram_style = "block" *) logic signed [ACC_W-1:0] bias_b2 [0:255];
            (* ram_style = "block" *) logic signed [ACC_W-1:0] bias_b3 [0:255];
            logic [BIAS_FLAT_AW-1:0] wr_flat;
            logic [7:0]              rd_addr_q;
            logic [7:0]              rd_left_q;
            logic                    rd_run_q;
            logic signed [ACC_W-1:0] bias_grp_q[4];
            logic signed [ACC_W-1:0] bias_zero[LANES];
            wire  [AW-1:0]           bias_word = o_addr_in + w_bias_base[ctx_q];
            wire  [BIAS_FLAT_AW-1:0] bias_base_flat =
                BIAS_FLAT_AW'({bias_word, {BIAS_LSH{1'b0}}});
            wire  [7:0]              bias_base_bank = bias_base_flat[9:2];
            wire                     bias_rd_en = o_req || rd_run_q;
            wire  [7:0]              bias_rd_addr = o_req ? bias_base_bank : rd_addr_q;
            always_comb for (int k = 0; k < LANES; k++) bias_zero[k] = '0;
            assign wr_flat = BIAS_FLAT_AW'({bw_lane_addr, {BIAS_LSH{1'b0}}}) |
                             BIAS_FLAT_AW'(bw_lane_idx);
            // NO RESET ON THE READ REGISTER. A reset here keeps the four 48-bit values in slice flip-flops
            // instead of the block RAM output registers, and that added 192 flip-flops to an already full
            // device (placement missed by seven slices at build_l64u).
            always_ff @(posedge clk) begin
                if (bw_lane_we) begin
                    case (wr_flat[1:0])
                        2'd0: bias_b0[int'(wr_flat[9:2])] <= bw_lane_data;
                        2'd1: bias_b1[int'(wr_flat[9:2])] <= bw_lane_data;
                        2'd2: bias_b2[int'(wr_flat[9:2])] <= bw_lane_data;
                        2'd3: bias_b3[int'(wr_flat[9:2])] <= bw_lane_data;
                    endcase
                end
                if (bias_rd_en) begin
                    bias_grp_q[0] <= bias_b0[int'(bias_rd_addr)];
                    bias_grp_q[1] <= bias_b1[int'(bias_rd_addr)];
                    bias_grp_q[2] <= bias_b2[int'(bias_rd_addr)];
                    bias_grp_q[3] <= bias_b3[int'(bias_rd_addr)];
                end
            end
            always_ff @(posedge clk) begin
                if (clr) begin
                    rd_run_q  <= 1'b0;
                    rd_addr_q <= '0;
                    rd_left_q <= 8'd0;
                end else if (o_req) begin
                    rd_addr_q <= bias_base_bank + 8'd1;
                    rd_left_q <= 8'(BIAS_NG - 1);
                    rd_run_q  <= 1'b1;
                end else if (rd_run_q) begin
                    if (rd_left_q <= 8'd1) begin
                        rd_run_q  <= 1'b0;
                        rd_left_q <= 8'd0;
                    end else begin
                        rd_addr_q <= rd_addr_q + 8'd1;
                        rd_left_q <= rd_left_q - 8'd1;
                    end
                end
            end
            out_path #(.AW(AW), .LANES(LANES)) u_out (
                .clk(clk), .clr(clr), .relu_en(w_relu[ctx_q]), .req(req_d), .req_addr(o_addr),
                .bias(bias_zero), .bias_grp(bias_grp_q), .acc(acc_rd),
                .o_valid(o_valid), .o_addr(o_addr_out), .o_data(o_data),
                .ser_valid(out_ser_valid), .ser_idx(out_ser_idx), .ser_data(out_ser_data));
        end
    endgenerate


    // ------------------------------------------------------------------ the encoder: sixteen answers become one block
    // WHERE THE COLLECTOR TAPS. `o_valid` is the way out telling the caller that four activated answers are on `o_data`.
    // That is the same strobe the stream uses, so the collector adds no timing of its own. Four groups of four make the
    // sixteen values the encoder needs, and one block covers exactly one image when the layer has sixteen outputs.
    //
    // THE ORDER IS THE ARRIVAL ORDER. Group zero fills slots 0 to 3, group one fills 4 to 7, and so on. The bench proves
    // the order by feeding a second encoder the same sixteen values and comparing what landed in the memory.
    //
    // THE LIMIT, AND IT IS A REAL ONE. The collector takes four groups, which is sixteen answers, and it does not know
    // where one image ends. So the encoder is only correct when the layer has EXACTLY SIXTEEN OUTPUTS: `d_n` of sixteen
    // and `d_acc_words` of four. With eight outputs the block would hold the last eight answers of one image and the
    // first eight of the next, and the scale would cover both. The processing system must refuse to raise `enc_en` for
    // any other width. A ten output class layer is padded to sixteen and that is fine, a thirteen output layer is not.
    // ------------------------------------------------------------------ the tap's select
    // THE ENCODER IS THE LOOPBACK CONVERTER AND THAT IS THE ONLY REASON IT EXISTS. A layer's answers are forty eight
    // bit sums, the lanes take four bit codes with a scale, and the store read path returns codes. So a layer's output
    // cannot become another layer's input without passing through a quantiser. That is the encoder's job, and it is
    // also the reason the LAST layer must not use it: nothing loops back from the last layer. Its block is written to
    // the tile memory and no consumer ever reads it, and the read out pays for it in stalls while it is made.
    //
    // THE SELECT IS THE RUN'S OWN LAST FLAG, not the descriptor's live one. The collector taps the WALK, and the walk
    // happens after the run has finished, when the descriptor's live value may already be the next layer's (faults 63,
    // 64 and 65 are one fault: every wire that names WHICH run is in flight must come from the run).
    //
    // ONE LAYER IN ONE RUN IS NOT THE SAME AS THE LAST LAYER OF A MODEL. In one layer mode `model_en` is low and there
    // is no next layer either way, but that path has its own measured numbers and this select leaves them alone.
    logic                     feed_enc;
    assign feed_enc = w_enc_en[ctx_q] && !(model_en && run_last_q);

    logic                     col_full, col_start, col_send, enc_done;
    logic signed [ACC_W-1:0]  col_q[BLOCK];
    // THE SIGNS TRAVEL BESIDE THE MAGNITUDES. The collector computes |v| on arrival and keeps the sign, so the
    // quantiser has no magnitude circuit of its own. One bit per value, sixteen in all.
    logic                     col_qs[BLOCK];
    logic [1:0]               col_groups;
    // THE MAXIMUM IS MEASURED BY THE SHARED MAXIMUM UNIT (`enc_share`) WHILE THE COLLECTOR WAITS FOR THE READ OUT.
    // `col_amax_ok` says it is final. The encoder's `amax_take` says it copied it, which is what lets the collector
    // clear the flag without racing a fast read out.
    logic                     col_amax_ok;

    // THE REQUANTISATION BETWEEN LAYERS. The integer model moves a layer's answers to the NEXT layer's point before
    // it encodes them (`fixp_train.forward_int`: `requant(a, p_prev, p, fmt)`), and for an increasing point that is an
    // arithmetic right shift, which truncates. The encoder here encodes at THIS layer's point, and the reader's scale
    // carries the point difference, so the codes are already right except for the bits the shift drops: a value that
    // sits exactly on a payload midpoint after the drop rounds the other way. Measured on the board (image 122 of the
    // MNIST test set): y = 30722, point 60 to 62, the dropped bits made 30720 exactly three quarters of the scale, the
    // tie rule took the lower code and the fabric, without the drop, took the upper one. So drop the bits here:
    // clearing the low d bits of a two's complement value is exactly `(y >>> d) << d` at any sign, and encoding that at
    // the old point is bit for bit encoding `y >>> d` at the new point (`rtl-plan` 5.89 option two).
    // A DECREASING POINT NEEDS NOTHING: the shift is a left shift, the ratio to the scale is unchanged, and the reader
    // divides it out. A shift of forty eight or more leaves only the sign, which is what the arithmetic shift gives.
    logic signed [ACC_W-1:0] col_in[LANES];
    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            case (w_rq_mode[ctx_q])
                2'd1:    col_in[k] = $signed(o_data[k] & ~w_mask[ctx_q]);
                2'd2:    col_in[k] = $signed({ACC_W{o_data[k][ACC_W-1]}});
                default: col_in[k] = o_data[k];
            endcase
        end
    end

    generate
        if (LANES <= 4) begin : g_col_small
            collector #(.LANES(LANES), .BLOCK(BLOCK)) u_col (
                .clk(clk), .clr(clr | ~w_enc_en[ctx_q]), .v_valid(o_valid && feed_enc), .v_data(col_in),
                .q(col_q), .qs(col_qs),
                .amax(sh_amax_mag), .amax_ok(col_amax_ok), .amax_take(sh_enc_amax_take), .amax_done(sh_amax_done),
                .max_start(sh_max_start), .max_valid(sh_max_valid), .max_last(sh_max_last), .max_v(sh_max_v),
                .mag_now(sh_mag_now),
                .full(col_full), .start(col_start), .done(sh_enc_done), .send(col_send),
                .groups(col_groups), .drops(enc_drops));
        end else begin : g_col_wide
            // THE SERIAL STREAM BYPASSED THE REQUANTISATION MASK AND THAT IS THE IMAGE 122 FAULT AGAIN.
            // In the narrow path `col_in[k]` masks the parallel answer before the collector sees it. The wide
            // collector took the raw `out_ser_data`, so a value that sits on a payload midpoint after the
            // point shift rounded the other way. Apply the same mask to the serial value here. The stream
            // that leaves to `out_stream` stays raw: the last layer has no next point and must not be masked.
            logic signed [ACC_W-1:0] col_ser_in[4];
            always_comb begin
                for (int k = 0; k < 4; k++) begin
                    case (w_rq_mode[ctx_q])
                        2'd1:    col_ser_in[k] = $signed(out_ser_data[k] & ~w_mask[ctx_q]);
                        2'd2:    col_ser_in[k] = $signed({ACC_W{out_ser_data[k][ACC_W-1]}});
                        default: col_ser_in[k] = out_ser_data[k];
                    endcase
                end
            end
            collector_wide #(.LANES(LANES), .BLOCK(BLOCK)) u_col (
                .clk(clk), .clr(clr | ~w_enc_en[ctx_q]), .v_valid(o_valid && feed_enc),
                .ser_valid(out_ser_valid && feed_enc), .ser_idx(out_ser_idx), .ser_data(col_ser_in),
                .q(col_q), .qs(col_qs),
                .amax(sh_amax_mag), .amax_ok(col_amax_ok), .amax_take(sh_enc_amax_take), .amax_done(sh_amax_done),
                .max_start(sh_max_start), .max_valid(sh_max_valid), .max_last(sh_max_last), .max_v(sh_max_v),
                .mag_now(sh_mag_now),
                .full(col_full), .start(col_start), .done(sh_enc_done), .send(col_send),
                .groups(col_groups), .drops(enc_drops));
        end
    endgenerate

    // THE COLLECTOR'S BLOCK, ITS MAXIMUM AND THE ENCODER'S ANSWER GO OUT TO `enc_share`, which holds the one
    // `enc_block` and the one `amax16p` for the whole chip. This side never draws, so the seed bus there is tied off.
    assign sh_enc_p_exp   = w_p_exp[ctx_q];
    assign sh_enc_start   = col_start;
    assign sh_enc_up      = w_enc_up[ctx_q];
    assign sh_enc_amax    = sh_amax_mag;
    assign sh_enc_amax_ok = col_amax_ok;
    assign sh_max_clr     = clr | ~w_enc_en[ctx_q];
    always_comb begin
        for (int k = 0; k < BLOCK; k++) begin
            sh_enc_v[k]  = col_q[k];
            sh_enc_vs[k] = col_qs[k];
        end
    end

    payload_t enc_p[BLOCK];
    scale_t   enc_scale_now;
    logic     enc_clip_now;
    always_comb begin
        for (int k = 0; k < BLOCK; k++) enc_p[k] = sh_enc_p[k];
    end
    assign enc_scale_now = sh_enc_scale;
    assign enc_clip_now  = sh_enc_clip;
    assign enc_done      = sh_enc_done;

    // THE BLOCK IS HELD UNTIL IT LANDS. `enc_done` latches the encoder's answer and raises `enc_pend`. `enc_we` clears
    // the pend and advances the address, so a block is written exactly once and the next one goes to the next address.
    // `enc_done` is applied LAST so that a block finishing on the same clock as the previous write is never lost.
    logic [31:0] enc_blocks_q, enc_clips_q, enc_groups_q, enc_lost_q;

    // A GROUP IS COUNTED WHEN IT IS ACCEPTED, so `groups` times one quarter of the block is the number of blocks the
    // collector should have produced. Without it a shortfall is a number with no cause: the first board run reported
    // sixty four blocks where the read out offered five hundred and twelve groups, and there was no counter that could
    // say whether the groups never arrived or were refused.
    always_ff @(posedge clk) begin
        if (clr)                              enc_groups_q <= 32'd0;
        else if (o_valid && feed_enc && !col_full) enc_groups_q <= enc_groups_q + 32'd1;
    end
    assign enc_groups = enc_groups_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            enc_pend_q   <= 1'b0;
            enc_idx      <= '0;
            enc_blocks_q <= 32'd0;
            enc_clips_q  <= 32'd0;
            enc_lost_q   <= 32'd0;
            enc_scale    <= '0;
            enc_addr_q   <= '0;
            run_enc_base <= '0;
        end else begin
            // EVERY LAYER OF A MODEL WRITES ITS BLOCKS FROM ITS OWN BASE, so the block index restarts at a layer start.
            // It is safe to clear here because a run only starts when the boundary is quiet, and quiet means no finished
            // block is waiting, so no write can be lost to the clear.
            // THIS RUN'S ENCODER BASE, LATCHED WHEN THE RUN STARTS. The descriptor moves at a layer boundary and a
            // block lands after the boundary is quiet, so reading the base at landing time works only because of that
            // gate. Latching it here means the block's address is a fact of the run and not of the clock it lands on.
            // THE BASE IS TRACKED WHILE THE ENCODER HAS NOTHING IN FLIGHT, AND FROZEN WHILE IT HAS. Fault four was a
            // block that took its address from a descriptor that had already moved, and the gate that saved it was the
            // layer boundary. This register makes the address a fact of the block instead: `enc_pend` is high from the
            // first gathered group to the landing write, so the base cannot move under a block, and the boundary waits
            // for `enc_pend` to fall, so the base cannot move after one either. Tracking on `!enc_pend` and not on
            // `run_start` is what keeps a hand fed block, which no run starts, addressed where the driver put it.
            // THE IMAGE'S OWN ENCODER REGION. Two layers of the same image write four blocks each from their own bases,
            // and the next image writes on top of them: with one image in flight nothing is lost, and with two the block
            // the next layer reads belongs to the other image. The region offset is the image's own, and the multiply is
            // by a constant so it is a shift and not a DSP48.
            // THE RUN'S OWN ENCODER BASE WHILE A RUN IS IN FLIGHT, and the live one when none is: a block fed by hand has
            // no run of its own, and freezing the base for it was fault 46b's shape a second time, measured here as a
            // hand fed block landing at address eight while the bench had asked for one thousand.
            if (!enc_pend) run_enc_base <= seq_busy ? run_enc_q
                                                    : (enc_base + (AW'(acc_region[slot]) * AW'(ENC_RGN)));
            if (run_start && model_en) enc_idx <= '0;
            if (enc_we) begin
                enc_pend_q <= 1'b0;
                enc_idx    <= enc_idx + 1'b1;
            end
            if (enc_done) begin
                enc_addr_q   <= run_enc_base + enc_idx;
                // A BLOCK THAT LANDS ON AN UNWRITTEN ONE IS LOST, AND IT IS COUNTED. If the host is streaming into the
                // same memory the write port can be busy for the whole of the next block, and the new block would
                // overwrite the old one in `enc_block` with nothing to show for it.
                if (enc_pend_q) enc_lost_q <= enc_lost_q + 32'd1;
                for (int i = 0; i < BLOCK; i++) enc_block[i] <= enc_p[i];
                enc_scale    <= enc_scale_now;
                enc_pend_q   <= 1'b1;
                enc_blocks_q <= enc_blocks_q + 32'd1;
                if (enc_clip_now) enc_clips_q <= enc_clips_q + 32'd1;
            end
        end
    end

    assign enc_blocks = enc_blocks_q;
    assign enc_clips  = enc_clips_q;
    assign enc_lost   = enc_lost_q;
    assign enc_hold   = col_full;

    // THE ENCODER'S OWN WORKING CLOCKS. `col_full` says the collector holds a block and `enc_pend_q` says a finished one
    // is waiting to be written, and NEITHER is true between the handover and the finished block. That gap is the whole
    // of `enc_block`'s work: measure the magnitude, snap the scale, quantise sixteen values. The layer loop read the two
    // counters above and nothing else, so it was free to move the boundary on during precisely those clocks.
    logic enc_running;
    always_ff @(posedge clk) begin
        if (clr)            enc_running <= 1'b0;
        else if (enc_done)  enc_running <= 1'b0;
        else if (col_start) enc_running <= 1'b1;
    end
    // `ENC_PEND` MEANS "THE ENCODER HAS WORK THAT HAS NOT LANDED", and the collector's half filled block counts. It used
    // to mean only "a finished block is waiting to be written", which was false in the three clocks between the last
    // value arriving and the encoder finishing. The layer loop reads this to decide when the boundary is quiet, so that
    // gap let the boundary move on with a block still in flight. Measured: the block then landed under the next layer's
    // descriptor, at address nought.
    assign enc_pend   = enc_pend_q | enc_running | (w_enc_en[ctx_q] & (col_full | (col_groups != 2'd0)));

    // THE LANE'S OWN FIRST SUM. The store read back is the accumulator store, which is one stage later. This takes the
    // lane array's output on its first write, so a wrong number here is the lane and a right number here is the store.
    logic acc_seen;
    always_ff @(posedge clk) begin
        if (clr) begin
            acc_seen <= 1'b0;
        end else if (acc_we && !acc_seen) begin
            raw_acc  <= acc_first;
            acc_seen <= 1'b1;
        end
    end

    // THE FIRE COUNT AT FULL WIDTH. One fire is one `lane_valid`, so this counts the same event without wrapping.
    always_ff @(posedge clk) begin
        if (clr) begin
            fires32 <= '0;
        end else if (lane_valid) begin
            fires32 <= fires32 + 32'd1;
        end
    end

    // THE ACCUMULATOR WRITE, COUNTED AND BOUNDED. If one write happens the store holds the last tile and every other
    // word is zero. If six writes all land on address zero the store also holds the last tile. The count and the highest
    // address tell those two apart in one word.
    // THE HIGHEST ADDRESS IS TEN BITS AND NOT EIGHT, AND THAT IS THE WHOLE POINT OF THE REGION RING'S OWN NUMBER. The
    // store has a thousand and twenty four words, so an address needs ten bits; this counter took the low eight and
    // compared those, which folds address sixteen onto address nought and cannot tell region three from region nought.
    // Measured on build 99 with eight bits: the highest address read twenty four and the prediction was forty seven, and
    // the fault was in the reading and not in the ring.
    //
    // THE LOW SIX BITS OF `acc_stats` ARE SPARE, and the three fields are packed so the whole word is answerable:
    //   31:22 the highest address written, ten bits, which for four regions of twelve words must read forty seven
    //   21:14 the writes, eight bits, which wraps and is only useful for a short run
    //   13:6  the fires, eight bits
    //   five to nought, nought
    logic [7:0]  accw_count, fire_count;
    logic [9:0]  accw_max;
    always_ff @(posedge clk) begin
        if (clr) begin
            accw_count <= 8'd0;
            accw_max   <= 10'd0;
            fire_count <= 8'd0;
        end else begin
            if (acc_we) begin
                accw_count <= accw_count + 8'd1;
                if (acc_addr[9:0] > accw_max) accw_max <= acc_addr[9:0];
            end
            if (lane_valid) fire_count <= fire_count + 8'd1;
        end
    end

    assign acc_stats = {accw_max[9:0], accw_count, fire_count, 6'd0};

    // WHAT THE LANE SAW ON THE FIRST FIRE. The store is proven good through the debug read and the fire count matches
    // the model, so the next question is whether the lane is fed from the same words. This captures the first fire's two
    // scale codes and the first payload of each block, all four lanes share them. Nothing else in the design reads it.
    logic first_done;
    always_ff @(posedge clk) begin
        if (clr) begin
            first_done <= 1'b0;
        end else if (lane_valid && !first_done) begin
            first_fire <= tap_first_fire;
            first_done <= 1'b1;
        end
    end

    // HOW MANY CLOCKS THE ENGINE SPENT BUSY SINCE THE LAST CLEAR. Read it before and after a run and the difference is
    // that run's own clock count, which turns the images per second from an arithmetic estimate into a measurement.
    always_ff @(posedge clk) begin
        if (clr)          busy_cycles <= 32'd0;
        else if (busy)    busy_cycles <= busy_cycles + 32'd1;
    end

endmodule
