// forward_seq.sv
//
// One building block: the sequencer that walks a GEMM tile through the tile memory and the four lanes.
//
// WHAT A GEMM TILE IS HERE. One output element of a block scaled GEMM is one FULL reduction axis, so a single
// lane produces it. Four lanes produce four output elements per walk, and they share one block of the activation
// because the four outputs differ in the weight and not in the input. The tile is therefore: one input row `m`,
// four output columns `n0` to `n0+3`, and every block `kb` along the reduction axis.
//
// ONE CLOCK FOR ONE ACCUMULATION, AND WHY IT USED TO BE SIX. The tile memory holds one block of sixteen payloads per
// address, and a step needs five blocks: one activation and four weights. When the memory had ONE read port those five
// reads took five clocks and the fire took a sixth, so sixty four multiplies cost six clocks and the memory port set the
// pace. `tile_mem_bank5` holds five copies, each with its own read port and its own address, so all five blocks answer
// in the SAME clock and a step is one clock. Measured before the change: 1,204 clocks per image, of which 980 were
// reads, 196 were fires and 28 were holds. The fire rate is now one per clock.
//
// THE FIRE USES THE BLOCKS THE MEMORY HANDS OVER ON THE SAME CLOCK. The memory is registered, so the address presented
// on clock n answers on clock n+1. The lanes therefore fire on clock n+1 with the answer for the address of clock n.
// Nothing is latched between the memory and the lanes, which is also why this file has no block wide registers: the
// lanes read the memory's output register directly.
//
// STEP BY STEP, for one tile:
//   step kb 0        clear the lanes and present the activation of block 0 and the four weights of block 0. Do not fire:
//                    the lanes have no block yet
//   step kb 1        fire with block 0. Present block 1
//   ...
//   step kb last     fire with the last block. The tile is done, so raise `hold`
// and `hold` waits for the lanes to answer, then the next tile begins with its first column.
`timescale 1ns/1ps

module forward_seq
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,          // the lanes this sequencer feeds
    parameter int unsigned AW    = 8           // the tile memory address width
)(
    input  logic                    clk,
    input  logic                    clr,       // synchronous reset
    input  logic                    start,     // begin a tile
    input  logic [7:0]              kb_count,  // blocks along the reduction axis, K divided by sixteen
    input  logic [7:0]              n_count,   // output elements of the layer, a multiple of LANES
    input  logic [7:0]              m_count,   // input rows of the layer, one output row per m
    input  logic [AW-1:0]           ac_base,   // first address of the activation area
    input  logic [AW-1:0]           wc_base,   // first address of the weight area
    // THE TWO STRIDES OF THE WEIGHT WALK, AND THEY ARE THE WHOLE DIFFERENCE BETWEEN THE FORWARD PASS AND A BACKWARD ONE.
    //
    // THE FORWARD PASS addresses its weights `wc_base + kb * n_count + n`: the block index along the reduction axis steps
    // by a whole output row, and the output column steps by one. `dW = A' dz` needs the SAME memory read with those two
    // strides EXCHANGED — `a_base + kb + n * img_blocks` — because there A is the operand whose 16 values lie along the
    // images, which is the reduction axis of that GEMM. `dA = dz W'` needs the forward formula unchanged, because W is
    // already stored with the classes along the reduction axis.
    //
    // SO THE TRANSPOSE IS TWO NUMBERS, NOT A COPY AND NOT A SECOND ENGINE. `w_swap` low keeps the forward pass exactly as
    // it was, bit for bit, which is what every existing bench and the board run depend on.
    input  logic                    w_swap,    // high: the two strides are exchanged, which is the dW walk
    input  logic [AW-1:0]           w_nst_in,  // the stride of one output column when swapped: the image block count
    // THE BATCHED STREAMED-WEIGHT WALK. High: the output groups are outer and the images inner (n0 outer, m inner), and
    // the weights sit in a compact two-buffer window instead of the full store: group g at `wc_base + (g&1)*kb*LANES`,
    // block (kb, lane k) at that base + kb*LANES + k. Only for the 1-D forward walk; the 2-D training walk ignores it.
    input  logic                    w_stream,
    // The number of weight supergroups the loader has finished. A streamed walk waits at a supergroup boundary
    // until the next supergroup is in its lane window.
    input  logic [31:0]             wbuf_loaded,
    // THE TRAINING MODE'S OWN STRIDES, ONE NUMBER PER ADDRESS AXIS. A tile store holds a tile's scale ONCE for its sixteen
    // banks, so a "block of sixteen values" in that store is one BANK of one TILE and consecutive reduction blocks are
    // sixteen flat addresses apart, not one. Four numbers express every layout this design has:
    //   inference store   ac_blk 1, ac_row kb_count, w_blk n_count, w_col 1
    //   training, dW      ac_blk 16, ac_row 16*img_blocks, w_blk 16, w_col 1
    //   training, dA      ac_blk 16, ac_row 16*class_blocks, w_blk 16, w_col 1
    input  logic                    st_mode,   // high: the four strides below are used instead of the inference ones
    input  logic [AW-1:0]           ac_blk_st, // how far one block along the reduction axis moves the activation address
    input  logic [AW-1:0]           ac_row_st, // how far one input row moves the activation address
    input  logic [AW-1:0]           w_blk_st,  // how far one block along the reduction axis moves the weight address
    input  logic [AW-1:0]           w_col_st,
    // THE 2-D TILE STRIDES (docs/rtl-plan.md 5.146). The training store is a grid of 16x16 tiles, one scale per tile, so
    // an element's address is `group * grp_stride + position = addr[3:0]` and the reduction block steps by ONE TILE:
    //   element e of a 16x16 tile  ->  tile (e >> 4) * grp_stride + (e & 15) * 16 ... see the comment at the address.
    input  logic [AW-1:0]           ac_grp_st,  // how far one group of sixteen ROWS moves the activation address
    input  logic [AW-1:0]           w_grp_st,

    // the five tile memory read ports: bank 0 is the activation, banks 1 to LANES are the weights
    output logic                    rd_en,
    output logic [AW-1:0]           rd_addr_a,
    output logic [AW-1:0]           rd_addr_w[LANES],
    input  payload_t                rd_block_a[BLOCK],
    input  scale_t                  rd_scale_a,
    input  payload_t                rd_block_w[LANES][BLOCK],
    input  scale_t                  rd_scale_w[LANES],

    // the lanes
    output logic                    lane_clr,
    output logic                    lane_valid,
    // THE MARKER OF THE LAST BLOCK OF AN OUTPUT ELEMENT. It leaves here in the same clock as `lane_valid` and travels
    // with the block through the lane, so the lane knows when its accumulator is final without a bubble.
    output logic                    lane_last,
    output payload_t                ia[LANES][BLOCK],
    output payload_t                iw[LANES][BLOCK],
    output scale_t                  sc_a[LANES],
    output scale_t                  sc_w[LANES],
    // THE LAST BLOCK OF THE TILE HAS LANDED, FROM THE LANES. It is one clock after the accumulator took the final
    // block, which is the clock the register holds the finished sum and the clock the store must write it on.
    input  logic                    acc_last,

    // the accumulator store
    output logic                    acc_we,
    output logic [AW-1:0]           acc_addr,
    input  logic [AW-1:0]           acc_base,   // the accumulator word of this image, so every image keeps its own

    output logic                    busy,
    output logic                    done,
    output logic [7:0]              fires,      // how many times the lanes were told to add, for the bench
    output logic [2:0]              phase,      // last_pend, running and one spare bit, for the bench
    // One clock when a streamed-weight supergroup is finished: the walker is done with that weight buffer.
    output logic                    super_done
);

    // The block index along the reduction axis, the four output columns and the input row.
    logic [7:0]            kb;
    logic [7:0]            n0;
    logic [7:0]            m;
    logic                  running;
    // THE LAST WRITE MUST LAND BEFORE `done`. The store write is registered, so it happens one clock after the
    // valid that asks for it. Setting `done` at the valid let the last write happen after the engine said it was
    // finished, and the bench read a word that was not written yet. This flag holds the answer until the write.
    // THE LAST ELEMENT'S FLAG TRAVELS WITH ITS ADDRESS, not with the walk. Set at the closing fire and read by the
    // next `acc_we`, it named the wrong element whenever two elements were in flight: measured, a six element case
    // raised `done` on the fifth write.
    wire  [AW:0]           last_pend;

    // THE ACTIVATION BASE IS LATCHED FOR THE RUN, AND IT USED TO BE A LIVE WIRE. `addr_c` adds it on the closing clock,
    // so a base that moved while the run was in flight put the answer in another image's word. With one context the base
    // cannot move during a run and the live wire was safe; with two it can, and `rtl-plan` 5.75 names it.
    logic [AW-1:0]         base_q;

    // THE THREE COUNTS AND THE WEIGHT BASE ARE LATCHED TOO, AND THEY ARE THE SAME RULE. They arrive from the descriptor
    // the loop is addressing, and with two contexts that address moves to the other context while this run is in flight.
    // `closing` compares the fired block against `kb_count - 1`, and the last element test compares the column and the row
    // against the counts. A count that moves mid run means no closing ever fires, `last_pend` never rises, `busy` never
    // clears, and the engine waits for a `done` that cannot come. Measured at clock 21,384 of `tb_board_path`: the
    // sequencer held `busy` with `running` low, no fire pending and counts for a layer this run was not running.
    logic [7:0]            kb_q;
    logic [7:0]            n_q;
    logic [7:0]            m_q;
    logic [AW-1:0]         wc_q;

    // AN EMPTY RUN MUST NOT HANG. `closing` compares against `kb_count - 1`, so a layer whose block count is nought makes
    // that comparison against two hundred and fifty five, no closing ever fires, `busy` never clears, and the engine
    // waits for a `done` that cannot come. Measured with two contexts: one run of a batch started on an address the
    // descriptor table did not hold, and the whole machine stopped with `busy` high and nothing running.
    wire  empty = (kb_count == 8'd0) || (n_count == 8'd0) || (m_count == 8'd0);

    // RUNNING BASES INSTEAD OF MULTIPLIES. The address used to be `ac_base + kb + m * kb_count` and
    // `wc_base + kb * n_count + n0`, and those two multiplies sat in the path from the phase register to the memory's
    // address port. The block design measured that path at minus 0.446 ns over twelve levels. All three products only
    // ever change when their counter changes, so each is kept in a register and stepped by a constant: `ac_row` steps
    // by `kb_count` when the row advances, `w_row` steps by `n_count` when the block index advances, and `row_off`
    // steps by `n_count` when `m` advances.
    //
    // THE THIRD ONE WAS THE WORST PATH IN THE WHOLE DESIGN UNTIL BUILD 67. `m * n_count` sat in the store's address,
    // and on the routed build 66 checkpoint the path from `m_reg[3]` to `addr_pipe_reg[3][8]` measured 8.667 ns over
    // ten levels: five carry chains for the multiply and the two adds, and a first net with FANOUT 25 feeding every
    // partial product that cost 1.064 ns on its own. Four nets carried 66 per cent of the route.
    logic [AW-1:0]         ac_row;
    logic [AW-1:0]         w_row;

    // `row_off` HOLDS `m * n_count`, AND IT IS SIXTEEN BITS AND NOT ELEVEN. The line it replaces evaluated the product
    // at eleven bits, so it wrapped at 2,048. No layer here reaches that, because a layer holds at most 64 outputs, so
    // the old width was not a live fault. Sixteen bits remove the trap for free and cost nothing measurable.
    logic [15:0]           row_off;

    // THE WEIGHT WALK'S TWO STEPS, LATCHED WITH THE RUN. `w_kst` is how far one block along the reduction axis moves the
    // weight address: a whole output row in the forward walk, `n_count`, and ONE when the strides are exchanged.
    // weight address, `w_nst` is how far one output column moves it, and `n_off` holds `n0 * w_nst` so that the column
    // multiply never sits in the path to the memory's address port.
    logic [AW-1:0]         w_kst_q;
    logic [AW-1:0]         w_nst_q;
    logic [AW-1:0]         n_off;

    // THE BATCHED WALK'S OWN STATE, LATCHED AT THE START: the mode, the compact group length (kb_count * LANES), the
    // current group's base and the buffer parity (0: buffer 0 at wc_base, 1: buffer 1 at wc_base + wgrp).
    localparam int unsigned LSH = $clog2(LANES);
    // The weight-window address uses the low nine bits: {buffer_parity, q, kb}, where q is the group inside the
    // sixteen-output supergroup and kb is the reduction block. The upper address bits are zero.
    localparam int unsigned WIN_AW = 9;
    localparam int unsigned QW     = (LANES < 16) ? $clog2(16 / LANES) : 1;
    localparam int unsigned KBW    = WIN_AW - 1 - QW;
    // Supergroup index shift: one supergroup is 16 outputs when LANES <= 16 and LANES outputs when LANES > 16.
    localparam int unsigned SG_SH  = (LANES > 16) ? LSH : 4;
    logic                  w_stream_q;
    logic                  tr_stream_q;
    logic [AW-1:0]         wgrp_q;
    logic [AW-1:0]         wg_base_q;
    logic                  wtgl_q;

    // THE 2-D ADDRESS MULTIPLIES ARE RUNNING BASES TOO. The tiled form is
    //   ac  = ac_base + (m >> 4) * ac_grp_st + (m & 15) + kb * ac_blk_st
    //   wc  = wc_base + (n0 >> 4) * w_grp_st + (n0 & 15 + k) + kb * w_blk_st
    // (n0 is always a multiple of LANES, so n0 + k never crosses a sixteen boundary). Written as multiplies these
    // inferred cascaded DSP48E1s in the block design's module-reference synthesis and measured minus 1.94 ns at
    // 100 MHz, and under -max_dsp 0 they became a seventeen-level LUT multiply. Each product changes only when its
    // counter changes, so each is a register stepped by its stride:
    //   ac_grp  (m >> 4) * ac_grp_st   steps when m crosses 16
    //   ac_kb   kb * ac_blk_st         steps with kb, zero on the wrap
    //   w_grp   (n0 >> 4) * w_grp_st   steps when n0 crosses 16
    //   w_kb    kb * w_blk_st          steps with kb, zero on the wrap
    logic [AW-1:0]         ac_grp, ac_kb, w_grp, w_kb;

    // THE FIRE'S OWN RECORD, LATCHED IN THE CYCLE THE LANE TAKES THE BLOCK. Everything a bench has ever read from outside this
    // block has been the memory's output register, which moves on; these do not. They are internal on purpose: a debug port
    // would have to be tied off in four instantiations, and an unconnected port is `z` (fault 165).
    logic [7:0]            dbg_kb;
    logic [7:0]            dbg_n0;
    logic [7:0]            dbg_m;
    payload_t              dbg_ia[BLOCK];
    payload_t              dbg_iw[BLOCK];
    scale_t                dbg_sca;
    scale_t                dbg_scw;
    logic                  dbg_valid;
    logic                  dbg_last;
    logic [AW-1:0]         dbg_wa;
    logic [AW-1:0]         dbg_aa;
    logic                  w_swap_q;
    logic                  st_mode_q;
    logic [AW-1:0]         ac_blk_st_q;
    logic [AW-1:0]         w_blk_st_q;
    logic [AW-1:0]         ac_row_st_q;
    logic [AW-1:0]         ac_grp_st_q;
    logic [AW-1:0]         w_grp_st_q;
    logic [AW-1:0]         ac_base_r;
    logic [AW-1:0]         wc_base_r;

    // THE ADDRESS THE READ PRESENTED, HELD ONE CLOCK SO A FIRE CAN NAME ITS OWN BLOCK.
    logic [AW-1:0] wa_hold, aa_hold;
    always_ff @(posedge clk) begin
        if (rd_en) begin
            wa_hold <= rd_addr_w[0];
            aa_hold <= rd_addr_a;
        end
    end

    // THE ELEMENT OF THE FIRE, WHICH IS NOT THE ELEMENT OF THE READ. The read runs one clock ahead of the fire, so at the
    // boundary of two output elements the block on the wires belongs to the element that is finishing. These four
    // registers travel with the block: its index along the reduction axis, the two counters of its element, and the word
    // its answer lands in. `ans_v` says the memory handed a block over last clock.
    logic [7:0]            f_kb;
    logic [7:0]            f_n0;
    logic [7:0]            f_m;
    logic [15:0]           f_off;
    logic                  ans_v;

    // THE STORE WRITE MUST COINCIDE WITH THE VALID, NOT TRAIL IT. The lanes hold their accumulators only while their
    // valid is high: one clock later they have cleared. A registered enable therefore wrote ZERO into every word of the
    // store, and the whole bench read back the bias and nothing else. `acc_we` is combinational and one clock wide.
    // ONE DRIVER ONLY: it is a continuous assign and nothing else assigns it, in this file or any other.
    // THE WALK NO LONGER WAITS. `hold` used to stop the walk for six clocks after every output element so the lanes
    // could report a drained pipeline. The lane now marks its own last block, so the walk runs straight through and the
    // store write happens in the background: measured, 224 clocks per image became 201.
    assign acc_we = acc_last;

    // THE THREE SIGNALS OF ONE STEP, AND THE FIRE IS ONE CLOCK BEHIND THE READ.
    //
    // LEVER TEN. The walk used to visit `kb` from nought to `kb_count` and read on every index below `kb_count`, so the
    // closing clock of an output element had nothing to fire and the first clock of the next element had nothing to fire
    // either. That is one dead clock per output group, which is the `1.0000` per group that `docs/rtl-plan.md` 5.63
    // measured at twenty shapes and named the read fill clock: thirty five clocks an image on the three layer model.
    //
    // The read now runs on every clock and `kb` wraps at `kb_count - 1`, so the blocks arrive one a clock with no gap.
    // The fire follows the read by one clock, and at a boundary it belongs to the element that is FINISHING while the
    // read already belongs to the element that is STARTING. That is why the element travels in `f_*` beside the block.
    // A streamed walk waits at a supergroup boundary until its weight buffer is loaded. Non-streamed runs ignore it.
    // Training streaming preloads the whole layer into the lane window; it never waits on the forward loader.
    wire sg_ready    = tr_stream_q || !w_stream_q || (32'(n0 >> SG_SH) < wbuf_loaded);
    wire step        = running && sg_ready;                   // this clock advances the walk and presents a read
    wire fire        = ans_v;                                 // the memory handed this block over last clock
    wire closing     = fire && (kb_q != 8'd0) && (f_kb == (kb_q - 8'd1));  // last block of its element

    assign phase = {last_pend[AW], running, 1'b0};

    // THE LANE IS TOLD TO ADD ON THE FIRE CLOCK AND TO FINISH ON THE CLOSING ONE.
    assign lane_last = closing;

    // A READ IS PRESENTED ON EVERY STEP, and the memory answers next clock. The fire at a clock therefore uses the block
    // read at the clock before, which is what `ans_v` carries.
    assign rd_en     = step;
    // THE INFERENCE EXPRESSION IS KEPT VERBATIM. The training form is a separate branch, so no inference run can move.
    //
    // THE TRAINING FORM IS A 2-D TILE WALK AND IT IS ONE LINE OF WIRING. `m` is the output element and the tile holds
    // sixteen of them side by side, so `m >> 4` picks the GROUP of sixteen and `m & 15` picks the position inside the
    // tile's bank field; `kb` then steps a whole tile, because one tile's scale covers one block of sixteen along the
    // reduction axis for each of its sixteen elements.
    wire [AW-1:0] ac_2d = ac_base_r + ac_grp + AW'(m & 15) + ac_kb;
    assign rd_addr_a = st_mode_q ? ac_2d : (ac_row + AW'(kb));

    // ONE OUTPUT COLUMN IS `n_off` PLUS THE LANE'S OWN OFFSET. `k * w_nst_q` is built as a running sum of w_nst_q
    // (`w_lane_off[k] = w_lane_off[k-1] + w_nst_q`), NOT as a multiply: at LANES=32/64 the multiply in every lane
    // synthesized into a separate LUT multiplier and bloated the lane sweep.
    //
    // ABOVE SIXTEEN LANES THE WEIGHT ADDRESS IS THE SAME FOR EVERY LANE. The
    // streaming window holds one record per lane at one shared address `{parity, 0, kb}`.
    // The per-lane running-sum adders are only needed by the old tile-store path, which
    // stops at four lanes; at LANES=64 that dead chain cost about 1,000 LUT.
    generate
        if (LANES > 16) begin : g_wide_stream_addr
            always_comb begin
                logic par_w;
                if (st_mode_q && w_stream_q) begin
                    // Training stage 2: the whole layer's weights are preloaded in the lane windows.
                    // Address = {feature supergroup, reduction block kb}, low seven bits.
                    for (int k = 0; k < LANES; k++)
                        rd_addr_w[k] = AW'(((16'(n0) >> LSH) << 3) | (16'(kb) & 16'd7));
                end else begin
                    // The legacy host-window fixture reads parity zero (Z) or one (W) by its swap bit.
                    par_w = st_mode_q ? w_swap_q : ((n0 >> SG_SH) & 8'd1);
                    for (int k = 0; k < LANES; k++)
                        rd_addr_w[k] = AW'({par_w, QW'(1'b0), KBW'(kb)});
                end
            end
        end else begin : g_narrow_addr
            logic [AW-1:0] w_lane_off[LANES];
            always_comb begin
                w_lane_off[0] = '0;
                for (int k = 1; k < LANES; k++) w_lane_off[k] = w_lane_off[k-1] + w_nst_q;
                for (int k = 0; k < LANES; k++) begin
                    if (st_mode_q && w_stream_q) begin
                        rd_addr_w[k] = AW'(((16'(n0) >> LSH) << 3) | (16'(kb) & 16'd7));
                    end else if (st_mode_q) begin
                        rd_addr_w[k] = wc_base_r + w_grp + AW'(n0 & 8'd15) + AW'(k) + w_kb;
                    end else if (w_stream_q) begin
                        logic par_w;
                        par_w = (n0 >> SG_SH) & 8'd1;
                        if (LANES < 16)
                            rd_addr_w[k] = AW'({par_w, QW'((n0 >> LSH) & ((16 / LANES) - 1)), KBW'(kb)});
                        else
                            rd_addr_w[k] = AW'({par_w, QW'(1'b0), KBW'(kb)});
                    end else begin
                        rd_addr_w[k] = w_swap_q ? (w_row + n_off + w_lane_off[k])
                                                : (w_row + AW'(n0) + AW'(k));
                    end
                end
            end
        end
    endgenerate

    // THE FIRE, AND THE CLEAR ON THE FIRST STEP OF A TILE. The activation is the same for all four lanes: the four
    // outputs differ in the weight. `lane_clr` is a level on the first step, which is one clock, so the lanes clear
    // exactly once per tile and the block latched at that clock is the one fired at the next.
    always_comb begin
        lane_valid = fire;
        // THE LANE CLEARS ITSELF ON THE MARKER, so this is only the run's own reset. The old value, `step && (kb == 0)`,
        // cleared the accumulator six clocks BEFORE the previous element's sum had arrived, which is why the walk had to
        // stand still until the pipeline drained.
        lane_clr   = clr;
        for (int k = 0; k < LANES; k++) begin
            ia[k]   = rd_block_a;
            sc_a[k] = rd_scale_a;
            iw[k]   = rd_block_w[k];
            sc_w[k] = rd_scale_w[k];
        end
    end

    // THE WALK. One step per block, then the columns, then the rows.
    always_ff @(posedge clk) begin
        if (clr) begin
            kb        <= 8'd0;
            n0        <= 8'd0;
            m         <= 8'd0;
            ac_row    <= '0;
            w_row     <= '0;
            row_off   <= '0;
            w_kst_q   <= AW'(1);
            w_nst_q   <= AW'(1);
            w_swap_q  <= 1'b0;
            w_stream_q  <= 1'b0;
            tr_stream_q <= 1'b0;
            wgrp_q      <= '0;
            wg_base_q   <= '0;
            wtgl_q      <= 1'b0;
            st_mode_q <= 1'b0;
            ac_blk_st_q <= AW'(1);
            w_blk_st_q  <= AW'(1);
            ac_row_st_q <= AW'(1);
            ac_grp_st_q <= AW'(1);
            w_grp_st_q  <= AW'(1);
            ac_base_r   <= '0;
            wc_base_r   <= '0;
            ac_grp    <= '0;
            ac_kb     <= '0;
            w_grp     <= '0;
            w_kb      <= '0;
            n_off     <= '0;
            running   <= 1'b0;
            busy      <= 1'b0;
            done      <= 1'b0;
            base_q    <= '0;
            kb_q      <= 8'd0;
            n_q       <= 8'd0;
            m_q       <= 8'd0;
            wc_q      <= '0;
            fires     <= 8'd0;
            ans_v     <= 1'b0;
            f_kb      <= 8'd0;
            f_n0      <= 8'd0;
            f_m       <= 8'd0;
            f_off     <= '0;
            dbg_valid <= 1'b0;
            dbg_last  <= 1'b0;
            super_done <= 1'b0;
            dbg_kb    <= '0;
            dbg_n0    <= '0;
            dbg_m     <= '0;
            dbg_sca   <= '0;
            dbg_scw   <= '0;
            // `acc_addr` IS NOT RESET HERE. It has its own block below, and a second reset in this block made it a
            // signal with two drivers. Simulation resolved that one way and synthesis the other: measured on silicon,
            // six accumulator writes all landed on address zero, so the store held the last tile in word zero and
            // every other word read zero. The same class of fault as `acc_we`.
        end else begin
            super_done <= 1'b0;
            if (fire) fires <= fires + 8'd1;

            // THE ANSWER FLAG AND THE ELEMENT OF THE ANSWER. A read presented on this clock is answered on the next one,
            // so both travel one clock behind the walk and both HOLD while the walk is stopped, which is what lets the
            // last fire happen after `running` has gone low.
            ans_v <= step;
            // THE FIRE'S RECORD
            dbg_valid <= fire;
            if (fire) begin
                dbg_kb  <= f_kb;
                dbg_wa  <= wa_hold;
                dbg_aa  <= aa_hold;
                dbg_n0  <= f_n0;
                dbg_m   <= f_m;
                dbg_sca <= rd_scale_a;
                dbg_scw <= rd_scale_w[0];
                for (int i = 0; i < BLOCK; i++) begin
                    dbg_ia[i] <= rd_block_a[i];
                    dbg_iw[i] <= rd_block_w[0][i];
                end
            end
            dbg_last <= lane_last;
            if (step) begin
                f_kb  <= kb;
                f_n0  <= n0;
                f_m   <= m;
                f_off <= row_off + 16'(n0);
            end

            // A START WHILE AN ANSWER IS STILL IN FLIGHT IS IGNORED, because that answer needs its own address.
            if (start && !running && !last_pend[AW]) begin
                if (empty) begin
                    // FINISHED AT ONCE, AND SAID SO. A run with no blocks, no outputs or no rows has nothing to walk, so
                    // it reports `done` on the same clock it is taken. It cannot be confused with a real run, because a
                    // real run raises `fires` and this one leaves it alone. The alternative is a hang, and `rtl-plan`
                    // 5.74 says a hang must be a named fault.
                    busy    <= 1'b0;
                    done    <= 1'b1;
                end else begin
                    running   <= 1'b1;
                    busy      <= 1'b1;
                    done      <= 1'b0;
                    // THE STRIDES AND THE MODE BELONG TO THE RUN, and they were only being copied in the reset. Every run
                    // therefore walked with the reset values: mode nought, every stride one. `tb_tile_addr` read address
                    // 1 where the tiled form says 16 — the forward expression, with `st_mode_q` stuck at nought.
                    st_mode_q   <= st_mode;
                    // the batched streamed-weight walk is a 1-D forward mode only; the 2-D training walk never enters it
                    w_stream_q  <= w_stream;
                    tr_stream_q <= w_stream && st_mode;
                    wgrp_q      <= AW'(kb_count) << LSH;
                    wg_base_q   <= wc_base;
                    wtgl_q      <= 1'b0;
                    ac_blk_st_q <= ac_blk_st;
                    // THE WEIGHT BLOCK STEP WAS LATCHED ONLY IN THE RESET. It stayed at one for every run, so the walk
                    // read bank after bank of ONE tile instead of a block of sixteen addresses per reduction step: kb 1
                    // came back as address 1025 where the store holds that block at 1040. Fault 201's rule, broken again
                    // in the same file it was written for.
                    w_blk_st_q  <= w_blk_st;
                    ac_grp_st_q <= ac_grp_st;
                    w_grp_st_q  <= w_grp_st;
                    ac_base_r   <= ac_base;
                    wc_base_r   <= wc_base;
                    ac_grp    <= '0;
                    ac_kb     <= '0;
                    w_grp     <= '0;
                    w_kb      <= '0;
                    kb        <= 8'd0;
                    n0        <= 8'd0;
                    m         <= 8'd0;
                    ac_row    <= ac_base;
                    w_row     <= wc_base;
                    row_off   <= '0;
                    base_q    <= acc_base;
                    kb_q      <= kb_count;
                    n_q       <= n_count;
                    m_q       <= m_count;
                    wc_q      <= wc_base;
                end
            end else if (running && sg_ready) begin
                // THE WALK NEVER WAITS AND NEVER LEAVES A GAP. `kb` visits nought to `kb_count - 1` and the read runs on
                // every one of them, so the memory hands over one block per clock from the first to the last. The loop
                // used to wrap one index later, which is the clock this lever removes.
                if ((kb + 8'd1) < kb_q) begin
                    kb    <= kb + 8'd1;
                    ac_kb <= ac_kb + ac_blk_st_q;
                    w_kb  <= w_kb  + w_blk_st_q;
                    // THE FORWARD STEP IS `n_q`, VERBATIM AS IT WAS; the swapped walk steps by one block.
                    // THE BLOCK STEP: the inference walk steps by a whole output row, the swapped walk by one, the
                    // tile store by sixteen.
                    w_row <= st_mode_q ? (w_row + w_kst_q)
                           : (w_stream_q ? (w_row + AW'(LANES))
                           : (w_swap_q ? (w_row + AW'(1)) : (w_row + AW'(n_q))));
                end else begin
                    kb    <= 8'd0;
                    ac_kb <= '0;
                    w_kb  <= '0;
                    if (w_stream_q && !st_mode_q) begin
                        // N0 OUTER, M INNER. One output group of four columns stays in its compact buffer while every
                        // image of the batch walks the reduction axis with it; the two buffers alternate by group.
                        if ((m + 8'd1) < m_q) begin
                            m       <= m + 8'd1;
                            ac_row  <= ac_row + AW'(kb_q);
                            row_off <= row_off + 16'(n_q);
                            w_row   <= wg_base_q;             // the same weight group again, for the next image
                        end else begin
                            m       <= 8'd0;
                            ac_row  <= ac_base_r;
                            row_off <= '0;
                            if ((n0 + 8'(LANES)) < n_q) begin
                                n0        <= n0 + 8'(LANES);
                                if (((n0 & 8'd15) + 8'(LANES)) >= 8'd16) begin
                                    w_grp <= w_grp + w_grp_st_q;
                                    super_done <= 1'b1;
                                end
                                wg_base_q <= wc_base_r + (wtgl_q ? '0 : wgrp_q);
                                wtgl_q    <= ~wtgl_q;
                                w_row     <= wc_base_r + (wtgl_q ? '0 : wgrp_q);
                            end else begin
                                n0        <= 8'd0;
                                n_off     <= '0;
                                w_grp     <= '0;
                                wg_base_q <= wc_base_r;
                                wtgl_q    <= 1'b0;
                                running   <= 1'b0;
                                super_done <= 1'b1;
                            end
                        end
                    end else begin
                        w_row <= wc_q;
                        if ((n0 + 8'(LANES)) < n_q) begin
                            n0    <= n0 + 8'(LANES);
                            if (((n0 & 8'd15) + 8'(LANES)) >= 8'd16) w_grp <= w_grp + w_grp_st_q;
                            if (w_swap_q) n_off <= n_off + (w_nst_q << LSH);
                        end else begin
                            // THE COLUMN OFFSET WRAPS WITH THE COLUMN. `n_off` carries `n0 * w_nst` so the multiply stays out
                            // of the memory's path; leaving it standing when `n0` wrapped walked the next row at the end of
                            // the previous one, which is how `tb_fwd_engine` read 355 where the model says 39.
                            n0    <= 8'd0;
                            n_off <= '0;
                            w_grp <= '0;
                            if ((m + 8'd1) < m_q) begin
                                m       <= m + 8'd1;
                                if ((m & 8'd15) == 8'd15) ac_grp <= ac_grp + ac_grp_st_q;
                                ac_row  <= (st_mode_q ? (ac_row + ac_row_st_q) : (ac_row + AW'(kb_q)));
                                // THE SAME CLOCK AS `m`, SO THE TWO CANNOT DRIFT. `addr_c` samples them both before this
                                // edge, so the element being written uses the row it was computed in, not the next one.
                                row_off <= row_off + 16'(n_q);
                            end else begin
                                // ONLY THE FINAL ELEMENT raises the flag that holds `done` back until the write lands.
                                // Setting it on every element made `done` rise after the first one: measured, 2 fires and
                                // 1 accumulator write where the case needs 12 and 6.
                                running <= 1'b0;
                            end
                        end
                    end
                end
            end

            if (acc_we && last_pend[AW]) begin
                done <= 1'b1;
                busy <= 1'b0;
            end
        end
    end

    // THE STORE'S ADDRESS TRAVELS WITH THE ANSWER. It used to be latched at the closing fire and held, because the walk
    // stood still for six clocks and nothing else could change it. The walk no longer stands still, so on a short
    // element the NEXT element's closing fire latched a new address before the previous answer arrived: measured, six
    // elements produced five writes and every element below the last kept its neighbour's number. The address now goes
    // through a pipe of exactly the same depth as the lane's marker, so it arrives on the clock the marker arrives.
    // THE DEPTH IS THE LANE'S SEVEN STAGES. `in_last` passes r0, r1, r1b, r2, r3, r4 and `last_q` before the marker is
    // raised, so the answer and its address must be delayed by seven. A wrong depth here shows up as answers in the
    // wrong words or a run that never finishes.
    localparam int LAST_DLY = 7;

    // THE STORE'S ADDRESS IS THE ELEMENT INDEX DIVIDED BY THE LANE COUNT. It holds four elements per word, so a row of
    // eight outputs occupies two words and not eight. Writing the element index directly put every word at address
    // nought, four, eight and the bench read zeros where the accumulators should have been.
    // THE IMAGE OFFSET IS ADDED HERE, so a run leaves its answers where the previous one left its own. Without it every
    // image overwrote the last, which is why only the final image of a stream could ever be checked.
    logic [AW:0]   addr_c;
    (* shreg_extract = "no" *) logic [AW:0] addr_pipe[LAST_DLY];

    // THE ELEMENT INDEX, THEN THE WORD IT LANDS IN. `f_n0` is the lane column offset of the element the answer belongs
    // to and `f_off` is that element's whole index, so the two are sampled together at the read and cannot drift apart at
    // an element boundary. The shift by two is wiring, so the only arithmetic left is one eleven bit add for `acc_base`.
    // WHEN THE OUTPUT WIDTH FITS INSIDE THE LANE COUNT, ONE ROW IS ONE ACCUMULATOR WORD. Shifting `f_off` by
    // `LSH` divides by LANES, so with LANES=64 and a 16-wide training output rows 0 to 3 all landed in word 0 and
    // the drain read rows that were never written. For `st_mode` and `n_q <= LANES` the row itself is the word index.
    wire  [AW-1:0] word_off = (st_mode_q && (n_q <= 8'(LANES)))
                            ? AW'(f_m)
                            : AW'(f_off >> LSH);

    // THE TOP BIT SAYS "THIS WAS THE LAST ELEMENT OF THE RUN". The flag rides with the address through the same pipe, so
    // the write, its address and its "am I last" answer always belong to the same element. It is read from the element of
    // the FIRE and not from the walk, which is one block ahead at the boundary.
    wire closing_last = closing && ((f_n0 + 8'(LANES)) >= n_q) && ((f_m + 8'd1) >= m_q);

    // THE LATCHED BASE, NOT THE LIVE ONE: an answer belongs to the image that started the run.
    assign addr_c   = { closing_last, base_q + word_off };
    assign acc_addr = addr_pipe[LAST_DLY-1][AW-1:0];
    assign last_pend = addr_pipe[LAST_DLY-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < LAST_DLY; i++) addr_pipe[i] <= '0;
        end else begin
            addr_pipe[0] <= addr_c;
            for (int i = 1; i < LAST_DLY; i++) addr_pipe[i] <= addr_pipe[i-1];
        end
    end

endmodule
