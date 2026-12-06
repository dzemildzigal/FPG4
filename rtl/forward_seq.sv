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
    output logic [2:0]              phase       // last_pend, running and one spare bit, for the bench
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

    // THE STORE WRITE MUST COINCIDE WITH THE VALID, NOT TRAIL IT. The lanes hold their accumulators only while their
    // valid is high: one clock later they have cleared. A registered enable therefore wrote ZERO into every word of the
    // store, and the whole bench read back the bias and nothing else. `acc_we` is combinational and one clock wide.
    // ONE DRIVER ONLY: it is a continuous assign and nothing else assigns it, in this file or any other.
    // THE WALK NO LONGER WAITS. `hold` used to stop the walk for six clocks after every output element so the lanes
    // could report a drained pipeline. The lane now marks its own last block, so the walk runs straight through and the
    // store write happens in the background: measured, 224 clocks per image became 201.
    assign acc_we = acc_last;

    // THE THREE SIGNALS OF ONE STEP, and there is no phase counter any more.
    wire first_block = (kb == 8'd0);
    wire step        = running;                               // this clock advances the walk
    wire fire        = step && !first_block;                  // the lanes add the block the memory handed over
    // THE CLOSING FIRE IS AT `kb == kb_count`. The step at index `kb_count` reads nothing, and it fires with the block
    // that the step before it read, which is the LAST block there is. So the tile's final accumulation happens at
    // `kb == kb_count` and that is where the accumulator address must be latched.
    wire closing     = fire && (kb == kb_count);

    assign phase = {last_pend[AW], running, 1'b0};

    // THE LANE IS TOLD TO ADD ON THE FIRE CLOCK AND TO FINISH ON THE CLOSING ONE.
    assign lane_last = closing;

    // A read is presented every step except the last one, whose block index is past the end of the reduction axis. The
    // memory answers next clock, so the fire at step `kb` uses the block read at step `kb - 1`, and the fire at the
    // final step uses the last block there is.
    assign rd_en     = step && (kb < kb_count);
    assign rd_addr_a = ac_row + AW'(kb);

    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            rd_addr_w[k] = w_row + AW'(n0) + AW'(k);
        end
    end

    // THE FIRE, AND THE CLEAR ON THE FIRST STEP OF A TILE. The activation is the same for all four lanes: the four
    // outputs differ in the weight. `lane_clr` is a level on the first step, which is one clock, so the lanes clear
    // exactly once per tile and the block latched at that clock is the one fired at the next.
    always_comb begin
        lane_valid = fire;
        // THE LANE CLEARS ITSELF ON THE MARKER, so this is only the run's own reset. The old value, `step && first_block`,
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
            running   <= 1'b0;
            busy      <= 1'b0;
            done      <= 1'b0;
            fires     <= 8'd0;
            // `acc_addr` IS NOT RESET HERE. It has its own block below, and a second reset in this block made it a
            // signal with two drivers. Simulation resolved that one way and synthesis the other: measured on silicon,
            // six accumulator writes all landed on address zero, so the store held the last tile in word zero and
            // every other word read zero. The same class of fault as `acc_we`.
        end else begin
            if (fire) fires <= fires + 8'd1;

            // A START WHILE AN ANSWER IS STILL IN FLIGHT IS IGNORED, because that answer needs its own address.
            if (start && !running && !last_pend[AW]) begin
                running   <= 1'b1;
                busy      <= 1'b1;
                done      <= 1'b0;
                kb        <= 8'd0;
                n0        <= 8'd0;
                m         <= 8'd0;
                ac_row    <= ac_base;
                w_row     <= wc_base;
                row_off   <= '0;
            end else if (running) begin
                // THE WALK NEVER WAITS. Every step takes one clock, and the step at `kb == kb_count` is the closing
                // fire of one output element: it fires the last block read, so the next clock begins the next element.
                if (kb < kb_count) begin
                    kb    <= kb + 8'd1;
                    w_row <= w_row + AW'(n_count);
                end else begin
                    kb    <= 8'd0;
                    w_row <= wc_base;
                    if ((n0 + 8'(LANES)) < n_count) begin
                        n0 <= n0 + 8'(LANES);
                    end else begin
                        n0 <= 8'd0;
                        if ((m + 8'd1) < m_count) begin
                            m       <= m + 8'd1;
                            ac_row  <= ac_row + AW'(kb_count);
                            // THE SAME CLOCK AS `m`, SO THE TWO CANNOT DRIFT. `addr_c` samples them both before this
                            // edge, so the element being written uses the row it was computed in, not the next one.
                            row_off <= row_off + 16'(n_count);
                        end else begin
                            // ONLY THE FINAL ELEMENT raises the flag that holds `done` back until the write lands.
                            // Setting it on every element made `done` rise after the first one: measured, 2 fires and
                            // 1 accumulator write where the case needs 12 and 6.
                            running <= 1'b0;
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
    // THE DEPTH IS THE LANE'S SIX STAGES. `in_last` passes r1, r1b, r2, r3, r4 and `last_q` before the marker is raised,
    // so the answer and its address must be delayed by six. A wrong depth here shows up as answers in the wrong words.
    localparam int LAST_DLY = 6;

    // THE STORE'S ADDRESS IS THE ELEMENT INDEX DIVIDED BY THE LANE COUNT. It holds four elements per word, so a row of
    // eight outputs occupies two words and not eight. Writing the element index directly put every word at address
    // nought, four, eight and the bench read zeros where the accumulators should have been.
    // THE IMAGE OFFSET IS ADDED HERE, so a run leaves its answers where the previous one left its own. Without it every
    // image overwrote the last, which is why only the final image of a stream could ever be checked.
    logic [AW:0]   addr_c;
    logic [AW:0]   addr_pipe[LAST_DLY];

    // THE ELEMENT INDEX, THEN THE WORD IT LANDS IN. `n0` is the lane column offset and `row_off` is the whole rows
    // below it. The shift by two is wiring, so the only arithmetic left is one sixteen bit add for `elem_off` and one
    // eleven bit add for `acc_base`.
    wire  [15:0]   elem_off = row_off + 16'(n0);
    wire  [AW-1:0] word_off = elem_off >> 2;

    // THE TOP BIT SAYS "THIS WAS THE LAST ELEMENT OF THE RUN". The flag rides with the address through the same pipe, so
    // the write, its address and its "am I last" answer always belong to the same element.
    wire closing_last = closing && ((n0 + 8'(LANES)) >= n_count) && ((m + 8'd1) >= m_count);

    assign addr_c   = { closing_last, acc_base + word_off };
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
