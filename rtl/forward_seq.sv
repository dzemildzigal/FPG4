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
    output payload_t                ia[LANES][BLOCK],
    output payload_t                iw[LANES][BLOCK],
    output scale_t                  sc_a[LANES],
    output scale_t                  sc_w[LANES],
    // THE LAST BLOCK OF THE TILE, FROM THE LANES. `acc_valid` is one clock wide per fire, so with the walk firing every
    // clock it is high every clock and it cannot say which pulse carries the finished sum. `acc_last` can: it is the one
    // valid with nothing behind it in the lane pipeline, which is exactly the clock the accumulator is final.
    input  logic                    acc_last,

    // the accumulator store
    output logic                    acc_we,
    output logic [AW-1:0]           acc_addr,
    input  logic [AW-1:0]           acc_base,   // the accumulator word of this image, so every image keeps its own

    output logic                    busy,
    output logic                    done,
    output logic [7:0]              fires,      // how many times the lanes were told to add, for the bench
    output logic [2:0]              phase       // hold, running and one spare bit, for the bench
);

    // The block index along the reduction axis, the four output columns and the input row.
    logic [7:0]            kb;
    logic [7:0]            n0;
    logic [7:0]            m;
    logic                  running;
    logic                  hold;      // the walk is paused until the lanes answer
    // THE LAST WRITE MUST LAND BEFORE `done`. The store write is registered, so it happens one clock after the
    // valid that asks for it. Setting `done` at the valid let the last write happen after the engine said it was
    // finished, and the bench read a word that was not written yet. This flag holds the answer until the write.
    logic                  last_pend;

    // RUNNING BASES INSTEAD OF MULTIPLIES. The address used to be `ac_base + kb + m * kb_count` and
    // `wc_base + kb * n_count + n0`, and those two multiplies sat in the path from the phase register to the memory's
    // address port. The block design measured that path at minus 0.446 ns over twelve levels. Both products only ever
    // change when their counter changes, so each is kept in a register and stepped by a constant: `ac_row` steps by
    // `kb_count` when the row advances, `w_row` steps by `n_count` when the block index advances.
    logic [AW-1:0]         ac_row;
    logic [AW-1:0]         w_row;

    // THE STORE WRITE MUST COINCIDE WITH THE VALID, NOT TRAIL IT. The lanes hold their accumulators only while their
    // valid is high: one clock later they have cleared. A registered enable therefore wrote ZERO into every word of the
    // store, and the whole bench read back the bias and nothing else. `acc_we` is combinational and one clock wide.
    // ONE DRIVER ONLY: it is a continuous assign and nothing else assigns it, in this file or any other.
    assign acc_we = acc_last && hold;

    // THE THREE SIGNALS OF ONE STEP, and there is no phase counter any more.
    wire first_block = (kb == 8'd0);
    wire step        = running && !hold;                      // this clock advances the walk
    wire fire        = step && !first_block;                  // the lanes add the block the memory handed over
    // THE CLOSING FIRE IS AT `kb == kb_count`. The step at index `kb_count` reads nothing, and it fires with the block
    // that the step before it read, which is the LAST block there is. So the tile's final accumulation happens at
    // `kb == kb_count` and that is where the accumulator address must be latched.
    wire closing     = fire && (kb == kb_count);

    assign phase = {hold, running, 1'b0};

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
        lane_clr   = step && first_block;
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
            running   <= 1'b0;
            busy      <= 1'b0;
            done      <= 1'b0;
            fires     <= 8'd0;
            hold      <= 1'b0;
            last_pend <= 1'b0;
            // `acc_addr` IS NOT RESET HERE. It has its own block below, and a second reset in this block made it a
            // signal with two drivers. Simulation resolved that one way and synthesis the other: measured on silicon,
            // six accumulator writes all landed on address zero, so the store held the last tile in word zero and
            // every other word read zero. The same class of fault as `acc_we`.
        end else begin
            if (fire) fires <= fires + 8'd1;

            if (start && !running) begin
                running   <= 1'b1;
                busy      <= 1'b1;
                done      <= 1'b0;
                hold      <= 1'b0;
                kb        <= 8'd0;
                n0        <= 8'd0;
                m         <= 8'd0;
                ac_row    <= ac_base;
                w_row     <= wc_base;
            end else if (hold) begin
                // THE WALK WAITS FOR THE LANES. Their accumulator is six clocks deep, so the four numbers of the tile
                // just finished are still travelling when the next tile would begin. Clearing the lanes for the next
                // tile immediately, which this sequencer first did, wiped that accumulator before it could be stored
                // and the store filled with zeros. The walk stops until `acc_last` says the LAST block has landed.
                if (acc_last) begin
                    hold <= 1'b0;
                    kb   <= 8'd0;
                    if (n0 + 8'(LANES) < n_count) begin
                        n0 <= n0 + 8'(LANES);
                    end else begin
                        n0 <= 8'd0;
                        if (m + 8'd1 < m_count) begin
                            m      <= m + 8'd1;
                            ac_row <= ac_row + AW'(kb_count);
                        end else begin
                            // ONLY THE FINAL TILE raises the flag that holds `done` back until the write lands.
                            // Setting it on every tile made `done` rise after the first one: measured, 2 fires and
                            // 1 accumulator write where the case needs 12 and 6.
                            running <= 1'b0;
                            busy    <= 1'b0;
                        end
                    end
                end
            end else if (running) begin
                if (kb < kb_count) begin
                    kb    <= kb + 8'd1;
                    w_row <= w_row + AW'(n_count);
                end else begin
                    // The tile is finished: the last fire has happened, so stop and wait for the answer.
                    kb    <= 8'd0;
                    w_row <= wc_base;
                    hold  <= 1'b1;
                    // THE LAST TILE IS KNOWN HERE, BEFORE THE ANSWER ARRIVES, and it must be. `acc_we` coincides
                    // with `acc_valid`, so a flag set when the valid arrives is one clock too late to hold `done`
                    // back and `done` never rose at all: measured, six correct writes and then `done never arrived`.
                    if ((n0 + 8'(LANES)) >= n_count && (m + 8'd1) >= m_count) last_pend <= 1'b1;
                end
            end

            if (acc_we && last_pend) begin
                last_pend <= 1'b0;
                done      <= 1'b1;
                busy      <= 1'b0;
            end
        end
    end

    // The accumulator address is the row times the output count plus the first column of the tile. It is latched
    // at the fire that closes a tile and nowhere else, so it is still the finished tile's address when the lanes
    // answer, several clocks later.
    always_ff @(posedge clk) begin
        if (clr) acc_addr <= '0;
        // THE STORE'S ADDRESS IS THE ELEMENT INDEX DIVIDED BY THE LANE COUNT. It holds four elements per word,
        // so a row of eight outputs occupies two words and not eight. Writing the element index directly put every
        // word at address nought, four, eight and the bench read zeros where the accumulators should have been.
        // THE IMAGE OFFSET IS ADDED HERE, so a run leaves its answers where the previous one left its own. Without it
        // every image overwrote the last, which is why only the final image of a stream could ever be checked.
        else if (closing) acc_addr <= acc_base + ((AW'(m) * AW'(n_count) + AW'(n0)) >> 2);
    end

endmodule
