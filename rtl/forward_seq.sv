// forward_seq.sv
//
// One building block: the sequencer that walks a GEMM tile through the tile memory and the four lanes.
//
// WHAT A GEMM TILE IS HERE. One output element of a block scaled GEMM is one FULL reduction axis, so a single
// lane produces it. Four lanes produce four output elements per walk, and they share one block of the activation
// because the four outputs differ in the weight and not in the input. The tile is therefore: one input row `m`,
// four output columns `n0` to `n0+3`, and every block `kb` along the reduction axis.
//
// WHY SIX PHASES FOR ONE ACCUMULATION. The tile memory holds one block of sixteen payloads per address and it
// has ONE read port. A step needs five blocks: one activation and four weights. Five reads cannot happen in one
// clock on one port, so a step takes five cycles of reading plus one cycle to fire the lanes with everything
// latched. The compute rate is therefore sixty four multiplies per six clocks and the memory port, not the
// multiplier, sets the pace. Banking the tile memory five ways removes that limit and is the first optimisation
// on this file, not a defect of it.
//
// PHASE BY PHASE, with the memory answering one clock after the address:
//   ph 0  fire the lanes with the blocks latched from the last block, and read the activation of block kb
//   ph 1  latch the activation, read weight 0
//   ph 2  latch weight 0, read weight 1
//   ph 3  latch weight 1, read weight 2
//   ph 4  latch weight 2, read weight 3
//   ph 5  latch weight 3
// The fire is at ph 0, so by then all five blocks of the PREVIOUS block index are in registers.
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

    // the tile memory's read port
    output logic                    rd_en,
    output logic [AW-1:0]           rd_addr,
    input  payload_t                rd_block[BLOCK],
    input  scale_t                  rd_scale,

    // the lanes
    output logic                    lane_clr,
    output logic                    lane_valid,
    output payload_t                ia[LANES][BLOCK],
    output payload_t                iw[LANES][BLOCK],
    output scale_t                  sc_a[LANES],
    output scale_t                  sc_w[LANES],
    input  logic                    acc_valid,

    // the accumulator store
    output logic                    acc_we,
    output logic [AW-1:0]           acc_addr,
    input  logic [AW-1:0]           acc_base,   // the accumulator word of this image, so every image keeps its own

    output logic                    busy,
    output logic                    done,
    output logic [7:0]              fires,         // how many times the lanes were told to add, for the bench
    output logic [2:0]              phase          // which of the six phases the sequencer is in, for the bench
);

    // The six phases, the block index along the reduction axis, the four output columns and the input row.
    logic [2:0]            ph;

    // THE PHASE IS EXPORTED SO A STALL CAN BE SEEN FROM THE PROCESSING SYSTEM INSTEAD OF GUESSED AT. On silicon the
    // sequencer fires about 880 times a second and never finishes, which is a wait state, and a wait state has an
    // address. This makes that address readable.
    assign phase = ph;
    logic [7:0]            kb;
    logic [7:0]            n0;
    logic [7:0]            m;
    logic                  running;
    logic                  hold;      // the walk is paused until the lanes answer
    // THE LAST WRITE MUST LAND BEFORE `done`. The store write is registered, so it happens one clock after the
    // valid that asks for it. Setting `done` at the valid let the last write happen after the engine said it was
    // finished, and the bench read a word that was not written yet. This flag holds the answer until the write.
    logic                  last_pend;
    logic [AW-1:0]         rd_addr_q;

    // RUNNING BASES INSTEAD OF MULTIPLIES. The address used to be `ac_base + kb + m * kb_count` and
    // `wc_base + kb * n_count + n0 + phase`, and those two multiplies sat in the path from the phase register to the
    // memory's address port. The block design measured that path at minus 0.446 ns over twelve levels. Both products
    // only ever change when their counter changes, so each is kept in a register and stepped by a constant:
    // `ac_row` steps by `kb_count` when the row advances, `w_row` steps by `n_count` when the block index advances.
    // The address is then one eight bit add, and the latency is unchanged.
    logic [AW-1:0]         ac_row;
    logic [AW-1:0]         w_row;

    // Everything the lanes will see, latched as the memory answers.
    payload_t              ac_r[BLOCK];
    scale_t                ac_sc_r;
    payload_t              w_r[LANES][BLOCK];
    scale_t                w_sc_r[LANES];

    wire first_block = (kb == 8'd0);
    wire last_block  = (kb + 8'd1 == kb_count);
    // The extra pass after the last block exists only to fire the lanes one last time: it reads nothing.
    wire fire        = (ph == 3'd0) && running && !first_block && !(kb > kb_count);

    // THE WRITE MUST COINCIDE WITH THE VALID, NOT TRAIL IT. The lanes hold their accumulators only while `acc_valid`
    // is high: one clock later they have cleared. A registered `acc_we` therefore wrote ZERO into every word of the
    // store, and the whole bench read back the bias and nothing else. Measured: every word of the store equalled the
    // bias, and the difference from the expected answer was exactly minus the true accumulator. `acc_we` is now
    // combinational and one clock wide, exactly as wide as the valid, so the store latches the number it should.
    // ONE DRIVER ONLY. `acc_we` is also driven here by the walk's reset branch in the version that reached silicon,
    // which is TWO drivers on one signal. A simulator resolves that one way and synthesis resolves it another, and the
    // symptoms are exactly what the board showed: the gate passes 30 checks and the silicon never reaches done. The
    // procedural assignment is deleted and the continuous assign stands alone.
    assign acc_we    = acc_valid && hold;

    assign rd_en  = running && (ph <= 3'd4) && (kb < kb_count);
    assign rd_addr = rd_addr_q;

    always_comb begin
        // ph 0 reads the activation, ph 1 to 4 read the four weights in order.
        if (ph == 3'd0) rd_addr_q = ac_row + AW'(kb);
        else            rd_addr_q = w_row + AW'(n0) + AW'(ph - 3'd1);
    end

    // The fire. The activation is the same for all four lanes: the four outputs differ in the weight.
    always_comb begin
        lane_valid = fire;
        lane_clr   = running && (ph == 3'd0) && first_block;
        for (int k = 0; k < LANES; k++) begin
            ia[k]     = ac_r;
            sc_a[k]   = ac_sc_r;
            iw[k]     = w_r[k];
            sc_w[k]   = w_sc_r[k];
        end
    end

    // The latch of the memory's answer, one clock behind the address.
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < BLOCK; i++) begin
                ac_r[i] <= '0;
                w_r[0][i] <= '0;
                w_r[1][i] <= '0;
                w_r[2][i] <= '0;
                w_r[3][i] <= '0;
            end
            ac_sc_r   <= '0;
            w_sc_r[0] <= '0;
            w_sc_r[1] <= '0;
            w_sc_r[2] <= '0;
            w_sc_r[3] <= '0;
        end else if (rd_en || ph == 3'd5) begin
            case (ph)
                3'd1: begin ac_r <= rd_block; ac_sc_r <= rd_scale; end
                3'd2: begin w_r[0] <= rd_block; w_sc_r[0] <= rd_scale; end
                3'd3: begin w_r[1] <= rd_block; w_sc_r[1] <= rd_scale; end
                3'd4: begin w_r[2] <= rd_block; w_sc_r[2] <= rd_scale; end
                3'd5: begin w_r[3] <= rd_block; w_sc_r[3] <= rd_scale; end
                default: ;
            endcase
        end
    end

    // The walk. One pass per block index, then the columns, then the rows.
    always_ff @(posedge clk) begin
        if (clr) begin
            ph      <= 3'd0;
            kb      <= 8'd0;
            n0      <= 8'd0;
            m       <= 8'd0;
            ac_row  <= '0;
            w_row   <= '0;
            running <= 1'b0;
            busy    <= 1'b0;
            done    <= 1'b0;
            fires   <= 8'd0;
            // `acc_addr` IS NOT RESET HERE. It has its own block below, and a second reset in this block made it a
            // signal with two drivers. Simulation resolved that one way and synthesis the other: measured on silicon,
            // six accumulator writes all landed on address zero, so the store held the last tile in word zero and
            // every other word read zero. The same class of fault as `acc_we`.
        end else begin
            if (clr) last_pend <= 1'b0;
            if (fire) fires <= fires + 8'd1;
            if (start && !running) begin
                running  <= 1'b1;
                busy     <= 1'b1;
                done     <= 1'b0;
                hold     <= 1'b0;
                ph       <= 3'd0;
                kb       <= 8'd0;
                n0       <= 8'd0;
                m        <= 8'd0;
                ac_row   <= ac_base;
                w_row    <= wc_base;
            end else if (hold) begin
                // THE WALK WAITS FOR THE LANES. The lane pipeline is several clocks deep, so the accumulator of
                // the tile just finished is still travelling when the next tile begins. Clearing the lanes for
                // the next tile immediately, which this sequencer first did, wiped that accumulator before it
                // could be stored and the store filled with zeros. The walk now stops until `acc_valid` says the
                // four numbers are final, and only then does the next tile start.
                if (acc_valid) begin
                    hold  <= 1'b0;
                    ph    <= 3'd0;
                    kb    <= 8'd0;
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
                            running   <= 1'b0;
                            busy      <= 1'b0;
                        end
                    end
                end
            end else if (running && ph == 3'd5) begin
                ph <= 3'd0;
                if (kb < kb_count) begin
                    kb    <= kb + 8'd1;
                    w_row <= w_row + AW'(n_count);
                end else begin
                    // The tile is finished: the last fire has happened, so stop and wait for the answer.
                    kb    <= 8'd0;
                    w_row <= wc_base;
                    hold  <= 1'b1;
                    // THE LAST TILE IS KNOWN HERE, BEFORE THE ANSWER ARRIVES, and it must be. `acc_we` now coincides
                    // with `acc_valid`, so a flag set when the valid arrives is one clock too late to hold `done`
                    // back and `done` never rose at all: measured, six correct writes and then `done never arrived`.
                    if ((n0 + 8'(LANES)) >= n_count && (m + 8'd1) >= m_count) last_pend <= 1'b1;
                end
            end else if (running) begin
                ph <= ph + 3'd1;
            end

            // The accumulator store write. The lanes answer several clocks after the last fire, and the valid
            // they raise is what tells this sequencer the four numbers are final. The address is latched at the
            // fire that closes the tile, because by the time the lanes answer, the row and the column counters
            // have already moved on to the next tile and a live address would write the wrong place.
            // ONE WRITE PER TILE, AND ONLY THE CLOSING FIRE COUNTS. The lanes raise their valid once per fire,
            // so a tile fires its valid twice and the store was written twice for every tile: eleven writes where
            // six tiles exist. `hold` is set only after the fire that closes the tile, so gating on it keeps the
            // one write that holds the finished accumulator and drops the partial one before it.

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
        else if (fire && kb == kb_count) acc_addr <= acc_base + ((AW'(m) * AW'(n_count) + AW'(n0)) >> 2);
    end

endmodule
