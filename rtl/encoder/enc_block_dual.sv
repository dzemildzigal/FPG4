`timescale 1ns/1ps

// enc_block.sv
//
// enc_block: sixteen integer answers and their block's largest magnitude in, one FPG4 block out.
//
// THIS IS THE BLOCK THAT TURNS AN ANSWER INTO AN INPUT. Everything before it produces wide integers at a layer point.
// Everything after it reads payload codes and a scale. Without this block a layer cannot feed the next one, and the
// engine is one layer with a fast output instead of a network. `docs/vision.md` section 5.
//
// IT NO LONGER MEASURES ANYTHING. The largest magnitude arrives on a port with a flag that says it is ready. The
// collector takes that measurement while it waits for the read out, which is where the spare clocks are. So this block
// composes two gated blocks and walks them in order:
//
//   scale_snap     the scale code whose scale is nearest to amax/6, or at or above amax/6 when `up` is high
//   quant_shift    how far to shift, from the scale code and the layer point. ONCE per block, shared by the quantisers
//   payload_quant  one payload code per value, from the value, the scale code and the shift. QUNITS instances
//
// THE ORDER IS NOT NEGOTIABLE. Every payload needs the scale, and the scale needs the maximum, so the scale waits for
// the maximum and the payloads wait for the scale. The sixteen values are held in `val` for the whole time.
//
// WHY IT WAITS FOR `amax_ok` INSTEAD OF RECEIVING THE MAXIMUM WITH THE VALUES. The maximum finishes three clocks after
// the sixteenth value lands, and the shelf is released two clocks after `start`. Making `start` wait for the maximum
// would hold the shelf for five clocks and cost the read out the margin it has. So `start` means the values are ready,
// and `amax_ok` means the maximum is ready, and the two clocks of waiting happen here where nothing else is delayed.
//
// `amax_take` TELLS THE COLLECTOR THE MAXIMUM HAS BEEN COPIED. Without it the collector has no way to know whether to
// keep the old answer or replace it, and clearing on the next block's first group lets a fast read out clear the flag
// one clock before this block looks at it.
//
// Measured shapes are in `docs/rtl-plan.md` section 5.50. What it does not do: it does not decide the scale rule (`up`
// is a port) and it does not write anything anywhere. The caller writes the block, because the caller owns the memory.

module enc_block_dual
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT    = SCALE_UE6M2,
    parameter int unsigned LANES = BLOCK,      // values per block, sixteen
    parameter int unsigned QUNITS = 2,         // payload units, LANES/QUNITS clocks to quantise
    // STOCHASTIC ROUNDING, AND THE DRAW THAT FEEDS IT. Off is the inference path and behaves exactly as before.
    // On, each quantiser owns one register of its own, because two quantisers sharing a register in the same clock
    // would take the SAME draw for two different values, and a rounding error that repeats is not a rounding error.
    parameter bit          STOCH  = 1'b0,
    parameter int          STEP   = 4,         // register states per draw
    parameter bit          HAS_AUX = 1'b0      // third source bank for the aux microengine
)(
    input  logic                    clk,
    input  logic                    clr,
    // ONE SEED PER QUANTISER, packed into one bus so it crosses the port without an unpacked array. The host writes
    // Python's own derived values: `mix([run_seed, 1], i)` for the backward pass, `mix([run_seed, 9], i)` for the
    // store. A run that never draws leaves this unconnected and nothing reads it.
    input  logic [16*QUNITS-1:0]    seed_bus,   // backward stream seeds, loaded on seed_load
    input  logic [16*QUNITS-1:0]    seed_bus2,  // store stream seeds, loaded on seed_load
    input  logic                    seed_load,  // one clock: load both LFSR state sets from the seeds
    input  logic                    store_sel,  // 1 = store stream, 0 = backward stream
    input  logic signed [8:0]       p_exp,      // the layer point, the same register the lanes read at 0x20
    input  logic                    start,      // 1 for one clock: the selected side's values are ready
    input  logic                    up,         // the scale rule, 0 nearest, 1 at or above. ADR-032
    input  logic                    sel_train,  // 1 picks t_* (training/aux), 0 picks s_* (streaming)
    input  logic signed [ACC_W-1:0] s_v[LANES], // streaming magnitudes
    input  logic                    s_vs[LANES],// streaming signs
    input  logic signed [ACC_W-1:0] t_v[LANES], // training magnitudes
    input  logic                    t_vs[LANES],// training signs
    input  logic signed [ACC_W-1:0] a_v[LANES], // aux magnitudes (HAS_AUX)
    input  logic                    a_vs[LANES],// aux signs (HAS_AUX)
    input  logic                    sel_aux,    // aux owns the encoder block
    input  logic signed [ACC_W-1:0] a_amax,     // aux maximum (HAS_AUX)
    input  logic signed [ACC_W-1:0] s_amax,     // streaming maximum
    input  logic signed [ACC_W-1:0] t_amax,     // training/aux maximum
    input  logic                    s_amax_ok,  // streaming maximum ready
    input  logic                    t_amax_ok,  // training/aux maximum ready
    output logic                    amax_take,  // one clock: the maximum has been copied
    output payload_t                p[LANES],   // the sixteen payload codes, sign in bit 3
    output scale_t                  scale,      // the scale code of the block
    output logic                    clip,       // 1 when any value was above six scale units
    output logic                    nan,        // 1 when the scale code is the NaN code, which cannot happen here
    output logic                    done,       // 1 for one clock, the block is ready
    output logic [16*QUNITS-1:0]    draw_dbg    // the draws the quantisers hold, one per quantiser
);

    localparam int unsigned STEPS = LANES / QUNITS;   // clocks of quantising

    typedef enum logic [2:0] {
        IDLE  = 3'd0,
        WAITM = 3'd1,   // until the block's maximum arrives from the collector
        SNAP  = 3'd2,   // one clock to ask for the scale
        WAITS = 3'd3,   // until the scale answers, three clocks
        QSH   = 3'd6,   // one clock to turn the registered scale into the registered shift
        QUANT = 3'd4,   // LANES/QUNITS clocks, QUNITS values each
        DONE  = 3'd5
    } state_e;

    state_e st;

    // THE SELECTED BLOCK IS COPIED AT START. The streaming collector releases its shelf on handover because
    // this block owns the values for the whole encode; reading the source directly corrupted layer 0 in the
    // streaming model test as soon as the next readout overwrote the shelf. The copy also makes the pick a
    // constant wiring: the register rotates left by QUNITS on each quantising clock.
    logic signed [ACC_W-1:0] cur_val[LANES];
    logic                    cur_s[LANES];
    logic                    sel_t_q, sel_a_q;
    logic [4:0]              ci;                // which pair of values goes in next
    logic [4:0]              co;                // how many payloads have come back
    logic signed [ACC_W-1:0] amax_q;            // the largest magnitude of this block
    scale_t                  snap_code;
    logic                    snap_valid;
    scale_t                  scale_q;
    // THE SHIFT AMOUNT IS COMPUTED ONCE AND SHARED. It depends on the block's scale code and the layer point, and on
    // nothing else, so both quantisers would compute the same value. `sft_c` is the combinational answer from
    // `quant_shift`, and `sft_q` is written on the SAME clock as `scale_q`, which keeps the two in step without any
    // extra stage and without delaying the walk.
    logic signed [6:0]       sft_c;
    logic signed [6:0]       sft_q;
    logic                    clip_q;
    payload_t                p_q[LANES];

    // THE STROBES ARE COMBINATIONAL ON THE STATE, because a strobe that is true in a state is true with the data of
    // that state. Registering them was my first version and it was off by one: the strobe arrived one clock after `ci`
    // had moved on, so `val[ci]` carried the next value and every block was encoded one place out of step.
    logic sv, pv;
    assign sv = (st == SNAP);
    assign pv = (st == QUANT);

    // THE SELECTED VALUES ARE REGISTERED BEFORE THEY REACH A BLOCK, AND THAT IS A TIMING DECISION.
    //
    // `val[ci]` is a sixteen to one mux of forty eight bits. Feeding it straight into a block put the mux and the
    // block's own arithmetic in one clock. Measured on the first version: nine point four five nanoseconds over
    // sixteen levels, worst path `val_reg[7][0]` to `u_quant/r_high_reg/D`, sixty nine failing endpoints. One register
    // in front of the blocks takes the mux out of that path.
    //
    // LEVER ELEVEN: THE PICK IS THE HEAD OF THE REGISTER, NOT A SIXTEEN TO ONE MUX OF IT.
    //
    // Build 96 measured `pick` as the worst path in the whole design: `ci_reg[4]` to `sel_reg[1][38]`, 9.533 ns, of which
    // 8.817 ns was ROUTE, with one LUT as the only logic on it. One five bit counter drove a couple of hundred LUT inputs
    // spread over the die. That is the same fault as the clear's fanout in section 5.65 and it gets the same answer: do not
    // make a wide mux chase a counter.
    //
    // The values rotate instead. `val` shifts left by `QUNITS` on every quantising clock, so the values to be quantised are
    // ALWAYS at position nought and one, and the pick is a wire. **The shift is by a constant, so it costs no multiplexer at
    // all**: it is a re-wiring of the register's own inputs. `ci` stays as the count of steps and no longer reaches any
    // data path, which is why the fanout that was the worst path disappears with the mux.
    logic signed [ACC_W-1:0] pick[QUNITS];
    logic signed [ACC_W-1:0] sel[QUNITS];
    logic                    picks[QUNITS];
    logic                    sel_s[QUNITS];
    logic                    pv_d;

    // THE PICK IS THE HEAD OF THE ROTATING REGISTER. QUNITS is a constant, so the rotation is wiring.
    always_comb begin
        for (int k = 0; k < QUNITS; k++) begin
            pick[k]  = cur_val[k];
            picks[k] = cur_s[k];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < QUNITS; k++) sel[k] <= '0;
            for (int k = 0; k < QUNITS; k++) sel_s[k] <= 1'b0;
            pv_d <= 1'b0;
        end else begin
            if (pv) for (int k = 0; k < QUNITS; k++) sel[k] <= pick[k];
            if (pv) for (int k = 0; k < QUNITS; k++) sel_s[k] <= picks[k];
            pv_d <= pv;
        end
    end


    // ------------------------------------------------------------------ the steps, each an existing block
    scale_snap #(.FMT(FMT)) u_snap (
        .clk(clk), .in_valid(sv), .p_exp(p_exp), .amax(amax_q), .up(up), .code(snap_code), .out_valid(snap_valid));

    // ONE SHIFT FOR THE WHOLE BLOCK. Both quantisers read the same scale code, so both would compute the same shift.
    //
    // IT READS THE REGISTERED `scale_q` AND NOT `snap_code`, AND THAT COST ONE CLOCK. My first version read
    // `snap_code` and registered the answer on the same clock the scale was copied, which looked free. It was not:
    // `scale_snap` presents its code combinationally from its own `r_up2` register, so the path became the whole of
    // `scale_snap` plus the adder plus the clamp, 16 levels, and the build came out at **-0.172 ns**. Reading
    // `scale_q` puts a register between the two blocks and the walk pays one clock for it. The read out offers 24
    // clocks and the encoder now uses 20, so the clock is free.
    quant_shift #(.FMT(FMT)) u_qsh (
        .p_exp(p_exp), .code(scale_q), .sft(sft_c));

    // ONE QUANTISER PER VALUE PER CLOCK. Each answers one payload, pipelined, with its own valid.
    payload_t pq[QUNITS];
    logic     pclip[QUNITS], pnan[QUNITS], pq_valid[QUNITS];
    logic [15:0] qdraw[QUNITS];

    // THE DRAWS ON A PORT, BECAUSE A BENCH MUST NOT REACH INTO A GENERATE BRANCH. XSim refuses a hierarchical name
    // through a generate `if` ("g_draw is not declared under prefix g_quant"), and a probe that names internal
    // structure is a probe that breaks on the next rewrite of the structure. One packed port, no cost when STOCH is
    // off, and the board can read the same number later.
    always_comb begin
        for (int k = 0; k < QUNITS; k++) draw_dbg[16*k +: 16] = qdraw[k];
    end

    // Stochastic rounding is enabled only after the host writes at least one non-zero seed. The seed registers reset to
    // zero, so an old driver that never writes them keeps exact nearest rounding. The host writes Python's derived
    // seeds to turn the rounding draws on for a training run.
    logic stoch_on;
    assign stoch_on = (seed_bus != '0) || (seed_bus2 != '0);

    genvar q;
    generate
        for (q = 0; q < QUNITS; q++) begin : g_quant
            // ONE REGISTER PER QUANTISER, seeded by the host and advanced once per value. With STOCH off there is no
            // register at all: synthesis prunes it, and the quantiser takes a zero draw which its own STOCH parameter
            // makes irrelevant.
            if (STOCH) begin : g_draw
                // THE ENABLE IS `pv`, ONE CLOCK BEFORE `pv_d`, AND THAT IS NOT A STYLE CHOICE. A register that
                // advances on the same clock its value is read gives the value from BEFORE the advance, so the first
                // value of every run would take the load value instead of the first draw and the whole stream would
                // sit one step behind Python. The bench measured exactly that: six f f six, the seed, where the
                // reference had its advance.
                logic [15:0] q_back, q_store;
                rng #(.STEP(STEP)) u_rng_back (
                    .clk(clk), .clr(clr | seed_load), .seed(seed_bus[16*q +: 16]),
                    .en(pv && !store_sel), .q(q_back));
                rng #(.STEP(STEP)) u_rng_store (
                    .clk(clk), .clr(clr | seed_load), .seed(seed_bus2[16*q +: 16]),
                    .en(pv && store_sel), .q(q_store));
                assign qdraw[q] = store_sel ? q_store : q_back;
            end else begin : g_nodraw
                assign qdraw[q] = 16'd0;
            end
            payload_quant #(.FMT(FMT), .STOCH(STOCH)) u_quant (
                .clk(clk), .in_valid(pv_d), .en_sr(sel_train && stoch_on), .sft(sft_q), .mag(sel[q]), .sign(sel_s[q]), .code(scale_q), .thr_pack('0),
                .draw(qdraw[q]),
                .nw_left(1'b0), .nw_d(6'd0), .nw_dl(6'd0), .nw_big(1'b0),
                .p(pq[q]), .clip(pclip[q]), .nan(pnan[q]), .out_valid(pq_valid[q]));
        end
    endgenerate

    // ------------------------------------------------------------------ the walk
    always_ff @(posedge clk) begin
        if (clr) begin
            st        <= IDLE;
            ci        <= '0;
            co        <= '0;
            amax_q    <= '0;
            amax_take <= 1'b0;
            scale_q   <= '0;
            sft_q     <= '0;
            clip_q    <= 1'b0;
            done      <= 1'b0;
            for (int i = 0; i < LANES; i++) begin
                cur_val[i] <= '0;
                cur_s[i]   <= 1'b0;
                p_q[i]     <= '0;
            end
            sel_t_q <= 1'b0;
            sel_a_q <= 1'b0;
        end else begin
            done      <= 1'b0;
            amax_take <= 1'b0;

            // THE PAYLOADS COME BACK PIPELINED, one per unit per clock, so they are collected by their own valid and not
            // by the position of the walk. The quantiser's latency is then the quantiser's business, not the walk's.
            // ONE ROTATION PER QUANTISING CLOCK. `sel` samples the head on the same edge.
            if (pv) begin
                for (int i = 0; i < int'(LANES) - int'(QUNITS); i++) begin
                    cur_val[i] <= cur_val[i + QUNITS];
                    cur_s[i]   <= cur_s[i + QUNITS];
                end
            end

            if (pq_valid[0] && (co < 5'(LANES))) begin
                // SHIFT THE COLLECTED PAYLOADS INSTEAD OF WRITING AT A DYNAMIC INDEX. The indexed write
                // `p_q[co + k]` built a dynamic write decoder across the whole register bank; a constant shift
                // keeps the same arrival order and costs wiring only. After LANES/QUNITS arrivals the first
                // value sits at p_q[0].
                for (int i = 0; i < int'(LANES) - int'(QUNITS); i++) p_q[i] <= p_q[i + QUNITS];
                for (int k = 0; k < QUNITS; k++) p_q[int'(LANES) - int'(QUNITS) + k] <= pq[k];
                co <= co + 5'(QUNITS);
                for (int k = 0; k < QUNITS; k++) if (pclip[k]) clip_q <= 1'b1;
            end

            case (st)
                IDLE: begin
                    if (start) begin
                        for (int i = 0; i < LANES; i++) begin
                            if (HAS_AUX && sel_aux) begin
                                cur_val[i] <= a_v[i];
                                cur_s[i]   <= a_vs[i];
                            end else begin
                                cur_val[i] <= sel_train ? t_v[i]  : s_v[i];
                                cur_s[i]   <= sel_train ? t_vs[i] : s_vs[i];
                            end
                        end
                        if (HAS_AUX) sel_a_q <= sel_aux;
                        sel_t_q <= sel_train;
                        ci     <= '0;
                        co     <= '0;
                        clip_q <= 1'b0;
                        st     <= WAITM;
                    end
                end
                // THE MAXIMUM IS THREE CLOCKS BEHIND THE LAST VALUE. It is taken the clock it is ready, and the take
                // tells the collector that the flag may be cleared.
                WAITM: begin
                    if (sel_train ? t_amax_ok : s_amax_ok) begin
                        if (HAS_AUX && sel_a_q) amax_q <= a_amax;
                        else                    amax_q <= sel_t_q ? t_amax : s_amax;
                        amax_take <= 1'b1;
                        st        <= SNAP;
                    end
                end
                SNAP: st <= WAITS;
                WAITS: begin
                    if (snap_valid) begin
                        scale_q <= snap_code;
                        st      <= QSH;
                    end
                end
                // THE SHIFT NEEDS ITS OWN CLOCK BECAUSE THE SCALE ANSWERS COMBINATIONALLY. One clock is enough: the
                // adder and the clamp are three carry chains and nothing else follows them.
                QSH: begin
                    sft_q <= sft_c;
                    st    <= QUANT;
                end
                QUANT: begin
                    if (ci == 5'(LANES - QUNITS)) begin
                        ci <= '0;
                        st <= DONE;
                    end else begin
                        ci <= ci + 5'(QUNITS);
                    end
                end
                DONE: begin
                    if (co == 5'(LANES)) begin
                        st   <= IDLE;
                        done <= 1'b1;
                        co   <= '0;
                    end
                end
                default: st <= IDLE;
            endcase
        end
    end

    assign p     = p_q;
    assign scale = scale_q;
    assign clip  = clip_q;
    assign nan   = 1'b0;                        // `scale_snap` never produces 255, so a block cannot carry a NaN scale

endmodule
