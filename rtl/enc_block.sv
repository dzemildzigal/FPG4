`timescale 1ns/1ps

// enc_block.sv
//
// enc_block: sixteen integer answers in, one FPG4 block out.
//
// THIS IS THE BLOCK THAT TURNS AN ANSWER INTO AN INPUT. Everything before it produces wide integers at a layer point.
// Everything after it reads payload codes and a scale. Without this block a layer cannot feed the next one, and the
// engine is one layer with a fast output instead of a network. `docs/vision.md` section 5.
//
// It composes three blocks that are already gated on their own, and it adds only the control that walks a block through
// them in the right order:
//
//   amax16p        the largest magnitude of the sixteen values, UNITS at a time
//   scale_snap     the scale code whose scale is nearest to amax/6, or at or above amax/6 when `up` is high
//   payload_quant  one payload code per value, from the value and the scale code. QUNITS instances
//
// THE ORDER IS NOT NEGOTIABLE. The scale needs the maximum, and every payload needs the scale, so the three steps run
// in that order and the sixteen values are held in `val` for the whole time.
//
// WHY IT NO LONGER TAKES FIFTY THREE CLOCKS. Build 60 measured one block every fifty three clocks while the read out
// offers one every twenty eight, so the collector refused half of its groups and only half the images were encoded.
// The first version can be described in one sentence: every phase walked its sixteen values one at a time through one
// unit, because the first caller offered one value per clock. Two things follow from that.
//
//   THE MAXIMUM NEVER NEEDED A WALK. It is a maximum of sixteen numbers, which has no dependency chain. Four magnitude
//   units take four clocks and sixteen take one. `amax16p` is parameterised so the cost can be measured and not guessed.
//
//   THE QUANTISER DOES NEED ONE UNIT PER VALUE PER CLOCK, so its rate is QUNITS values per clock. Two units take eight
//   clocks instead of sixteen, for one more copy of a three hundred LUT block.
//
// Measured cost of both shapes is in `docs/rtl-plan.md` section 5.50. The chosen shape does not stall the read out.
//
// WHAT IT DOES NOT DO. It does not decide the scale rule (`up` is a port) and it does not write anything anywhere. The
// caller writes the block, because the caller owns the memory.

module enc_block
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT    = SCALE_UE6M2,
    parameter int unsigned LANES = BLOCK,      // values per block, sixteen
    parameter int unsigned UNITS = 4,          // magnitude units in amax16p, LANES/UNITS clocks
    parameter int unsigned QUNITS = 2          // payload units, LANES/QUNITS clocks to quantise
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic signed [8:0]       p_exp,      // the layer point, the same register the lanes read at 0x20
    input  logic                    start,      // 1 for one clock: the sixteen values in `v` are ready
    input  logic                    up,         // the scale rule, 0 nearest, 1 at or above. ADR-032
    input  logic signed [ACC_W-1:0] v[LANES],   // the sixteen answers at the layer point
    output payload_t                p[LANES],   // the sixteen payload codes, sign in bit 3
    output scale_t                  scale,      // the scale code of the block
    output logic                    clip,       // 1 when any value was above six scale units
    output logic                    nan,        // 1 when the scale code is the NaN code, which cannot happen here
    output logic                    done        // 1 for one clock, the block is ready
);

    localparam int unsigned STEPS = LANES / QUNITS;   // clocks of quantising

    typedef enum logic [2:0] {
        IDLE  = 3'd0,
        AGO   = 3'd1,   // one clock: hand the block to the maximum units
        WAITA = 3'd2,   // until the maximum answers, LANES/UNITS + 1 clocks
        SNAP  = 3'd3,   // one clock to ask for the scale
        WAITS = 3'd4,   // until the scale answers, three clocks
        QUANT = 3'd5,   // LANES/QUNITS clocks, QUNITS values each
        DONE  = 3'd6
    } state_e;

    state_e st;

    logic signed [ACC_W-1:0] val[LANES];        // the block, held because the maximum comes first
    logic [4:0]              ci;                // which pair of values goes in next
    logic [4:0]              co;                // how many payloads have come back
    logic [ACC_W-1:0]        amax;
    logic                    amax_done;
    logic [ACC_W-1:0]        amax_q;
    scale_t                  snap_code;
    logic                    snap_valid;
    scale_t                  scale_q;
    logic                    clip_q;
    payload_t                p_q[LANES];

    // THE STROBES ARE COMBINATIONAL ON THE STATE, because a strobe that is true in a state is true with the data of
    // that state. Registering them was my first version and it was off by one: the strobe arrived one clock after `ci`
    // had moved on, so `val[ci]` carried the next value and every block was encoded one place out of step.
    logic ago, sv, pv;
    assign ago = (st == AGO);
    assign sv  = (st == SNAP);
    assign pv  = (st == QUANT);

    // THE SELECTED VALUES ARE REGISTERED BEFORE THEY REACH A BLOCK, AND THAT IS A TIMING DECISION.
    //
    // `val[ci]` is a sixteen to one mux of forty eight bits. Feeding it straight into a block put the mux and the
    // block's own arithmetic in one clock. Measured on the first version: nine point four five nanoseconds over
    // sixteen levels, worst path `val_reg[7][0]` to `u_quant/r_high_reg/D`, sixty nine failing endpoints. One register
    // in front of the blocks takes the mux out of that path.
    // THE MUX IS BOUNDED BY A LOOP OVER THE LEGAL POSITIONS. `val[ci + k]` looks the same and is not: synthesis cannot
    // prove that `ci + k` stays under LANES, so it builds a sixteen to one multiplexer for every quantiser instead of an
    // eight to one. The same mistake on the maximum units cost 1,120 LUT6 before it was found.
    logic signed [ACC_W-1:0] pick[QUNITS];
    logic signed [ACC_W-1:0] sel[QUNITS];
    logic                    pv_d;

    always_comb begin
        for (int k = 0; k < QUNITS; k++) begin
            pick[k] = '0;
            for (int p = 0; p < STEPS; p++)
                if (ci == 5'(p * QUNITS)) pick[k] = val[p * QUNITS + k];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < QUNITS; k++) sel[k] <= '0;
            pv_d <= 1'b0;
        end else begin
            if (pv) for (int k = 0; k < QUNITS; k++) sel[k] <= pick[k];
            pv_d <= pv;
        end
    end

    // ------------------------------------------------------------------ the steps, each an existing block
    amax16p #(.UNITS(UNITS)) u_max (
        .clk(clk), .clr(clr), .start(ago), .v(val), .mag(amax), .done(amax_done));

    scale_snap #(.FMT(FMT)) u_snap (
        .clk(clk), .in_valid(sv), .p_exp(p_exp), .amax(amax_q), .up(up), .code(snap_code), .out_valid(snap_valid));

    // ONE QUANTISER PER VALUE PER CLOCK. Each answers one payload, pipelined, with its own valid.
    payload_t pq[QUNITS];
    logic     pclip[QUNITS], pnan[QUNITS], pq_valid[QUNITS];

    genvar q;
    generate
        for (q = 0; q < QUNITS; q++) begin : g_quant
            payload_quant #(.FMT(FMT)) u_quant (
                .clk(clk), .in_valid(pv_d), .p_exp(p_exp), .v(sel[q]), .code(scale_q),
                .p(pq[q]), .clip(pclip[q]), .nan(pnan[q]), .out_valid(pq_valid[q]));
        end
    endgenerate

    // ------------------------------------------------------------------ the walk
    always_ff @(posedge clk) begin
        if (clr) begin
            st      <= IDLE;
            ci      <= '0;
            co      <= '0;
            amax_q  <= '0;
            scale_q <= '0;
            clip_q  <= 1'b0;
            done    <= 1'b0;
            for (int i = 0; i < LANES; i++) begin
                val[i] <= '0;
                p_q[i] <= '0;
            end
        end else begin
            done <= 1'b0;

            // THE PAYLOADS COME BACK PIPELINED, one per unit per clock, so they are collected by their own valid and not
            // by the position of the walk. The quantiser's latency is then the quantiser's business, not the walk's.
            if (pq_valid[0] && (co < 5'(LANES))) begin
                for (int k = 0; k < QUNITS; k++) p_q[co + k] <= pq[k];
                co <= co + 5'(QUNITS);
                for (int k = 0; k < QUNITS; k++) if (pclip[k]) clip_q <= 1'b1;
            end

            case (st)
                IDLE: begin
                    if (start) begin
                        for (int i = 0; i < LANES; i++) val[i] <= v[i];
                        ci     <= '0;
                        co     <= '0;
                        clip_q <= 1'b0;
                        st     <= AGO;
                    end
                end
                AGO: st <= WAITA;
                WAITA: begin
                    if (amax_done) begin
                        amax_q <= amax;
                        st     <= SNAP;
                    end
                end
                SNAP: st <= WAITS;
                WAITS: begin
                    if (snap_valid) begin
                        scale_q <= snap_code;
                        st      <= QUANT;
                    end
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
