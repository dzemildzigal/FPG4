`timescale 1ns/1ps

// enc_block: sixteen integer answers in, one FPG4 block out.
//
// THIS IS THE BLOCK THAT TURNS AN ANSWER INTO AN INPUT. Everything before it produces wide integers at a layer point.
// Everything after it reads payload codes and a scale. Without this block a layer cannot feed the next one, and the
// engine is one layer with a fast output instead of a network. `docs/vision.md` section 5.
//
// It composes four blocks that are already gated on their own, and it adds only the control that walks a block through
// them in the right order:
//
//   amax16       the largest magnitude of the sixteen values, one value per clock
//   scale_snap   the scale code whose scale is nearest to amax/6, or at or above amax/6 when `up` is high
//   payload_quant  one payload code per value, from the value and the scale code
//
// THE ORDER IS NOT NEGOTIABLE. The scale needs the maximum, and every payload needs the scale, so the three steps run
// in that order and the sixteen values are held in `val` for the whole time.
//
// WHY IT TAKES FIFTY CLOCKS AND THAT IS FINE. Sixteen clocks to find the maximum, four to snap the scale, sixteen to
// quantise, and a few to hand over. One block per image at four lanes means one block every two hundred and six
// clocks, so the encoder is a quarter of one percent of the run. A block that encoded one value per clock would cost
// sixteen times the logic and buy nothing.
//
// WHAT IT DOES NOT DO. It does not decide the scale rule (`up` is a port) and it does not write anything anywhere. The
// caller writes the block, because the caller owns the memory.

module enc_block
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT   = SCALE_UE6M2,
    parameter int unsigned LANES = BLOCK          // values per block, sixteen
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

    typedef enum logic [2:0] {
        IDLE  = 3'd0,
        CLEAR = 3'd1,   // one clock to empty the running maximum
        AMAX  = 3'd2,   // sixteen clocks, one value each
        WAITA = 3'd3,   // one clock for the maximum to settle
        SNAP  = 3'd4,   // one clock to ask for the scale
        WAITS = 3'd5,   // until the scale answers, three clocks
        QUANT = 3'd6,   // sixteen clocks, one value each, pipelined
        DONE  = 3'd7
    } state_e;

    state_e st;

    logic signed [ACC_W-1:0] val[LANES];        // the block, held because the maximum comes first
    logic [4:0]              ci;                // which value goes in next
    logic [4:0]              co;                // how many payloads have come back
    logic [ACC_W-1:0]        amax;
    logic                    amax_done;
    logic [ACC_W-1:0]        amax_q;
    scale_t                  snap_code;
    logic                    snap_valid;
    scale_t                  scale_q;
    payload_t                pq;
    logic                    pclip, pnan, pq_valid;
    logic                    clip_q;
    payload_t                p_q[LANES];

    // THE THREE INPUT STROBES ARE COMBINATIONAL ON THE STATE AND NOT REGISTERED.
    //
    // Registering them was my first version and it was off by one: the strobe arrived one clock after `ci` had already
    // moved on, so `val[ci]` carried the NEXT value and every block was encoded one place out of step. A strobe that
    // is true in a state is true with the data of that state, and no extra register is needed to say so.
    logic av, last_v, sv, pv;
    assign av     = (st == AMAX);
    assign last_v = (st == AMAX) && (ci == 5'(LANES - 1));
    assign sv     = (st == SNAP);
    assign pv     = (st == QUANT);

    // THE SELECTED VALUE IS REGISTERED BEFORE IT REACHES A BLOCK, AND THAT IS A TIMING DECISION.
    //
    // `val[ci]` is a sixteen to one mux of forty eight bits. Feeding it straight into `amax16` or `payload_quant` put
    // the mux and the block's own arithmetic in one clock. Measured out of context: nine point four five nanoseconds
    // over sixteen levels, worst path `val_reg[7][0]` to `u_quant/r_high_reg/D`, and sixty nine failing endpoints.
    // One register in front of the blocks takes the mux out of that path. It costs one clock per phase and forty eight
    // flip flops.
    logic signed [ACC_W-1:0] sel;
    logic                    av_d, last_d, pv_d;

    always_ff @(posedge clk) begin
        if (clr) begin
            sel    <= '0;
            av_d   <= 1'b0;
            last_d <= 1'b0;
            pv_d   <= 1'b0;
        end else begin
            if (av | pv) sel <= val[ci];
            av_d   <= av;
            last_d <= last_v;
            pv_d   <= pv;
        end
    end

    // ------------------------------------------------------------------ the three steps, each an existing block
    amax16 u_max (
        .clk(clk), .clr(clr | (st == CLEAR)), .in_valid(av_d), .last(last_d), .v(sel), .amax(amax), .done(amax_done));

    scale_snap #(.FMT(FMT)) u_snap (
        .clk(clk), .in_valid(sv), .p_exp(p_exp), .amax(amax_q), .up(up), .code(snap_code), .out_valid(snap_valid));

    payload_quant #(.FMT(FMT)) u_quant (
        .clk(clk), .in_valid(pv_d), .p_exp(p_exp), .v(sel), .code(scale_q),
        .p(pq), .clip(pclip), .nan(pnan), .out_valid(pq_valid));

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

            // THE PAYLOADS COME BACK PIPELINED, one per clock, so they are collected by their own valid and not by the
            // position of the walk. The quantiser's latency is then the quantiser's business and not the walk's.
            if (pq_valid && (co < 5'(LANES))) begin
                p_q[co] <= pq;
                co      <= co + 5'd1;
                if (pclip) clip_q <= 1'b1;
            end

            case (st)
                IDLE: begin
                    if (start) begin
                        for (int i = 0; i < LANES; i++) val[i] <= v[i];
                        ci     <= '0;
                        co     <= '0;
                        clip_q <= 1'b0;
                        st     <= CLEAR;
                    end
                end
                CLEAR: st <= AMAX;
                AMAX: begin
                    if (ci == 5'(LANES - 1)) begin
                        ci <= '0;
                        st <= WAITA;
                    end else begin
                        ci <= ci + 5'd1;
                    end
                end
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
                    if (ci == 5'(LANES - 1)) begin
                        ci <= '0;
                        st <= DONE;
                    end else begin
                        ci <= ci + 5'd1;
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
