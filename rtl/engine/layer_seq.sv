// layer_seq.sv
//
// One building block: the loop around a walk. It decides WHICH layer of WHICH image runs next, and it is the only
// block that knows a model has more than one layer.
//
// THE LOOP IS IMAGE OUTER AND LAYER INNER, AND THE ENCODER DECIDES THAT. The encoder writes the block it just made at
// `enc_base + enc_idx`, and `enc_idx` counts blocks with no image term. So the second image would overwrite the first
// image's encoded layer output. Under this loop order the intermediate activation is only ever one image deep, which
// is also the answer to a model whose batch does not fit in memory: the buffer is `ac_stride` blocks, whatever the
// batch is.
//
//     for img in 0 .. n_img - 1                  <- this block owns both counters
//         for layer in 0 .. last
//             walk one layer of one image
//
// WHY THE BOUNDARY IS A QUIESCENCE WAIT AND NOT A COUNT. After a walk finishes, the answer travels out of the
// accumulator store through the bias and the activation, and the encoder turns sixteen of those into one block for
// the next layer. The next layer may only start when that block has LANDED. `quiet` is low while any of that is in
// flight, so the boundary waits on the state of the machine and not on a number that would have to be kept in step
// with three counters. A number that has to be kept in step is a number that goes wrong silently.
//
// WHY `done` IS REGISTERED. An earlier version wrote `done` as `walk_done & ~more`, and `more` was computed from a
// counter that advanced one clock AFTER `walk_done`. So for exactly one clock after every run that was not the last,
// `done` glitched high. The processing system believed it and read half finished accumulators. Every image count above
// one came back wrong while every clock count in the design was right. `done` here is set in the decision state and
// cleared by `start`, so it has no glitch to give.
//
// THE COST OF A BOUNDARY, IN CLOCKS. Two in single layer mode, which is one more than the loop it replaces and is
// inside the measurement noise of 206 clocks per image. Three more in model mode, the `quiet` wait.
`timescale 1ns/1ps

module layer_seq
  import fpg4_pkg::*;
#(
    parameter int unsigned LAYER_W = 4       // the layer counter, wide enough for the descriptor's entry index
)(
    input  logic              clk,
    input  logic              clr,

    // ------------------------------------------------------------------ from the register file
    input  logic              start,      // one clock wide, CTRL bit 0
    input  logic              model_en,   // CTRL bit 5. Zero is one layer and the image loop only, as before
    input  logic [15:0]       img_n,      // images one start runs. Zero means one, which is the old meaning

    // ------------------------------------------------------------------ from the descriptor
    input  logic              desc_last,  // the entry the walk is on is the last layer of the model

    // ------------------------------------------------------------------ the handshake with the walk
    input  logic              ack,        // the sequencer took this run. It is `run_start` in the engine
    input  logic              run_done,   // one pulse, the walk finished and its last write landed
    input  logic              quiet,      // the read out and the encoder hold nothing

    // ------------------------------------------------------------------ out
    output logic              want,       // a run of this layer and this image is wanted, a level
    output logic [LAYER_W-1:0] layer,     // the descriptor entry, and the layer number
    output logic [15:0]       img,        // the image being run, for the activation offset
    output logic              img_adv,    // one pulse, this context's image counter moved
    output logic              slot,       // which context the run in flight belongs to (ack selects the new one)
    output logic              ctx_q,      // the context register: the run in flight from the clock after the ack
    output logic              adv_slot,   // which context the pulse belongs to
    output logic [1:0]        img_step,   // images one context steps: one when one context runs, else two
    output logic              busy,
    output logic              done,
    output logic [7:0]        stall
);

    localparam int unsigned CTX = 2;

    // S_IDLE  nothing to run in this context, or the batch is done
    // S_RUN   a run is wanted, waiting for the sequencer to take it
    // S_WALK  the sequencer took it, waiting for the walk to finish
    // S_QUIET the walk is done, waiting for the read out and the encoder to drain
    typedef enum logic [1:0] {
      S_IDLE  = 2'd0,
      S_RUN   = 2'd1,
      S_WALK  = 2'd2,
      S_QUIET = 2'd3
    } state_e;

    state_e st[CTX];
    logic [LAYER_W-1:0] lyr[CTX];
    logic [15:0]        im[CTX];
    // Images left in this context, including the one it is on. The last image is
    // `left == 1`, a constant compare instead of `im + step >= n_img`. That
    // compare was the worst path at LANES=32 (8.668 ns, -0.675 ns slack, two
    // contexts and the pick mux behind it).
    logic [15:0]        left[CTX];

    state_e nx_st[CTX];
    logic [LAYER_W-1:0] nx_lyr[CTX];
    logic [15:0]        nx_im[CTX];
    logic [15:0]        nx_left[CTX];
    logic               nx_sel, nx_adv, nx_adv_slot, nx_started, nx_done;
    logic [7:0]         nx_stall;

    logic        sel_q;
    // THE PICKED CONTEXT IS A REGISTER, NOT A COMPARISON IN FRONT OF THE WHOLE DATAPATH. `pick` compared the two
    // sixteen-bit image counters combinationally; that comparison was the head of the worst path of build 4
    // (`u_layers/im_reg -> scale_q`, 14 levels, -1.170 ns), because `slot = ack ? pick : sel_q` then chose the per-run
    // fields and they fed the collector and the encoder in the same clock. The comparison moves into the next-state
    // block: `pick_q` is computed from `nx_st` and `nx_im` and updates with them, so it always equals the rule's
    // answer for the CURRENT state (reset: both idle, the rule answers one) and `slot` is a two-to-one mux.
    logic        pick_q;
    logic        nx_pick;
    // THE ORDER OF THE TWO IMAGES IS ONE BIT, NOT A SIXTEEN BIT COMPARE OF THE SUMS. `nx_im[0] <= nx_im[1]` put the
    // image counters through the stride adder and a comparator and into `pick_q` (15 levels, worst path of build 5,
    // -0.626 ns). The contexts start one image apart and each advances by the same stride, one at a time, so the older
    // context is simply the one that did not advance last: the bit toggles on an advance and resets on start.
    logic        older_q;
    logic        nx_older;
    logic        adv_slot_q;
    logic        started_q;
    logic        img_adv_q;
    logic        last_run_q;
    logic [15:0] n_img;
    logic [7:0]  stall_q;

    // Images are counted from nought, so a zero at the port means one image. Declared before the block that reads it.
    logic [15:0] n_img_next;
    assign n_img_next = (img_n == 16'd0) ? 16'd1 : img_n;

    // THE STEP IS NOT A CONSTANT: it is one context's stride through the images.
    assign img_step = (n_img > 16'd1) ? 2'd2 : 2'd1;

    wire last_ctx = model_en ? last_run_q : 1'b1;

    wire w0 = (st[0] == S_RUN);
    wire w1 = (st[1] == S_RUN);
    // OLDEST IMAGE FIRST, AND THE TIE GOES TO CONTEXT ZERO. The smaller image number runs, which keeps every image's
    // layers together and therefore keeps the encoder's single block buffer deep enough.
    wire any_want = w0 || w1;

    // NO CONTEXT OFFERS WHILE ANOTHER ONE HAS A RUN IN FLIGHT OR IS STILL DRAINING. This is S2a's serialisation and the
    // one line S2c removes. It covers BOTH states, `S_WALK` and `S_QUIET`. It used to cover `S_QUIET` only, and that left
    // one clock open: the clock the walk reports `run_done`, the sequencer's `busy` has already fallen, so the engine's
    // `ready` is high, and the other context was still in `S_RUN` and offering. It started on the same clock as the first
    // one's read out, which is two images in flight with a loop that was built for one.
    wire draining = (st[0] == S_WALK) || (st[0] == S_QUIET) || (st[1] == S_WALK) || (st[1] == S_QUIET);

    assign want      = any_want && !draining;
    // THE ADDRESS THE DESCRIPTOR READS FOLLOWS THE RUN, NOT THE OFFER. It used to follow `any_want`, and `draining`
    // makes `want` false while another context walks, so for the whole of a walk the descriptor was pointed at the
    // context that was merely OFFERING: measured in `tb_board_path`, the run of layer two started with `mlayer` two and
    // its walk one clock later read layer nought, and `e_last` was nought at every walk, so only one image's answers
    // ever reached the stream. `want` is the term: with no offer the address is the run's own.
    assign layer     = want ? lyr[pick_q] : lyr[sel_q];
    assign img       = want ? im[pick_q]  : im[sel_q];
    // THE RUN IN FLIGHT BELONGS TO THE CONTEXT THE ACK TOOK, so the engine's live fields must name that one and not the
    // one being offered. `ack` is one clock wide and `want` is high on that clock, so `pick` is valid there.
    assign slot      = ack ? pick_q : sel_q;
    assign ctx_q     = sel_q;
    assign img_adv   = img_adv_q;
    assign adv_slot  = adv_slot_q;
    assign stall     = stall_q;

    wire [CTX-1:0] idle_now = {(st[1] == S_IDLE), (st[0] == S_IDLE)};
    assign busy = !(&idle_now);

    always_comb begin
        nx_sel      = sel_q;
        nx_adv      = 1'b0;
        nx_adv_slot = adv_slot_q;
        nx_started  = started_q;
        nx_done     = done;
        nx_stall    = stall_q;

        for (int i = 0; i < CTX; i++) begin
            nx_st[i]   = st[i];
            nx_lyr[i]  = lyr[i];
            nx_im[i]   = im[i];
            nx_left[i] = left[i];
        end

        if (start) begin
            nx_started = 1'b1;
            nx_done    = 1'b0;
            nx_stall   = 8'd0;
            for (int i = 0; i < CTX; i++) begin
                nx_lyr[i] = '0;
                nx_im[i]  = 16'(i);
                nx_st[i]  = S_IDLE;
            end
            nx_left[0] = (n_img_next + 16'd1) >> 1;
            nx_left[1] = n_img_next >> 1;
            nx_st[0] = S_RUN;
            if (n_img_next > 16'd1) nx_st[1] = S_RUN;
        end else begin
            for (int i = 0; i < CTX; i++) begin
                case (st[i])
                    S_IDLE: ;
                    S_RUN: begin
                        if (ack && (pick_q == ((i == 0) ? 1'b0 : 1'b1))) begin
                            nx_st[i] = S_WALK;
                            nx_sel   = (i == 0) ? 1'b0 : 1'b1;
                        end
                    end
                    S_WALK: begin
                        // `run_done` IS A ONE CLOCK PULSE AND IT HAS NO OWNER. At most one context is ever in this state,
                        // because no run is offered while another is in flight.
                        if (run_done) begin
                            if (model_en) nx_st[i] = S_QUIET;
                            else begin
                                if (last_ctx && (left[i] == 16'd1)) nx_st[i] = S_IDLE;
                                else if (last_ctx) begin
                                    nx_lyr[i]   = '0;
                                    nx_im[i]    = im[i] + 16'd2;
                                    nx_left[i]  = left[i] - 16'd1;
                                    nx_adv      = 1'b1;
                                    nx_adv_slot = (i == 0) ? 1'b0 : 1'b1;
                                    nx_st[i]    = S_RUN;
                                end else begin
                                    nx_lyr[i] = lyr[i] + LAYER_W'(1);
                                    nx_st[i]  = S_RUN;
                                end
                            end
                        end
                    end
                    S_QUIET: begin
                        if (quiet) begin
                            if (last_ctx && (left[i] == 16'd1)) nx_st[i] = S_IDLE;
                            else if (last_ctx) begin
                                nx_lyr[i]   = '0;
                                nx_im[i]    = im[i] + 16'd2;
                                nx_left[i]  = left[i] - 16'd1;
                                nx_adv      = 1'b1;
                                nx_adv_slot = (i == 0) ? 1'b0 : 1'b1;
                                nx_st[i]    = S_RUN;
                            end else begin
                                nx_lyr[i] = lyr[i] + LAYER_W'(1);
                                nx_st[i]  = S_RUN;
                            end
                        end else if (nx_stall != 8'hFF) begin
                            nx_stall = nx_stall + 8'd1;
                        end
                    end
                    default: nx_st[i] = S_IDLE;
                endcase
            end

            if (nx_started && (nx_st[0] == S_IDLE) && (nx_st[1] == S_IDLE)) nx_done = 1'b1;
        end
        // The pick rule on the NEXT state. `st`/`im`/`pick_q` all load on the same edge, so this q equals the rule
        // applied to the state it sits beside. The order bit comes from `older_q`; the compare of the image counters
        // is gone.
        nx_older = older_q;
        if (start)        nx_older = 1'b0;
        else if (nx_adv)  nx_older = ~older_q;
        nx_pick = ((nx_st[0] == S_RUN) &&
                   (!(nx_st[1] == S_RUN) || (nx_older == 1'b0))) ? 1'b0 : 1'b1;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < CTX; i++) begin
                st[i]   <= S_IDLE;
                lyr[i]  <= '0;
                im[i]   <= '0;
                left[i] <= 16'd0;
            end
            sel_q      <= 1'b0;
            pick_q     <= 1'b1;
            older_q    <= 1'b0;
            adv_slot_q <= 1'b0;
            started_q  <= 1'b0;
            img_adv_q  <= 1'b0;
            last_run_q <= 1'b0;
            n_img      <= 16'd1;
            stall_q    <= 8'd0;
            done       <= 1'b0;
        end else begin
            for (int i = 0; i < CTX; i++) begin
                st[i]   <= nx_st[i];
                lyr[i]  <= nx_lyr[i];
                im[i]   <= nx_im[i];
                left[i] <= nx_left[i];
            end
            sel_q      <= nx_sel;
            pick_q     <= nx_pick;
            older_q    <= nx_older;
            adv_slot_q <= nx_adv_slot;
            started_q  <= nx_started;
            img_adv_q  <= nx_adv;
            stall_q    <= nx_stall;
            done       <= nx_done;
            if (start) n_img <= n_img_next;
            // The run's own last bit, held for as long as the walk of that run can still be draining.
            if (ack) last_run_q <= desc_last;
        end
    end

endmodule
