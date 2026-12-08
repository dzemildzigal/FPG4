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
    output logic              img_adv,    // one pulse, the image counter moved
    output logic              busy,
    output logic              done,

    // A BOUNDARY THAT NEVER CLEARS IS A HANG, AND A HANG MUST NOT BE SILENT. `stall` counts the clocks spent waiting in
    // the quiet state and saturates at two hundred and fifty five instead of wrapping. A read back of 255 after a run
    // says the encoder or the read out never drained, which is a name for the fault and not a number to guess about.
    output logic [7:0]        stall
);

    // ------------------------------------------------------------------ the four states
    // S_RUN   a run is wanted, waiting for the sequencer to take it
    // S_WALK  the sequencer took it, waiting for the walk to finish
    // S_QUIET the walk is done, waiting for the read out and the encoder to drain
    typedef enum logic [1:0] {
      S_IDLE  = 2'd0,
      S_RUN   = 2'd1,
      S_WALK  = 2'd2,
      S_QUIET = 2'd3
    } state_e;

    state_e st;
    logic [15:0] n_img;     // images this start runs, latched at the start so a write during a run cannot move it
    logic       img_adv_q;
    logic [7:0] stall_q;

    // THE LAST ENTRY IN SINGLE LAYER MODE IS ALWAYS THE LAST ONE THERE IS. There is only one layer, so the loop must
    // not advance past it whatever the descriptor happens to say.
    wire is_last = model_en ? desc_last : 1'b1;
    wire last_img = ((img + 16'd1) >= n_img);

    assign img_adv = img_adv_q;
    assign stall   = stall_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            st        <= S_IDLE;
            want      <= 1'b0;
            layer     <= '0;
            img       <= '0;
            img_adv_q <= 1'b0;
            n_img     <= 16'd1;
            busy      <= 1'b0;
            done      <= 1'b0;
            stall_q   <= 8'd0;
        end else begin
            img_adv_q <= 1'b0;

            case (st)
                // ---------------------------------------------------------------------------- wait for a start
                S_IDLE: begin
                    if (start) begin
                        want    <= 1'b1;
                        layer   <= '0;
                        img     <= '0;
                        n_img   <= (img_n == 16'd0) ? 16'd1 : img_n;
                        busy    <= 1'b1;
                        done    <= 1'b0;
                        stall_q <= 8'd0;
                        st      <= S_RUN;
                    end
                end

                // ---------------------------------------------------------------------------- offer the run
                S_RUN: begin
                    if (ack) begin
                        want <= 1'b0;
                        st   <= S_WALK;
                    end
                end

                // ---------------------------------------------------------------------------- wait for the walk
                S_WALK: begin
                    if (run_done) begin
                        // IN SINGLE LAYER MODE THE READ OUT IS THE PROCESSING SYSTEM'S BUSINESS, exactly as it was
                        // before this block existed. Waiting for it here would wait for a command that only arrives
                        // after `done`, and the engine would never finish.
                        if (model_en) st <= S_QUIET;
                        else begin
                            if (is_last && last_img) begin
                                busy <= 1'b0;
                                done <= 1'b1;
                                st   <= S_IDLE;
                            end else if (is_last) begin
                                // the descriptor loop is one entry deep here, so the layer counter stays at zero
                                img       <= img + 16'd1;
                                img_adv_q <= 1'b1;
                                want      <= 1'b1;
                                st        <= S_RUN;
                            end else begin
                                layer <= layer + LAYER_W'(1);
                                want  <= 1'b1;
                                st    <= S_RUN;
                            end
                        end
                    end
                end

                // ---------------------------------------------------------------------------- wait for the drain
                S_QUIET: begin
                    if (quiet) begin
                        if (is_last && last_img) begin
                            busy <= 1'b0;
                            done <= 1'b1;
                            st   <= S_IDLE;
                        end else if (is_last) begin
                            layer     <= '0;
                            img       <= img + 16'd1;
                            img_adv_q <= 1'b1;
                            want      <= 1'b1;
                            st        <= S_RUN;
                        end else begin
                            layer <= layer + LAYER_W'(1);
                            want  <= 1'b1;
                            st    <= S_RUN;
                        end
                    end else if (stall_q != 8'hFF) begin
                        stall_q <= stall_q + 8'd1;
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
