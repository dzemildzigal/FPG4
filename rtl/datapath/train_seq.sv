`timescale 1ns/1ps

// train_seq: the six optimizer walks of one training step, in `train_step`'s order.
//
// THE ORDER IS THE WHOLE MODULE. `train_step` finishes a LAYER before it starts the next one, and inside a layer it moves
// the weight tensor first and the bias column second. So the sequence is
//
//     layer nought: weight, bias     layer one: weight, bias     layer two: weight, bias
//
// and not all the weights and then all the biases. The two walks are two instances because a weight tensor keeps its
// momentum at sixteen bits and a bias column at forty; this module only says which one runs and with which descriptor.
//
// IT CARRIES NOTHING. Every number here is a descriptor field the host wrote: the block count, the point, the gradient
// point, the Adam clock and the step size. This module moves them to the walk that is running and holds the order. A
// module that carried arithmetic would be a second place for a bias to hide.
//
// THE PHASE IS LATCHED, NOT COMBINATIONAL. `P_o`, `pg_o`, `ct_o` and `at_o` change only when a walk starts, so a walk
// that is running sees the descriptor it started with even while this module prepares the next one (§5.77).

module train_seq
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 3,
    parameter int unsigned PW     = 7,
    parameter int unsigned AW     = 48
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [31:0]          nblk_w[NLAYER],
    input  logic [31:0]          nblk_b[NLAYER],
    input  logic [PW-1:0]        P_w[NLAYER],
    input  logic [PW-1:0]        pg_w[NLAYER],
    input  logic [PW-1:0]        P_b[NLAYER],
    input  logic [PW-1:0]        pg_b[NLAYER],
    input  logic signed [AW-1:0] ct_w[NLAYER],
    input  logic signed [AW-1:0] at_w[NLAYER],
    input  logic signed [AW-1:0] ct_b[NLAYER],
    input  logic signed [AW-1:0] at_b[NLAYER],

    output logic                 w_start,
    output logic                 b_start,
    output logic [31:0]          nblk_o,
    output logic [PW-1:0]        P_o,
    output logic [PW-1:0]        pg_o,
    output logic signed [AW-1:0] ct_o,
    output logic signed [AW-1:0] at_o,
    input  logic                 w_done,
    input  logic                 b_done,

    output logic [1:0]           layer_o,
    output logic                 phase_o,      // nought is the weight tensor, one is the bias column
    output logic                 busy,
    output logic                 done
  );

    typedef enum logic [2:0] {S_IDLE, S_W, S_WW, S_B, S_BW, S_DONE} state_t;
    state_t st;

    logic [1:0] lay;

    always_ff @(posedge clk) begin
        if (clr) begin
            st      <= S_IDLE;
            w_start <= 1'b0;
            b_start <= 1'b0;
            layer_o <= '0;
            phase_o <= 1'b0;
            nblk_o  <= '0;
            P_o     <= '0;
            pg_o    <= '0;
            ct_o    <= '0;
            at_o    <= '0;
            done    <= 1'b0;
        end else begin
            w_start <= 1'b0;
            b_start <= 1'b0;
            done    <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        lay     <= '0;
                        layer_o <= '0;
                        st      <= S_W;
                    end
                end
                // the weight tensor of this layer
                S_W: begin
                    nblk_o  <= nblk_w[lay];
                    P_o     <= P_w[lay];
                    pg_o    <= pg_w[lay];
                    ct_o    <= ct_w[lay];
                    at_o    <= at_w[lay];
                    phase_o <= 1'b0;
                    w_start <= 1'b1;
                    st      <= S_WW;
                end
                S_WW: begin
                    if (w_done) st <= S_B;
                end
                // then its bias column
                S_B: begin
                    nblk_o  <= nblk_b[lay];
                    P_o     <= P_b[lay];
                    pg_o    <= pg_b[lay];
                    ct_o    <= ct_b[lay];
                    at_o    <= at_b[lay];
                    phase_o <= 1'b1;
                    b_start <= 1'b1;
                    st      <= S_BW;
                end
                S_BW: begin
                    if (b_done) begin
                        if (lay + 2'd1 >= 2'(NLAYER)) st <= S_DONE;
                        else begin
                            lay     <= lay + 2'd1;
                            layer_o <= lay + 2'd1;
                            st      <= S_W;
                        end
                    end
                end
                S_DONE: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign busy = (st != S_IDLE);

endmodule
