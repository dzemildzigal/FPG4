// grad_rec_ser.sv
//
// Serial gradient record writer for the stage-2 engine.  It accepts sixteen 48-bit gradient values one per
// handshake, packs each group of four values into three 64-bit words (192 bits = 3 words), and writes the
// twelve words of the record.  The caller supplies the scalar value selected from the accumulator store
// (dW) or from the bias sum register (bias) at `src_idx`.
`timescale 1ns/1ps

module grad_rec_ser
  import fpg4_pkg::*;
#(
    parameter int unsigned GW = 48,
    parameter int unsigned AW = 32
)(
    input  logic                 clk,
    input  logic                 clr,

    input  logic                 start,
    input  logic                 stall,
    input  logic [AW-1:0]        base,
    input  logic [AW-1:0]        stride,
    input  logic [15:0]          nrec,
    input  logic [15:0]          goff,

    input  logic                 vld,
    input  logic signed [GW-1:0] src_val,
    output logic [3:0]           src_idx,

    output logic                 wr_en,
    output logic [AW-1:0]        wr_addr,
    output logic [63:0]          wr_data,

    output logic                 ready,
    output logic                 busy,
    output logic                 done
);

    typedef enum logic [1:0] { S_IDLE, S_LOAD, S_EMIT, S_DONE } state_e;
    state_e state_q;

    logic [AW-1:0] stride_q;
    logic [AW-1:0] rec_base_q;
    logic [AW-1:0] addr_q;
    logic [15:0]   nrec_q, rec_q;
    logic [4:0]    idx_q;
    logic [1:0]    word_q;
    logic [191:0]  hold_q;

    assign ready   = (state_q == S_LOAD) && !stall;
    assign busy    = (state_q != S_IDLE) && (state_q != S_DONE);
    assign done    = (state_q == S_DONE);
    assign src_idx = idx_q[3:0];

    assign wr_en   = (state_q == S_EMIT) && !stall;
    assign wr_addr = addr_q;
    always_comb begin
        case (word_q)
            2'd0: wr_data = hold_q[63:0];
            2'd1: wr_data = hold_q[127:64];
            default: wr_data = hold_q[191:128];
        endcase
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            state_q    <= S_IDLE;
            stride_q   <= '0;
            rec_base_q <= '0;
            addr_q     <= '0;
            nrec_q     <= 16'd0;
            rec_q      <= 16'd0;
            idx_q      <= 5'd0;
            word_q     <= 2'd0;
        end else begin
            case (state_q)
                S_IDLE, S_DONE: begin
                    if (start) begin
                        stride_q   <= stride;
                        rec_base_q <= base + AW'(goff);
                        addr_q     <= base + AW'(goff);
                        nrec_q     <= nrec;
                        rec_q      <= 16'd0;
                        idx_q      <= 5'd0;
                        word_q     <= 2'd0;
                        state_q    <= (nrec == 16'd0) ? S_DONE : S_LOAD;
                    end
                end
                S_LOAD: begin
                    if (vld && ready) begin
                        hold_q <= {src_val, hold_q[191:48]};
                        idx_q  <= idx_q + 5'd1;
                        if (idx_q[1:0] == 2'd3) begin
                            word_q  <= 2'd0;
                            state_q <= S_EMIT;
                        end
                    end
                end
                S_EMIT: begin
                    if (!stall) begin
                        if (word_q == 2'd2) begin
                            if (idx_q == 5'd16) begin
                                if (rec_q + 16'd1 == nrec_q) begin
                                    idx_q   <= 5'd0;
                                    word_q  <= 2'd0;
                                    state_q <= S_DONE;
                                end else begin
                                    rec_q      <= rec_q + 16'd1;
                                    rec_base_q <= rec_base_q + stride_q;
                                    addr_q     <= rec_base_q + stride_q;
                                    idx_q      <= 5'd0;
                                    word_q     <= 2'd0;
                                    state_q    <= S_LOAD;
                                end
                            end else begin
                                addr_q  <= addr_q + AW'(1);
                                word_q  <= 2'd0;
                                state_q <= S_LOAD;
                            end
                        end else begin
                            addr_q <= addr_q + AW'(1);
                            word_q <= word_q + 2'd1;
                        end
                    end
                end
                default: state_q <= S_IDLE;
            endcase
        end
    end

endmodule
