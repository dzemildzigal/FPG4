`timescale 1ns/1ps

// train_aux: the host staging bank and the optimizer record wrapper.
//
// The host moves one ADR-049 record into `opt_stage` through the training window, starts the weight or bias
// optimizer block, and reads the moved record back. The arithmetic lives in `opt_rec` -> `opt_serial`.

module train_aux
  import fpg4_pkg::*;
#(
    parameter int unsigned PW = 7,
    parameter int unsigned AW = 48
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 tw_we,
    input  logic [11:0]          aw_addr,
    input  logic [31:0]          w_data,
    input  logic [11:0]          ar_addr,
    output logic [31:0]          aux_rdata,
    output logic                 aux_sel,

    input  logic                 opt_w_start,
    input  logic                 opt_b_start,
    input  logic [31:0]          opt_nblk,
    input  logic [PW-1:0]        opt_P,
    input  logic [PW-1:0]        opt_pg,
    input  logic signed [AW-1:0] opt_ct,
    input  logic signed [AW-1:0] opt_at,
    input  logic [1:0]           opt_layer,
    input  logic                 opt_phase
);

    localparam int NW_W = 32;   // (16*16+63)/64 + 1 + 10 + 3 + 1 + 1 + 12
    localparam int NW_B = 38;   // (16*40+63)/64 + 1 + 10 + 3 + 1 + 1 + 12

    logic [63:0] opt_stage[0:NW_B-1];
    logic [5:0]  opt_widx, opt_ridx;
    logic [31:0] opt_lo_q;
    logic        w_go_q, b_go_q;
    logic        done_any_q, done_bias_q;
    logic        w_done_q, b_done_q;
    logic [31:0] op_nblk_q;
    logic [PW-1:0] op_P_q, op_pg_q;
    logic signed [AW-1:0] op_ct_q, op_at_q;
    logic [1:0] op_layer_q;
    logic op_phase_q;

    logic [NW_W*64-1:0] rec_w_i, rec_w_o;
    logic [NW_B*64-1:0] rec_b_i, rec_b_o;
    always_comb begin
        for (int i = 0; i < NW_W; i++) rec_w_i[i*64 +: 64] = opt_stage[i];
        for (int i = 0; i < NW_B; i++) rec_b_i[i*64 +: 64] = opt_stage[i];
    end

    logic w_busy, w_done, w_ecl, b_busy, b_done, b_ecl;
    logic [4:0] w_hot, w_inj, b_hot, b_inj;
    logic [5:0] w_clip, b_clip;

    opt_rec #(.N(16), .MW(16), .VW(40), .EW(11), .GW(48), .PW(PW), .WW(8), .AW(AW),
              .QUNITS(2), .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0), .NWORDS(NW_W)) u_w (
        .clk(clk), .clr(clr), .start(w_go_q),
        .P(op_P_q), .pg(op_pg_q), .ct(op_ct_q), .at(op_at_q),
        .rec_i(rec_w_i), .rec_o(rec_w_o),
        .hot_o(w_hot), .clip_o(w_clip), .inj_o(w_inj), .enc_clip_o(w_ecl),
        .busy(w_busy), .done(w_done));

    opt_rec #(.N(16), .MW(40), .VW(40), .EW(11), .GW(48), .PW(PW), .WW(8), .AW(AW),
              .QUNITS(2), .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1), .NWORDS(NW_B)) u_b (
        .clk(clk), .clr(clr), .start(b_go_q),
        .P(op_P_q), .pg(op_pg_q), .ct(op_ct_q), .at(op_at_q),
        .rec_i(rec_b_i), .rec_o(rec_b_o),
        .hot_o(b_hot), .clip_o(b_clip), .inj_o(b_inj), .enc_clip_o(b_ecl),
        .busy(b_busy), .done(b_done));

    logic [4:0] last_hot;
    logic [5:0] last_clip;
    logic [4:0] last_inj;
    logic       last_ecl;

    always_ff @(posedge clk) begin
        if (clr) begin
            opt_widx <= '0; opt_ridx <= '0; opt_lo_q <= '0;
            w_go_q <= 1'b0; b_go_q <= 1'b0;
            done_any_q <= 1'b0; done_bias_q <= 1'b0;
            w_done_q <= 1'b0; b_done_q <= 1'b0;
            op_nblk_q <= '0; op_P_q <= '0; op_pg_q <= '0; op_ct_q <= '0; op_at_q <= '0;
            op_layer_q <= '0; op_phase_q <= 1'b0;
            last_hot <= '0; last_clip <= '0; last_inj <= '0; last_ecl <= 1'b0;
            for (int i = 0; i < NW_B; i++) opt_stage[i] <= '0;
        end else begin
            w_go_q <= 1'b0;
            b_go_q <= 1'b0;
            w_done_q <= 1'b0;
            b_done_q <= 1'b0;

            if (opt_w_start || opt_b_start) begin
                op_nblk_q  <= opt_nblk;
                op_P_q     <= opt_P;
                op_pg_q    <= opt_pg;
                op_ct_q    <= opt_ct;
                op_at_q    <= opt_at;
                op_layer_q <= opt_layer;
                op_phase_q <= opt_phase;
            end

            if (w_done) begin
                for (int i = 0; i < NW_W; i++) opt_stage[i] <= rec_w_o[i*64 +: 64];
                done_any_q  <= 1'b1;
                done_bias_q <= 1'b0;
                last_hot <= w_hot; last_clip <= w_clip; last_inj <= w_inj; last_ecl <= w_ecl;
                w_done_q <= 1'b1;
            end else if (b_done) begin
                for (int i = 0; i < NW_B; i++) opt_stage[i] <= rec_b_o[i*64 +: 64];
                done_any_q  <= 1'b1;
                done_bias_q <= 1'b1;
                last_hot <= b_hot; last_clip <= b_clip; last_inj <= b_inj; last_ecl <= b_ecl;
                b_done_q <= 1'b1;
            end

            if (tw_we) begin
                case (aw_addr)
                    12'h330: opt_widx <= w_data[5:0];
                    12'h334: opt_lo_q <= w_data;
                    12'h338: begin
                        opt_stage[opt_widx] <= {w_data, opt_lo_q};
                        if (opt_widx + 6'd1 < 6'(NW_B)) opt_widx <= opt_widx + 6'd1;
                    end
                    12'h33C: opt_ridx <= w_data[5:0];
                    12'h348: if (w_data[0]) begin
                        w_go_q <= 1'b1;
                        done_any_q <= 1'b0; done_bias_q <= 1'b0;
                    end
                    12'h34C: if (w_data[0]) begin
                        b_go_q <= 1'b1;
                        done_any_q <= 1'b0; done_bias_q <= 1'b0;
                    end
                    12'h360: op_P_q <= w_data[PW-1:0];
                    12'h364: op_pg_q <= w_data[PW-1:0];
                    12'h368: op_ct_q[31:0] <= w_data;
                    12'h36C: op_ct_q[47:32] <= w_data[15:0];
                    12'h370: op_at_q[31:0] <= w_data;
                    12'h374: op_at_q[47:32] <= w_data[15:0];
                    default: ;
                endcase
            end
        end
    end

    assign aux_sel = (ar_addr >= 12'h330) && (ar_addr < 12'h380);
    always_comb begin
        aux_rdata = 32'd0;
        case (ar_addr)
            12'h340: aux_rdata = opt_stage[opt_ridx][31:0];
            12'h344: aux_rdata = opt_stage[opt_ridx][63:32];
            12'h350: aux_rdata = {8'd0, last_clip, last_inj, last_hot, 4'd0,
                                   done_bias_q, done_any_q, (b_busy || b_go_q), (w_busy || w_go_q)};
            12'h354: aux_rdata = op_nblk_q;
            12'h358: aux_rdata = {15'd0, last_ecl, last_inj, last_clip, last_hot};
            12'h35C: aux_rdata = {29'd0, op_phase_q, op_layer_q};
            default: aux_rdata = 32'd0;
        endcase
    end
endmodule
