// tile_reencode.sv
//
// Fabric decode-and-reencode of one forward weight tile into one tile-encoded tile (docs/rtl-plan.md 5.191.6).
//
// Input: 16 forward records of one 16x16 weight tile, row r = output r's 16 input values in one 1-D block, with
// its own block scale (the forward weight view from DDR). Output: 16 tile-encoded records with one shared tile
// scale, either in row order or transposed (dA weight operand), through the shared encoder and maximum ports.
//
// The module owns no encoder and no maximum unit. It drives the training-side ports of `enc_share` exactly as
// `tile_encode` does: decode one record per clock with `decode_at_p`, hold the 256 integers in a tile buffer,
// measure the tile maximum four values per clock, then encode 16 records with the shared `enc_block`.
//
// This first form encodes one record at a time (sequential) and is the proven-function baseline for the stage 2
// throughput-parameterized version.
`timescale 1ns/1ps

module tile_reencode
  import fpg4_pkg::*;
#(
    parameter int unsigned PW  = 7,
    parameter int unsigned TAW = 8
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     start,
    input  logic signed [8:0]        p_exp,
    input  logic                     up,
    input  logic                     transpose,

    input  logic                     in_valid,
    output logic                     in_ready,
    input  logic [71:0]              in_rec,

    output logic                     busy,
    output logic                     done,
    output logic [31:0]              tiles,
    output logic [31:0]              clips,

    output logic                     out_valid,
    input  logic                     out_ready,
    output logic [71:0]              out_rec,
    output logic [3:0]               out_idx,

    // shared encoder side (same contract as tile_encode's enc_*_o / amax_*_o)
    output logic                     enc_start_o,
    output logic signed [8:0]        enc_p_exp_o,
    output logic                     enc_up_o,
    output logic signed [ACC_W-1:0]  enc_v_o[BLOCK],
    output logic                     enc_vs_o[BLOCK],
    output logic signed [ACC_W-1:0]  enc_amax_o,
    output logic                     enc_amax_ok_o,
    input  payload_t                 enc_p_i[BLOCK],
    input  scale_t                   enc_scale_i,
    input  logic                     enc_clip_i,
    input  logic                     enc_done_i,
    output logic                     amax_start_o,
    output logic                     amax_valid_o,
    output logic                     amax_last_o,
    output logic signed [ACC_W-1:0]  amax_v_o[4],
    input  logic signed [ACC_W-1:0]  amax_mag_i,
    input  logic                     amax_done_i
);

    typedef enum logic [2:0] {S_IDLE, S_IN, S_MAX, S_WAITMAX, S_ENC_START, S_ENC_WAIT, S_EMIT} state_e;
    state_e st;

    logic signed [8:0]        p_q;
    logic                     up_q, tr_q;
    logic [ACC_W-1:0]         tile [0:255];
    logic [4:0]               rec_cnt_q;
    logic [4:0]               row_pipe_q;
    logic [4:0]               dec_row_q;
    logic [8:0]               max_idx_q;
    logic [ACC_W-1:0]         amax_q;
    logic [3:0]               enc_rec_q;
    logic [71:0]              rec_buf_q;
    logic [31:0]              tiles_q, clips_q;
    logic                     done_q;

    // ---- decode one forward record per accepted clock
    logic        dec_en;
    logic [3:0] dec_code[BLOCK];
    logic signed [ACC_W-1:0] dec_v[BLOCK];
    logic        dec_valid;
    always_comb begin
        for (int i = 0; i < BLOCK; i++) dec_code[i] = 4'(in_rec[i*4 +: 4]);
    end
    decode_at_p #(.N(BLOCK), .PW(PW), .WW(8), .OW(ACC_W)) u_dec (
        .clk(clk), .clr(clr), .en(dec_en), .P(PW'(p_q)), .ws(scale_t'(in_rec[71:64])),
        .code(dec_code), .v(dec_v), .valid(dec_valid));

    wire in_take = in_valid && in_ready;
    assign in_ready = (st == S_IN) && (rec_cnt_q < 5'd16);
    assign dec_en   = in_take;

    // ---- maximum pass: four tile values per clock
    always_comb begin
        amax_start_o = (st == S_MAX) && (max_idx_q == 9'd0);
        amax_valid_o = (st == S_MAX);
        amax_last_o  = (st == S_MAX) && (max_idx_q == 9'd252);
        for (int k = 0; k < 4; k++) amax_v_o[k] = ACC_W'(tile[max_idx_q + 9'(k)]);
    end

    // ---- encode pass: oriented row or column at tile scale
    logic signed [ACC_W-1:0] val_c[BLOCK];
    logic [ACC_W-1:0]        mag_c[BLOCK];
    logic                    sgn_c[BLOCK];
    always_comb begin
        for (int k = 0; k < BLOCK; k++) begin
            int idx;
            idx = tr_q ? (k * 16 + int'(enc_rec_q)) : (int'(enc_rec_q) * 16 + k);
            val_c[k] = ACC_W'(tile[idx]);
            sgn_c[k] = val_c[k][ACC_W-1];
            mag_c[k] = sgn_c[k] ? ACC_W'(-val_c[k]) : ACC_W'(val_c[k]);
        end
    end

    assign enc_start_o   = (st == S_ENC_START);
    assign enc_p_exp_o   = p_q;
    assign enc_up_o      = up_q;
    assign enc_amax_o    = amax_q;
    assign enc_amax_ok_o = 1'b1;
    always_comb begin
        for (int k = 0; k < BLOCK; k++) begin
            enc_v_o[k]  = signed'(mag_c[k]);
            enc_vs_o[k] = sgn_c[k];
        end
    end

    logic [63:0] pay_now;
    always_comb begin
        pay_now = 64'd0;
        for (int k = 0; k < BLOCK; k++) pay_now[k*4 +: 4] = enc_p_i[k];
    end

    assign out_valid = (st == S_EMIT);
    assign out_rec   = rec_buf_q;
    assign out_idx   = enc_rec_q;
    assign busy      = (st != S_IDLE);
    assign done      = done_q;
    assign tiles     = tiles_q;
    assign clips     = clips_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= S_IDLE;
            p_q        <= '0;
            up_q       <= 1'b0;
            tr_q       <= 1'b0;
            rec_cnt_q  <= 5'd0;
            row_pipe_q <= 5'd0;
            dec_row_q  <= 5'd0;
            max_idx_q  <= 9'd0;
            amax_q     <= '0;
            enc_rec_q  <= 4'd0;
            rec_buf_q  <= 72'd0;
            tiles_q    <= 32'd0;
            clips_q    <= 32'd0;
            done_q     <= 1'b0;
        end else begin
            done_q <= 1'b0;
            if (dec_valid) begin
                for (int i = 0; i < BLOCK; i++) begin
                    tile[{dec_row_q[3:0], 4'b0000} + i] <= ACC_W'(dec_v[i]);
                end
                dec_row_q <= dec_row_q + 5'd1;
            end
            case (st)
                S_IDLE: begin
                    if (start) begin
                        p_q        <= p_exp;
                        up_q       <= up;
                        tr_q       <= transpose;
                        rec_cnt_q  <= 5'd0;
                        row_pipe_q <= 5'd0;
                        dec_row_q  <= 5'd0;
                        max_idx_q  <= 9'd0;
                        enc_rec_q  <= 4'd0;
                        st         <= S_IN;
                    end
                end
                S_IN: begin
                    if (in_take) begin
                        row_pipe_q <= rec_cnt_q;
                        rec_cnt_q  <= rec_cnt_q + 5'd1;
                        if (rec_cnt_q == 5'd15) st <= S_MAX;
                    end
                end
                S_MAX: begin
                    if (max_idx_q == 9'd252) begin
                        st <= S_WAITMAX;
                    end else begin
                        max_idx_q <= max_idx_q + 9'd4;
                    end
                end
                S_WAITMAX: begin
                    if (amax_done_i) begin
                        amax_q     <= ACC_W'(amax_mag_i);
                        enc_rec_q  <= 4'd0;
                        st         <= S_ENC_START;
                    end
                end
                S_ENC_START: st <= S_ENC_WAIT;
                S_ENC_WAIT: begin
                    if (enc_done_i) begin
                        rec_buf_q <= {enc_scale_i, pay_now};
                        if (enc_clip_i) clips_q <= clips_q + 32'd1;
                        st <= S_EMIT;
                    end
                end
                S_EMIT: begin
                    if (out_ready) begin
                        if (enc_rec_q == 4'd15) begin
                            tiles_q <= tiles_q + 32'd1;
                            done_q  <= 1'b1;
                            st      <= S_IDLE;
                        end else begin
                            enc_rec_q <= enc_rec_q + 4'd1;
                            st        <= S_ENC_START;
                        end
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
