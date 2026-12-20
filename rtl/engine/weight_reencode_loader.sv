`timescale 1ns/1ps

// weight_reencode_loader.sv
//
// Stream a layer's forward weight tiles through `tile_reencode` (transposed) and write the 16 re-encoded
// records of each tile into the lane-private weight window for the dA walk.
//
// INPUT ORDER is the forward weight view's tile-major order: forward output block b outer (one block of 16
// classes for dA), forward reduction block g inner (one block of 16 input features).  Each forward tile is
// 16 records of 72 bits.
//
// ROUTING: output record r of tile (b, g) is feature f = g*16 + r.  It belongs to lane f mod LANES and to
// supergroup sg = f / LANES.  Its window address is {sg[3:0], b[2:0]} in the low seven bits of the 9-bit
// window address (the upper bits stay zero).  This matches the dA walk address used by `forward_seq`.
module weight_reencode_loader
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 64,
    parameter int unsigned AW    = 9,
    parameter int unsigned PW    = 7
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    start,
    input  logic signed [8:0]       p_exp,
    input  logic                    up,
    input  logic                    transpose,
    input  logic [15:0]             n_out_blocks,  // forward output blocks b (dA: class blocks)
    input  logic [15:0]             n_kb,          // forward reduction blocks g (dA: feature groups)

    // one 72-bit forward record per accepted clock
    input  logic                    in_valid,
    output logic                    in_ready,
    input  logic [71:0]             in_rec,

    // lane window write ports
    output logic                    wr_en[LANES],
    output logic [AW-1:0]           wr_addr[LANES],
    output logic [71:0]             wr_data[LANES],

    output logic                    busy,
    output logic                    done,
    output logic [31:0]             tiles_done,
    output logic [31:0]             clips,

    // shared encoder and maximum units (same contract as tile_reencode)
    output logic                    enc_start_o,
    output logic signed [8:0]       enc_p_exp_o,
    output logic                    enc_up_o,
    output logic signed [ACC_W-1:0] enc_v_o[BLOCK],
    output logic                    enc_vs_o[BLOCK],
    output logic signed [ACC_W-1:0] enc_amax_o,
    output logic                    enc_amax_ok_o,
    input  payload_t                enc_p_i[BLOCK],
    input  scale_t                  enc_scale_i,
    input  logic                    enc_clip_i,
    input  logic                    enc_done_i,
    output logic                    amax_start_o,
    output logic                    amax_valid_o,
    output logic                    amax_last_o,
    output logic signed [ACC_W-1:0] amax_v_o[4],
    input  logic signed [ACC_W-1:0] amax_mag_i,
    input  logic                    amax_done_i
);

    localparam int unsigned LSH = (LANES <= 1) ? 1 : $clog2(LANES);

    typedef enum logic [1:0] {S_IDLE, S_START, S_RUN} state_e;
    state_e st;

    logic signed [8:0] p_q;
    logic              up_q, tr_q;
    logic [15:0]       b_cur, g_cur;
    logic [4:0]        in_cnt;
    logic              done_q;
    logic [31:0]       tiles_q;

    // tile_reencode
    logic              tr_start;
    logic              tr_busy, tr_done;
    logic              tr_in_valid, tr_in_ready;
    logic              tr_out_valid, tr_out_ready;
    logic [71:0]       tr_out_rec;
    logic [3:0]        tr_out_idx;
    logic [31:0]       tr_tiles, tr_clips;

    logic signed [ACC_W-1:0] int_zero[BLOCK];
    always_comb for (int i = 0; i < BLOCK; i++) int_zero[i] = '0;
    tile_reencode #(.PW(PW), .TAW(8)) u_reenc (
        .clk(clk), .clr(clr),
        .start(tr_start), .p_exp(p_q), .up(up_q), .transpose(tr_q),
        .int_mode(1'b0), .int_valid(1'b0), .int_ready(), .int_row(4'd0), .int_v(int_zero),
        .emit_both(1'b0), .out_col(),
        .in_valid(tr_in_valid), .in_ready(tr_in_ready), .in_rec(in_rec),
        .busy(tr_busy), .done(tr_done), .tiles(tr_tiles), .clips(tr_clips),
        .out_valid(tr_out_valid), .out_ready(tr_out_ready), .out_rec(tr_out_rec), .out_idx(tr_out_idx),
        .enc_start_o(enc_start_o), .enc_p_exp_o(enc_p_exp_o), .enc_up_o(enc_up_o),
        .enc_v_o(enc_v_o), .enc_vs_o(enc_vs_o), .enc_amax_o(enc_amax_o), .enc_amax_ok_o(enc_amax_ok_o),
        .enc_p_i(enc_p_i), .enc_scale_i(enc_scale_i), .enc_clip_i(enc_clip_i), .enc_done_i(enc_done_i),
        .amax_start_o(amax_start_o), .amax_valid_o(amax_valid_o), .amax_last_o(amax_last_o),
        .amax_v_o(amax_v_o), .amax_mag_i(amax_mag_i), .amax_done_i(amax_done_i));

    assign tr_start     = (st == S_START) && (n_out_blocks != 16'd0) && (n_kb != 16'd0);
    assign tr_in_valid  = (st == S_RUN) && in_valid && (in_cnt < 5'd16);
    assign tr_out_ready = 1'b1;
    assign in_ready     = (st == S_RUN) && tr_in_ready && (in_cnt < 5'd16);

    // lane routing
    logic [15:0] f_idx, lane_c, sg_c;
    logic [AW-1:0] addr_c;
    always_comb begin
        f_idx  = (g_cur << 4) + {12'd0, tr_out_idx};
        lane_c = f_idx & 16'(LANES - 1);
        sg_c   = f_idx >> LSH;
        addr_c = AW'(((sg_c & 16'h000f) << 3) | (b_cur & 16'h0007));
        for (int l = 0; l < LANES; l++) begin
            wr_en[l]   = 1'b0;
            wr_addr[l] = '0;
            wr_data[l] = 72'd0;
            if ((st == S_RUN) && tr_out_valid && tr_out_ready && (lane_c == 16'(l))) begin
                wr_en[l]   = 1'b1;
                wr_addr[l] = addr_c;
                wr_data[l] = tr_out_rec;
            end
        end
    end

    assign busy       = (st != S_IDLE);
    assign done       = done_q;
    assign tiles_done = tiles_q;
    assign clips      = tr_clips;

    always_ff @(posedge clk) begin
        if (clr) begin
            st       <= S_IDLE;
            p_q      <= '0;
            up_q     <= 1'b0;
            tr_q     <= 1'b0;
            b_cur    <= 16'd0;
            g_cur    <= 16'd0;
            in_cnt   <= 5'd0;
            done_q   <= 1'b0;
            tiles_q  <= 32'd0;
        end else begin
            done_q <= 1'b0;
            if ((st == S_RUN) && tr_in_valid && tr_in_ready) in_cnt <= in_cnt + 5'd1;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        p_q     <= p_exp;
                        up_q    <= up;
                        tr_q    <= transpose;
                        b_cur   <= 16'd0;
                        g_cur   <= 16'd0;
                        in_cnt  <= 5'd0;
                        tiles_q <= 32'd0;
                        if ((n_out_blocks == 16'd0) || (n_kb == 16'd0)) begin
                            done_q <= 1'b1;
                        end else begin
                            st <= S_START;
                        end
                    end
                end
                S_START: begin
                    in_cnt <= 5'd0;
                    st     <= S_RUN;
                end
                S_RUN: begin
                    if (tr_done) begin
                        tiles_q <= tiles_q + 32'd1;
                        if ((b_cur + 16'd1 >= n_out_blocks) && (g_cur + 16'd1 >= n_kb)) begin
                            done_q <= 1'b1;
                            st     <= S_IDLE;
                        end else begin
                            if (g_cur + 16'd1 >= n_kb) begin
                                g_cur <= 16'd0;
                                b_cur <= b_cur + 16'd1;
                            end else begin
                                g_cur <= g_cur + 16'd1;
                            end
                            st <= S_START;
                        end
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
