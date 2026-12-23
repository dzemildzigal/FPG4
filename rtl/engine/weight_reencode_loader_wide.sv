`timescale 1ns/1ps

// weight_reencode_loader_wide.sv
//
// Stream forward weight tiles through `tile_reencode_wide` and write all sixteen transposed records
// of each output tile into the lane-private weight window in one clock.
//
// Input order is the forward weight view's tile-major order: output block b outer, reduction block g inner.
// Each input beat is one full tile: sixteen 72-bit forward records in `in_tile[r*72 +: 72]`.
// Output record r of tile (b, g) is feature f = g*16 + r, lane f mod LANES, supergroup sg = f / LANES.
// Its window address is {sg[3:0], b[2:0]} in the low seven bits of the AW-bit window address.
// LANES must be a power of two and at least 16. Then the sixteen records of one tile map to sixteen
// different lanes: lane band = g mod (LANES/16), row r = lane mod 16. One tile writes one band.
module weight_reencode_loader_wide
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
    input  logic [15:0]             n_out_blocks,
    input  logic [15:0]             n_kb,

    input  logic                    in_valid,
    output logic                    in_ready,
    input  logic [1151:0]           in_tile,

    output logic                    wr_en[LANES],
    output logic [AW-1:0]           wr_addr[LANES],
    output logic [71:0]             wr_data[LANES],

    output logic                    busy,
    output logic                    done,
    output logic [31:0]             tiles_done,
    output logic [31:0]             clips
);

    localparam int unsigned BANDW  = (LANES <= 16) ? 0 : ($clog2(LANES) - 4);
    localparam int unsigned GADDRW = BANDW + 4;

    typedef enum logic {S_IDLE, S_RUN} state_e;
    state_e st;

    logic signed [8:0] p_q;
    logic              up_q, tr_q;
    logic [31:0]       out_cnt_q;
    logic              in_active_q;
    logic              in_g_last_q, in_b_last_q, out_b_last_q;
    logic [15:0]       in_g_left_q, in_b_left_q, out_b_left_q;
    logic [15:0]       g_left_q, n_kb_m1;
    logic              last_g_q;
    logic [GADDRW-1:0] g_addr_q;
    logic [2:0]        b_addr_q;
    logic [31:0]       clips_q;
    logic              done_q;

    logic              tr_in_valid, tr_in_ready;
    logic              tr_out_valid;
    logic [1023:0]     tr_out_payload;
    logic [7:0]        tr_out_scale;
    logic              tr_out_clip;

    tile_reencode_wide #(.PW(PW), .TAW(8)) u_reenc (
        .clk(clk), .clr(clr),
        .in_valid(tr_in_valid), .in_ready(tr_in_ready),
        .p_exp(p_q), .up(up_q), .transpose(tr_q), .in_tile(in_tile),
        .out_valid(tr_out_valid), .out_payload(tr_out_payload),
        .out_scale(tr_out_scale), .out_clip(tr_out_clip));

    assign busy        = (st != S_IDLE);
    assign done        = done_q;
    assign tiles_done  = out_cnt_q;
    assign clips       = clips_q;
    assign tr_in_valid = (st == S_RUN) && in_valid && in_active_q;
    assign in_ready    = (st == S_RUN) && tr_in_ready && in_active_q;

    logic              out_fire;
    logic [AW-1:0]     addr_shared_c;
    assign out_fire = (st == S_RUN) && tr_out_valid;
    // g_addr_q holds g mod 2^(BANDW+4): low BANDW bits choose the lane band,
    // next four bits are sg[3:0], and b_addr_q holds b[2:0].
    always_comb begin
        logic [3:0] sg_low;
        sg_low = 4'(g_addr_q >> BANDW);
        addr_shared_c = AW'({sg_low, b_addr_q});
    end

    generate
        for (genvar l = 0; l < int'(LANES); l++) begin : g_lane
            localparam int unsigned ROW = l % 16;
            localparam int unsigned BAND = l / 16;
            if (BANDW == 0) begin : g_b0
                assign wr_en[l] = out_fire;
            end else begin : g_bn
                assign wr_en[l] = out_fire && (BANDW'(g_addr_q) == BANDW'(BAND));
            end
            assign wr_addr[l] = addr_shared_c;
            assign wr_data[l] = {tr_out_scale, tr_out_payload[ROW*64 +: 64]};
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= S_IDLE;
            p_q        <= '0;
            up_q       <= 1'b0;
            tr_q       <= 1'b0;
            in_active_q <= 1'b0;
            in_g_last_q <= 1'b0;
            in_b_last_q <= 1'b0;
            out_b_last_q <= 1'b0;
            in_g_left_q <= 16'd0;
            in_b_left_q <= 16'd0;
            out_b_left_q <= 16'd0;
            out_cnt_q  <= 32'd0;
            g_left_q   <= 16'd0;
            n_kb_m1    <= 16'd0;
            last_g_q   <= 1'b0;
            g_addr_q   <= '0;
            b_addr_q   <= 3'd0;
            clips_q    <= 32'd0;
            done_q     <= 1'b0;
        end else begin
            done_q <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        p_q        <= p_exp;
                        up_q       <= up;
                        tr_q       <= transpose;
                        n_kb_m1    <= n_kb - 16'd1;
                        last_g_q   <= (n_kb == 16'd1);
                        clips_q    <= 32'd0;
                        g_addr_q   <= '0;
                        b_addr_q   <= 3'd0;
                        out_cnt_q  <= 32'd0;
                        if ((n_out_blocks == 16'd0) || (n_kb == 16'd0)) begin
                            in_active_q  <= 1'b0;
                            in_g_last_q  <= 1'b0;
                            in_b_last_q  <= 1'b0;
                            out_b_last_q <= 1'b0;
                            in_g_left_q  <= 16'd0;
                            in_b_left_q  <= 16'd0;
                            out_b_left_q <= 16'd0;
                            done_q       <= 1'b1;
                        end else begin
                            in_active_q  <= 1'b1;
                            in_g_left_q  <= n_kb - 16'd1;
                            in_g_last_q  <= (n_kb == 16'd1);
                            in_b_left_q  <= n_out_blocks;
                            in_b_last_q  <= (n_out_blocks == 16'd1);
                            out_b_left_q <= n_out_blocks;
                            out_b_last_q <= (n_out_blocks == 16'd1);
                            g_left_q     <= n_kb - 16'd1;
                            st           <= S_RUN;
                        end
                    end
                end
                S_RUN: begin
                    if (tr_in_valid && tr_in_ready) begin
                        if (in_g_last_q) begin
                            if (in_b_last_q) begin
                                in_active_q <= 1'b0;
                            end else begin
                                in_b_left_q <= in_b_left_q - 16'd1;
                                in_b_last_q <= (in_b_left_q == 16'd2);
                                in_g_left_q <= n_kb_m1;
                                in_g_last_q <= (n_kb_m1 == 16'd0);
                            end
                        end else begin
                            in_g_left_q <= in_g_left_q - 16'd1;
                            in_g_last_q <= (in_g_left_q == 16'd1);
                        end
                    end
                    if (tr_out_valid) begin
                        out_cnt_q <= out_cnt_q + 32'd1;
                        if (tr_out_clip) clips_q <= clips_q + 32'd1;
                        if (last_g_q) begin
                            g_left_q <= n_kb_m1;
                            last_g_q <= (n_kb_m1 == 16'd0);
                            g_addr_q <= '0;
                            b_addr_q <= b_addr_q + 3'd1;
                            if (out_b_last_q) begin
                                done_q <= 1'b1;
                                st     <= S_IDLE;
                            end else begin
                                out_b_left_q <= out_b_left_q - 16'd1;
                                out_b_last_q <= (out_b_left_q == 16'd2);
                            end
                        end else begin
                            g_left_q <= g_left_q - 16'd1;
                            last_g_q <= (g_left_q == 16'd1);
                            g_addr_q <= g_addr_q + GADDRW'(1);
                        end
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
