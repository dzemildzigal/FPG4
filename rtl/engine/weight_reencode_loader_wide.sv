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
// For LANES >= 16 the sixteen records of one tile map to sixteen different lanes, so one tile writes
// all sixteen lanes in parallel on the output clock.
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

    localparam int unsigned LSH = (LANES <= 1) ? 1 : $clog2(LANES);

    typedef enum logic {S_IDLE, S_RUN} state_e;
    state_e st;

    logic signed [8:0] p_q;
    logic              up_q, tr_q;
    logic [15:0]       n_ob_q, n_kb_q;
    logic [31:0]       total_q;
    logic [31:0]       in_cnt_q, out_cnt_q;
    logic [15:0]       b_out_q, g_out_q;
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
    assign tr_in_valid = (st == S_RUN) && in_valid && (in_cnt_q < total_q);
    assign in_ready    = (st == S_RUN) && tr_in_ready && (in_cnt_q < total_q);

    // Route all sixteen output records in parallel. For LANES >= 16 every record maps to a
    // distinct lane. For smaller LANES the last matching record wins on the shared lane.
    always_comb begin
        for (int l = 0; l < int'(LANES); l++) begin
            wr_en[l]   = 1'b0;
            wr_addr[l] = '0;
            wr_data[l] = 72'd0;
        end
        if ((st == S_RUN) && tr_out_valid) begin
            for (int r = 0; r < 16; r++) begin
                int unsigned f_idx, lane_c, sg_c;
                logic [AW-1:0] addr_c;
                f_idx  = (int'(g_out_q) << 4) + r;
                lane_c = f_idx & (LANES - 1);
                sg_c   = f_idx >> LSH;
                addr_c = AW'(((sg_c & 16'h000f) << 3) | (int'(b_out_q) & 16'h0007));
                wr_en[lane_c]   = 1'b1;
                wr_addr[lane_c] = addr_c;
                wr_data[lane_c] = {tr_out_scale, tr_out_payload[r*64 +: 64]};
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st        <= S_IDLE;
            p_q       <= '0;
            up_q      <= 1'b0;
            tr_q      <= 1'b0;
            n_ob_q    <= 16'd0;
            n_kb_q    <= 16'd0;
            total_q   <= 32'd0;
            in_cnt_q  <= 32'd0;
            out_cnt_q <= 32'd0;
            b_out_q   <= 16'd0;
            g_out_q   <= 16'd0;
            clips_q   <= 32'd0;
            done_q    <= 1'b0;
        end else begin
            done_q <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        p_q       <= p_exp;
                        up_q      <= up;
                        tr_q      <= transpose;
                        n_ob_q    <= n_out_blocks;
                        n_kb_q    <= n_kb;
                        total_q   <= 32'(n_out_blocks) * 32'(n_kb);
                        in_cnt_q  <= 32'd0;
                        out_cnt_q <= 32'd0;
                        b_out_q   <= 16'd0;
                        g_out_q   <= 16'd0;
                        clips_q   <= 32'd0;
                        if ((n_out_blocks == 16'd0) || (n_kb == 16'd0)) begin
                            done_q <= 1'b1;
                        end else begin
                            st <= S_RUN;
                        end
                    end
                end
                S_RUN: begin
                    if (tr_in_valid && tr_in_ready)
                        in_cnt_q <= in_cnt_q + 32'd1;
                    if (tr_out_valid) begin
                        out_cnt_q <= out_cnt_q + 32'd1;
                        if (tr_out_clip) clips_q <= clips_q + 32'd1;
                        if (g_out_q + 16'd1 >= n_kb_q) begin
                            g_out_q <= 16'd0;
                            b_out_q <= b_out_q + 16'd1;
                        end else begin
                            g_out_q <= g_out_q + 16'd1;
                        end
                        if (out_cnt_q + 32'd1 >= total_q) begin
                            done_q <= 1'b1;
                            st     <= S_IDLE;
                        end
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
