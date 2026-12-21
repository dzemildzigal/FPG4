// collector_pipe64.sv
//
// 64-lane collector and block pipeline for the streaming forward path.
//
// A completed tile arrives as all 64 activated answers in one clock. The module stores the row in one of two
// register banks, splits it into four 16-value blocks, and feeds one block per clock into `enc_block_pipe`.
// Each block's magnitudes are made in parallel (16 mag48 units), its maximum is found by a three-stage
// pipelined comparator tree, and the block encoder produces the scale and sixteen payload codes.
//
// Throughput: one full 64-value row every four clocks (the worst wide layer's tile rate); one encoded block
// per clock. Latency is pipeline depth; output blocks leave in lane order 0..3, block 0 first.
//
// Forward rotation is not in this block. The wide training model uses rot=False; rotation remains in the old
// collector_wide path until the rotated wide path is moved to the same width.
`timescale 1ns/1ps

module collector_pipe64
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT   = SCALE_UE6M2,
    parameter int unsigned LANES = 64,
    parameter int unsigned BLOCK = 16
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    in_valid,
    input  logic signed [ACC_W-1:0] in_data[LANES],
    input  logic signed [8:0]       p_exp,
    input  logic                    up,
    // requantisation applied to the sixteen values of the selected block
    input  logic [1:0]              rq_mode,
    input  logic [ACC_W-1:0]        rq_mask,
    output logic                    out_valid,
    output logic [1:0]              out_block,
    output payload_t                out_p[BLOCK],
    output scale_t                  out_scale,
    output logic                    out_clip,
    output logic [31:0]             overflow
);

    localparam int unsigned NBLK = LANES / BLOCK;

    function automatic logic signed [ACC_W-1:0] rq_apply(
        input logic signed [ACC_W-1:0] v,
        input logic [1:0]              mode,
        input logic [ACC_W-1:0]        mask
    );
        case (mode)
            2'd1:    rq_apply = $signed(v & ~mask);
            2'd2:    rq_apply = $signed({ACC_W{v[ACC_W-1]}});
            default: rq_apply = v;
        endcase
    endfunction

    // ------------------------------------------------------------------ two full-row banks
    logic signed [ACC_W-1:0] row_buf[0:1][LANES];
    logic signed [8:0]       row_pe[0:1];
    logic                    row_up[0:1];
    logic [1:0]              row_rq_mode[0:1];
    logic [ACC_W-1:0]        row_rq_mask[0:1];
    logic [1:0]              full;
    logic                    wr_bank, rd_bank;
    logic [31:0]             ovf_q;

    // scheduler
    logic                    running;
    logic                    cur_bank;
    logic [1:0]              cur_blk;

    // ------------------------------------------------------------------ block pipeline
    logic                    v0;
    logic signed [ACC_W-1:0] s0_val[BLOCK];
    logic [1:0]              s0_blk;
    logic                    s0_last;
    logic signed [8:0]       s0_pe;
    logic                    s0_up;

    logic                    v1;
    logic [ACC_W-1:0]        s1_mag[BLOCK];
    logic                    s1_sgn[BLOCK];
    logic [1:0]              s1_blk;
    logic                    s1_last;
    logic signed [8:0]       s1_pe;
    logic                    s1_up;

    logic                    v2, v3, v4, v5;
    logic [ACC_W-1:0]        s2_mag[BLOCK], s3_mag[BLOCK], s4_mag[BLOCK], s5_mag[BLOCK];
    logic                    s2_sgn[BLOCK], s3_sgn[BLOCK], s4_sgn[BLOCK], s5_sgn[BLOCK];
    logic [1:0]              s2_blk, s3_blk, s4_blk, s5_blk;
    logic                    s2_last, s3_last, s4_last, s5_last;
    logic signed [8:0]       s2_pe, s3_pe, s4_pe, s5_pe;
    logic                    s2_up, s3_up, s4_up, s5_up;
    logic [ACC_W-1:0]        m2_q[8];
    logic [ACC_W-1:0]        m3_q[4];
    logic [ACC_W-1:0]        m4_q[2];
    logic [ACC_W-1:0]        s5_amax;
    logic [ACC_W-1:0]        m2_c[8];
    logic [ACC_W-1:0]        m3_c[4];
    logic [ACC_W-1:0]        m4_c[2];
    logic [ACC_W-1:0]        max_c;

    // magnitude units on the registered block
    logic [ACC_W-1:0] mag_w[BLOCK];
    genvar gi;
    generate
        for (gi = 0; gi < BLOCK; gi++) begin : g_mag
            mag48 u_mag (.v(s0_val[gi]), .mag(mag_w[gi]));
        end
    endgenerate

    // max tree: one comparator level per pipeline stage
    always_comb begin
        for (int i = 0; i < 8; i++) m2_c[i] = (s1_mag[2*i+1] > s1_mag[2*i]) ? s1_mag[2*i+1] : s1_mag[2*i];
        for (int i = 0; i < 4; i++) m3_c[i] = (m2_q[2*i+1] > m2_q[2*i]) ? m2_q[2*i+1] : m2_q[2*i];
        for (int i = 0; i < 2; i++) m4_c[i] = (m3_q[2*i+1] > m3_q[2*i]) ? m3_q[2*i+1] : m3_q[2*i];
        max_c = (m4_q[1] > m4_q[0]) ? m4_q[1] : m4_q[0];
    end

    // feed encoder with s5
    logic                enc_valid;
    logic [1:0]          enc_blk;
    payload_t            enc_p[BLOCK];
    scale_t              enc_scale;
    logic                enc_clip;

    logic signed [ACC_W-1:0] enc_v[BLOCK];
    always_comb for (int i = 0; i < BLOCK; i++) enc_v[i] = signed'(s5_mag[i]);

    enc_block_pipe #(.FMT(FMT), .LANES(BLOCK)) u_enc (
        .clk(clk), .clr(clr), .in_valid(v5), .p_exp(s5_pe), .up(s5_up),
        .v(enc_v), .vs(s5_sgn), .amax(s5_amax),
        .out_valid(enc_valid), .p(enc_p), .scale(enc_scale), .clip(enc_clip));

    // block metadata must arrive with the encoded block. The encoder is eight pipeline clocks from input to output.
    localparam int unsigned ENC_LAT = 9;
    logic [1:0] blk_d[0:ENC_LAT-1];
    logic       last_d[0:ENC_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int d = 0; d < ENC_LAT; d++) begin
                blk_d[d] <= '0;
                last_d[d] <= 1'b0;
            end
        end else begin
            blk_d[0] <= s5_blk;
            last_d[0] <= s5_last;
            for (int d = 1; d < ENC_LAT; d++) begin
                blk_d[d] <= blk_d[d-1];
                last_d[d] <= last_d[d-1];
            end
        end
    end

    assign out_valid = enc_valid;
    assign out_block = blk_d[ENC_LAT-1];
    assign out_scale = enc_scale;
    assign out_clip  = enc_clip;
    always_comb for (int i = 0; i < BLOCK; i++) out_p[i] = enc_p[i];
    assign overflow  = ovf_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            full     <= 2'b00;
            wr_bank  <= 1'b0;
            rd_bank  <= 1'b0;
            running  <= 1'b0;
            cur_bank <= 1'b0;
            cur_blk  <= 2'd0;
            v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
            ovf_q <= 32'd0;
            s0_blk <= '0; s0_last <= 1'b0; s0_pe <= '0; s0_up <= 1'b0;
            s1_blk <= '0; s1_last <= 1'b0; s1_pe <= '0; s1_up <= 1'b0;
            s2_blk <= '0; s2_last <= 1'b0; s2_pe <= '0; s2_up <= 1'b0;
            s3_blk <= '0; s3_last <= 1'b0; s3_pe <= '0; s3_up <= 1'b0;
            s4_blk <= '0; s4_last <= 1'b0; s4_pe <= '0; s4_up <= 1'b0;
            s5_blk <= '0; s5_last <= 1'b0; s5_pe <= '0; s5_up <= 1'b0;
            for (int i = 0; i < BLOCK; i++) begin
                s0_val[i] <= '0; s1_mag[i] <= '0; s1_sgn[i] <= 1'b0;
                s2_mag[i] <= '0; s3_mag[i] <= '0; s4_mag[i] <= '0; s5_mag[i] <= '0;
                s2_sgn[i] <= 1'b0; s3_sgn[i] <= 1'b0; s4_sgn[i] <= 1'b0; s5_sgn[i] <= 1'b0;
            end
            for (int i = 0; i < 8; i++) m2_q[i] <= '0;
            for (int i = 0; i < 4; i++) m3_q[i] <= '0;
            for (int i = 0; i < 2; i++) m4_q[i] <= '0;
            s5_amax <= '0;
            for (int b = 0; b < 2; b++) begin
                row_pe[b] <= '0; row_up[b] <= 1'b0;
                row_rq_mode[b] <= 2'd0;
                row_rq_mask[b] <= '0;
                for (int k = 0; k < LANES; k++) row_buf[b][k] <= '0;
            end
        end else begin
            // ---------------------------------------------------------------- input row capture
            if (in_valid) begin
                if (!full[wr_bank]) begin
                    for (int k = 0; k < LANES; k++) row_buf[wr_bank][k] <= in_data[k];
                    row_pe[wr_bank] <= p_exp;
                    row_up[wr_bank] <= up;
                    row_rq_mode[wr_bank] <= rq_mode;
                    row_rq_mask[wr_bank] <= rq_mask;
                    full[wr_bank] <= 1'b1;
                    wr_bank <= ~wr_bank;
                end else begin
                    ovf_q <= ovf_q + 32'd1;
                end
            end

            // ---------------------------------------------------------------- scheduler: one block per clock, no gap
            if (!running) begin
                if (full[rd_bank]) begin
                    // Feed block zero on this clock and start the walk. A separate start state cost one clock per
                    // row and made the loop slower than the four-clock tile cadence.
                    v0 <= 1'b1;
                    s0_blk  <= 2'd0;
                    s0_last <= (NBLK == 1);
                    s0_pe   <= row_pe[rd_bank];
                    s0_up   <= row_up[rd_bank];
                    for (int i = 0; i < BLOCK; i++)
                        s0_val[i] <= rq_apply(row_buf[rd_bank][i], row_rq_mode[rd_bank], row_rq_mask[rd_bank]);
                    if (NBLK == 1) begin
                        full[rd_bank] <= 1'b0;
                        rd_bank <= ~rd_bank;
                        cur_blk <= 2'd0;
                    end else begin
                        running  <= 1'b1;
                        cur_bank <= rd_bank;
                        cur_blk  <= 2'd1;
                    end
                end else begin
                    v0 <= 1'b0;
                end
            end else begin
                v0 <= 1'b1;
                s0_blk  <= cur_blk;
                s0_last <= (cur_blk == 2'(NBLK - 1));
                s0_pe   <= row_pe[cur_bank];
                s0_up   <= row_up[cur_bank];
                for (int i = 0; i < BLOCK; i++)
                    s0_val[i] <= rq_apply(row_buf[cur_bank][int'(cur_blk) * BLOCK + i],
                                          row_rq_mode[cur_bank], row_rq_mask[cur_bank]);
                if (cur_blk == 2'(NBLK - 1)) begin
                    full[cur_bank] <= 1'b0;
                    rd_bank <= ~rd_bank;
                    running <= 1'b0;
                    cur_blk <= 2'd0;
                end else begin
                    cur_blk <= cur_blk + 2'd1;
                end
            end

            // ---------------------------------------------------------------- pipeline stage 1: magnitudes/signs
            v1 <= v0;
            if (v0) begin
                s1_blk <= s0_blk; s1_last <= s0_last; s1_pe <= s0_pe; s1_up <= s0_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s1_mag[i] <= mag_w[i];
                    s1_sgn[i] <= s0_val[i][ACC_W-1];
                end
            end

            // ---------------------------------------------------------------- stage 2: pair maxima
            v2 <= v1;
            if (v1) begin
                s2_blk <= s1_blk; s2_last <= s1_last; s2_pe <= s1_pe; s2_up <= s1_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s2_mag[i] <= s1_mag[i]; s2_sgn[i] <= s1_sgn[i];
                end
                for (int i = 0; i < 8; i++) m2_q[i] <= m2_c[i];
            end

            // ---------------------------------------------------------------- stage 3: quad maxima
            v3 <= v2;
            if (v2) begin
                s3_blk <= s2_blk; s3_last <= s2_last; s3_pe <= s2_pe; s3_up <= s2_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s3_mag[i] <= s2_mag[i]; s3_sgn[i] <= s2_sgn[i];
                end
                for (int i = 0; i < 4; i++) m3_q[i] <= m3_c[i];
            end

            // ---------------------------------------------------------------- stage 4: half maxima
            v4 <= v3;
            if (v3) begin
                s4_blk <= s3_blk; s4_last <= s3_last; s4_pe <= s3_pe; s4_up <= s3_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s4_mag[i] <= s3_mag[i]; s4_sgn[i] <= s3_sgn[i];
                end
                for (int i = 0; i < 2; i++) m4_q[i] <= m4_c[i];
            end

            // ---------------------------------------------------------------- stage 5: final amax and encoder feed
            v5 <= v4;
            if (v4) begin
                s5_blk <= s4_blk; s5_last <= s4_last; s5_pe <= s4_pe; s5_up <= s4_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s5_mag[i] <= s4_mag[i]; s5_sgn[i] <= s4_sgn[i];
                end
                s5_amax <= max_c;
            end
        end
    end

endmodule
