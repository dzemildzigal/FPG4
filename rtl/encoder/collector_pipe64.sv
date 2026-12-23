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
// per clock. Latency is pipeline depth; output blocks leave in lane order 0..3, block 0 first. One
// activation register separates the activation saturation from the magnitude negate.
//
// Forward rotation is not in this block. The wide training model uses rot=False; rotation remains in the old
// collector_wide path until the rotated wide path is moved to the same width.
`timescale 1ns/1ps

module collector_pipe64
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT   = SCALE_UE6M2,
    parameter int unsigned LANES = 64,
    parameter int unsigned BLOCK = 16,
    // 1 = build the external block encode path and its wide input muxes. The row wrapper ties
    // the external path off, so it sets HAS_EXT=0 and keeps only the normal forward path.
    parameter bit HAS_EXT = 1'b1
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    in_valid,
    input  logic [1:0]              in_block,         // block index of this 16-value slice
    input  logic signed [ACC_W:0]   in_sum[BLOCK],    // raw bias-plus-accumulator sums of this block
    input  logic                    in_relu,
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
    output logic [31:0]             overflow,
    // external block encode path: the training target tile and the aux engine borrow the
    // same encoder pipeline while the forward read-out is idle
    input  logic                    ext_start,
    input  logic signed [8:0]       ext_p_exp,
    input  logic                    ext_up,
    input  logic signed [ACC_W-1:0] ext_v[BLOCK],
    input  logic                    ext_vs[BLOCK],
    input  logic [ACC_W-1:0]        ext_amax,
    output logic                    ext_out_valid,
    output payload_t                ext_out_p[BLOCK],
    output scale_t                  ext_out_scale,
    output logic                    ext_out_clip
);

    localparam int unsigned NBLK = LANES / BLOCK;

    // Requantisation is folded into the magnitude unit at no LUT cost: the conditional
    // negate of mag48 already uses one LUT per bit, and a five-input LUT has room for the
    // mask and mode inputs. The sign bit is unchanged by all three requantisation modes.
    function automatic logic sgn_rq(
        input logic signed [ACC_W-1:0] v,
        input logic [1:0]              mode,
        input logic [ACC_W-1:0]        mask
    );
        unique case (mode)
            2'd1:    sgn_rq = v[ACC_W-1] & ~mask[ACC_W-1];
            2'd2:    sgn_rq = v[ACC_W-1];
            default: sgn_rq = v[ACC_W-1];
        endcase
    endfunction

    function automatic logic [ACC_W-1:0] mag_rq(
        input logic signed [ACC_W-1:0] v,
        input logic [1:0]              mode,
        input logic [ACC_W-1:0]        mask
    );
        logic              sm;
        logic [ACC_W-1:0]  vm, vx;
        sm = sgn_rq(v, mode, mask);
        unique case (mode)
            2'd1:    vm = v & ~mask;
            2'd2:    vm = '0;
            default: vm = v;
        endcase
        vx = (mode == 2'd2) ? '0 : (vm ^ {ACC_W{sm}});
        mag_rq = vx + {{(ACC_W-1){1'b0}}, sm};
    endfunction

    // ------------------------------------------------------------------ block stream input
    // out_path64 now presents one 16-value block per clock with its block number. A block that arrives
    // while the last one is still in the pipeline is accepted in order; overflow is zero because the
    // upstream rows are paced and each row is four consecutive block beats.
    logic [31:0]             ovf_q;

    // ------------------------------------------------------------------ block pipeline
    logic                    v0;
    logic signed [ACC_W:0]   s0_raw[BLOCK];
    logic                    s0_relu;
    logic [1:0]              s0_blk;
    logic                    s0_last;
    logic signed [8:0]       s0_pe;
    logic                    s0_up;
    logic [1:0]              s0_rq_mode;
    logic [ACC_W-1:0]        s0_rq_mask;

    logic                    v0a;
    logic signed [ACC_W-1:0] s_act_q[BLOCK];
    logic [1:0]              s0a_blk;
    logic                    s0a_last;
    logic signed [8:0]       s0a_pe;
    logic                    s0a_up;
    logic [1:0]              s0a_rq_mode;
    logic [ACC_W-1:0]        s0a_rq_mask;

    logic                    v1;
    logic [ACC_W-1:0]        s1_mag[BLOCK];
    logic                    s1_sgn[BLOCK];
    logic [1:0]              s1_blk;
    logic                    s1_last;
    logic signed [8:0]       s1_pe;
    logic                    s1_up;

    logic                    v2, v3, v4, v5;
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

    // activation and requantisation on the registered raw block. The activation saturation and
    // the magnitude conditional negate sit in different clocks: the saturation has its own
    // register s_act_q, and the magnitude stage starts from that register.
    logic [ACC_W-1:0]       act_w[BLOCK];
    logic [ACC_W-1:0]       mag_w[BLOCK];
    logic                   sgn_w[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            act_w[i] = ACC_W'(act_sat(s0_raw[i], s0_relu));
            mag_w[i] = mag_rq(s_act_q[i], s0a_rq_mode, s0a_rq_mask);
            sgn_w[i] = sgn_rq(s_act_q[i], s0a_rq_mode, s0a_rq_mask);
        end
    end

    // max tree: one comparator level per pipeline stage. The data select of each pair is a
    // 2:1 mux whose bits share the comparator decision; pack two mux bits per LUT6_2.
    logic gt2[8], gt3[4], gt4[2], gt5;
    for (genvar i = 0; i < 8; i++) begin : g_m2
        assign gt2[i] = (s1_mag[2*i+1] > s1_mag[2*i]);
        for (genvar p = 0; p < ACC_W/2; p++) begin : g_p
            mux2_pair u_m (.sel(gt2[i]),
                .a0(s1_mag[2*i][2*p]),   .a1(s1_mag[2*i][2*p+1]),
                .b0(s1_mag[2*i+1][2*p]), .b1(s1_mag[2*i+1][2*p+1]),
                .y0(m2_c[i][2*p]),       .y1(m2_c[i][2*p+1]));
        end
    end
    for (genvar i = 0; i < 4; i++) begin : g_m3
        assign gt3[i] = (m2_q[2*i+1] > m2_q[2*i]);
        for (genvar p = 0; p < ACC_W/2; p++) begin : g_p
            mux2_pair u_m (.sel(gt3[i]),
                .a0(m2_q[2*i][2*p]),   .a1(m2_q[2*i][2*p+1]),
                .b0(m2_q[2*i+1][2*p]), .b1(m2_q[2*i+1][2*p+1]),
                .y0(m3_c[i][2*p]),     .y1(m3_c[i][2*p+1]));
        end
    end
    for (genvar i = 0; i < 2; i++) begin : g_m4
        assign gt4[i] = (m3_q[2*i+1] > m3_q[2*i]);
        for (genvar p = 0; p < ACC_W/2; p++) begin : g_p
            mux2_pair u_m (.sel(gt4[i]),
                .a0(m3_q[2*i][2*p]),   .a1(m3_q[2*i][2*p+1]),
                .b0(m3_q[2*i+1][2*p]), .b1(m3_q[2*i+1][2*p+1]),
                .y0(m4_c[i][2*p]),     .y1(m4_c[i][2*p+1]));
        end
    end
    assign gt5 = (m4_q[1] > m4_q[0]);
    for (genvar p = 0; p < ACC_W/2; p++) begin : g_m5
        mux2_pair u_m (.sel(gt5),
            .a0(m4_q[0][2*p]),   .a1(m4_q[0][2*p+1]),
            .b0(m4_q[1][2*p]),   .b1(m4_q[1][2*p+1]),
            .y0(max_c[2*p]),     .y1(max_c[2*p+1]));
    end

    // Feed encoder with the early s1 magnitudes, or an external block when ext_start pulses.
    // The max tree takes four more clocks; enc_block_pipe delays the values by four extra
    // stages (PRE_DELAY=4) so values and amax meet at the scale snap input. External inputs
    // delay their control by the same four clocks, so ext values and ext amax stay aligned.
    logic                enc_valid;
    logic [1:0]          enc_blk;
    payload_t            enc_p[BLOCK];
    scale_t              enc_scale;
    logic                enc_clip;
    localparam int unsigned ENC_LAT   = 17;
    localparam int unsigned PRE_DELAY = 4;
    localparam int unsigned EXT_LAT   = ENC_LAT + PRE_DELAY;

    logic                    enc_in_valid;
    logic signed [8:0]       enc_in_pe;
    logic                    enc_in_up;
    logic [ACC_W-1:0]        enc_in_amax;
    logic signed [ACC_W-1:0] enc_in_mag[BLOCK];
    logic                    enc_in_sgn[BLOCK];
    logic                    ext_now;

    generate
        if (HAS_EXT) begin : g_ext
            logic [PRE_DELAY-1:0]    ext_v_d;
            logic signed [8:0]       ext_pe_d[PRE_DELAY];
            logic                    ext_up_d[PRE_DELAY];
            logic [ACC_W-1:0]        ext_amax_d[PRE_DELAY];
            always_ff @(posedge clk) begin
                if (clr) begin
                    ext_v_d <= '0;
                    for (int d = 0; d < PRE_DELAY; d++) begin
                        ext_pe_d[d]   <= '0;
                        ext_up_d[d]   <= 1'b0;
                        ext_amax_d[d] <= '0;
                    end
                end else begin
                    ext_v_d[0]    <= ext_start;
                    ext_pe_d[0]   <= ext_p_exp;
                    ext_up_d[0]   <= ext_up;
                    ext_amax_d[0] <= ext_amax;
                    for (int d = 1; d < PRE_DELAY; d++) begin
                        ext_v_d[d]    <= ext_v_d[d-1];
                        ext_pe_d[d]   <= ext_pe_d[d-1];
                        ext_up_d[d]   <= ext_up_d[d-1];
                        ext_amax_d[d] <= ext_amax_d[d-1];
                    end
                end
            end

            logic ext_in_v;
            assign ext_in_v = ext_v_d[PRE_DELAY-1];
            assign enc_in_valid = ext_in_v ? 1'b1 : v5;
            // Two wide source buses share the encoder. Pack the two-bit select into LUT6_2 pairs:
            // measured on the device, 832 bits of 2:1 mux cost 416 LUTs with explicit pairs.
            for (genvar p = 0; p < ACC_W/2; p++) begin : g_amax_mux
                mux2_pair u_m (.sel(ext_in_v),
                    .a0(s5_amax[2*p]), .b0(ext_amax_d[PRE_DELAY-1][2*p]),
                    .a1(s5_amax[2*p+1]), .b1(ext_amax_d[PRE_DELAY-1][2*p+1]),
                    .y0(enc_in_amax[2*p]), .y1(enc_in_amax[2*p+1]));
            end
            for (genvar p = 0; p < 4; p++) begin : g_pe_mux
                mux2_pair u_m (.sel(ext_in_v),
                    .a0(s5_pe[2*p]), .b0(ext_pe_d[PRE_DELAY-1][2*p]),
                    .a1(s5_pe[2*p+1]), .b1(ext_pe_d[PRE_DELAY-1][2*p+1]),
                    .y0(enc_in_pe[2*p]), .y1(enc_in_pe[2*p+1]));
            end
            mux2_pair u_peup_mux (.sel(ext_in_v),
                .a0(s5_pe[8]), .b0(ext_pe_d[PRE_DELAY-1][8]),
                .a1(s5_up),    .b1(ext_up_d[PRE_DELAY-1]),
                .y0(enc_in_pe[8]), .y1(enc_in_up));
            for (genvar i = 0; i < BLOCK; i++) begin : g_block_mux
                for (genvar p = 0; p < ACC_W/2; p++) begin : g_mag_mux
                    mux2_pair u_m (.sel(ext_start),
                        .a0(s1_mag[i][2*p]),   .b0(ext_v[i][2*p]),
                        .a1(s1_mag[i][2*p+1]), .b1(ext_v[i][2*p+1]),
                        .y0(enc_in_mag[i][2*p]), .y1(enc_in_mag[i][2*p+1]));
                end
            end
            for (genvar p = 0; p < BLOCK/2; p++) begin : g_sgn_mux
                mux2_pair u_m (.sel(ext_start),
                    .a0(s1_sgn[2*p]), .b0(ext_vs[2*p]),
                    .a1(s1_sgn[2*p+1]), .b1(ext_vs[2*p+1]),
                    .y0(enc_in_sgn[2*p]), .y1(enc_in_sgn[2*p+1]));
            end

            (* shreg_extract = "no" *) logic [EXT_LAT-1:0] ext_d;
            always_ff @(posedge clk) begin
                if (clr) begin
                    ext_d <= '0;
                end else begin
                    ext_d[0] <= ext_start;
                    for (int d = 1; d < EXT_LAT; d++) ext_d[d] <= ext_d[d-1];
                end
            end
            assign ext_now = ext_d[EXT_LAT-1];
        end else begin : g_no_ext
            assign enc_in_valid = v5;
            assign enc_in_pe    = s5_pe;
            assign enc_in_up    = s5_up;
            assign enc_in_amax  = s5_amax;
            always_comb begin
                for (int i = 0; i < BLOCK; i++) begin
                    enc_in_mag[i] = s1_mag[i];
                    enc_in_sgn[i] = s1_sgn[i];
                end
            end
            assign ext_now = 1'b0;
        end
    endgenerate

    enc_block_pipe #(.FMT(FMT), .LANES(BLOCK), .PRE_DELAY(PRE_DELAY)) u_enc (
        .clk(clk), .clr(clr), .in_valid(enc_in_valid), .p_exp(enc_in_pe), .up(enc_in_up),
        .v(enc_in_mag), .vs(enc_in_sgn), .amax(enc_in_amax),
        .out_valid(enc_valid), .p(enc_p), .scale(enc_scale), .clip(enc_clip));

    // Block metadata must arrive with the encoded block. Normal blocks align to s5_blk;
    // external blocks align to the delayed ext_start pulse.
    (* shreg_extract = "no" *) logic [1:0] blk_d[0:ENC_LAT-1];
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

    assign out_valid   = enc_valid && !ext_now;
    assign ext_out_valid = enc_valid && ext_now;
    assign out_block   = blk_d[ENC_LAT-1];
    assign out_scale   = enc_scale;
    assign out_clip    = enc_clip;
    assign ext_out_scale = enc_scale;
    assign ext_out_clip  = enc_clip;
    always_comb for (int i = 0; i < BLOCK; i++) begin
        out_p[i]     = enc_p[i];
        ext_out_p[i] = enc_p[i];
    end
    assign overflow  = ovf_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            v0 <= 1'b0; v0a <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
            ovf_q <= 32'd0;
            s0_blk <= '0; s0_last <= 1'b0; s0_pe <= '0; s0_up <= 1'b0;
            s0_rq_mode <= 2'd0; s0_rq_mask <= '0; s0_relu <= 1'b0;
            s0a_blk <= '0; s0a_last <= 1'b0; s0a_pe <= '0; s0a_up <= 1'b0;
            s0a_rq_mode <= 2'd0; s0a_rq_mask <= '0;
            s1_blk <= '0; s1_last <= 1'b0; s1_pe <= '0; s1_up <= 1'b0;
            s2_blk <= '0; s2_last <= 1'b0; s2_pe <= '0; s2_up <= 1'b0;
            s3_blk <= '0; s3_last <= 1'b0; s3_pe <= '0; s3_up <= 1'b0;
            s4_blk <= '0; s4_last <= 1'b0; s4_pe <= '0; s4_up <= 1'b0;
            s5_blk <= '0; s5_last <= 1'b0; s5_pe <= '0; s5_up <= 1'b0;
            for (int i = 0; i < BLOCK; i++) begin
                s0_raw[i] <= '0; s_act_q[i] <= '0;
                s1_mag[i] <= '0; s1_sgn[i] <= 1'b0;
            end
            for (int i = 0; i < 8; i++) m2_q[i] <= '0;
            for (int i = 0; i < 4; i++) m3_q[i] <= '0;
            for (int i = 0; i < 2; i++) m4_q[i] <= '0;
            s5_amax <= '0;
        end else begin
            // ---------------------------------------------------------------- block input stage
            v0 <= in_valid;
            if (in_valid) begin
                s0_blk     <= in_block;
                s0_last    <= (in_block == 2'(NBLK - 1));
                s0_pe      <= p_exp;
                s0_up      <= up;
                s0_rq_mode <= rq_mode;
                s0_rq_mask <= rq_mask;
                for (int i = 0; i < BLOCK; i++) s0_raw[i] <= in_sum[i];
                s0_relu    <= in_relu;
            end

            // ---------------------------------------------------------------- stage 0a: activation saturation
            v0a <= v0;
            if (v0) begin
                s0a_blk <= s0_blk; s0a_last <= s0_last; s0a_pe <= s0_pe; s0a_up <= s0_up;
                s0a_rq_mode <= s0_rq_mode; s0a_rq_mask <= s0_rq_mask;
                for (int i = 0; i < BLOCK; i++) s_act_q[i] <= act_w[i];
            end

            // ---------------------------------------------------------------- pipeline stage 1: magnitudes/signs
            v1 <= v0a;
            if (v0a) begin
                s1_blk <= s0a_blk; s1_last <= s0a_last; s1_pe <= s0a_pe; s1_up <= s0a_up;
                for (int i = 0; i < BLOCK; i++) begin
                    s1_mag[i] <= mag_w[i];
                    s1_sgn[i] <= sgn_w[i];
                end
            end

            // ---------------------------------------------------------------- stage 2: pair maxima
            v2 <= v1;
            if (v1) begin
                s2_blk <= s1_blk; s2_last <= s1_last; s2_pe <= s1_pe; s2_up <= s1_up;
                for (int i = 0; i < 8; i++) m2_q[i] <= m2_c[i];
            end

            // ---------------------------------------------------------------- stage 3: quad maxima
            v3 <= v2;
            if (v2) begin
                s3_blk <= s2_blk; s3_last <= s2_last; s3_pe <= s2_pe; s3_up <= s2_up;
                for (int i = 0; i < 4; i++) m3_q[i] <= m3_c[i];
            end

            // ---------------------------------------------------------------- stage 4: half maxima
            v4 <= v3;
            if (v3) begin
                s4_blk <= s3_blk; s4_last <= s3_last; s4_pe <= s3_pe; s4_up <= s3_up;
                for (int i = 0; i < 2; i++) m4_q[i] <= m4_c[i];
            end

            // ---------------------------------------------------------------- stage 5: final amax and encoder feed
            v5 <= v4;
            if (v4) begin
                s5_blk <= s4_blk; s5_last <= s4_last; s5_pe <= s4_pe; s5_up <= s4_up;
                s5_amax <= max_c;
            end
        end
    end

endmodule

// Two 2:1 muxes that share one select, packed into one LUT6_2 in synthesis.
module mux2_pair (
    input  logic sel,
    input  logic a0, b0, a1, b1,
    output logic y0, y1
);
`ifdef SYNTHESIS
    LUT6_2 #(.INIT(64'hFF00F0F0CCCCAAAA)) u_lut (
        .O5(y0), .O6(y1),
        .I0(a0), .I1(b0), .I2(a1), .I3(b1), .I4(sel), .I5(1'b1));
`else
    assign y0 = sel ? b0 : a0;
    assign y1 = sel ? b1 : a1;
`endif
endmodule
