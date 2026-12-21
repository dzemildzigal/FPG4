// enc_block_pipe.sv
//
// ONE BLOCK PER CLOCK: the streaming encoder for the 64-lane read-out.
//
// The old `enc_block` walks one block in twenty-one clocks because it holds one block and uses one or two
// payload quantisers over several clocks. The 64-lane read-out produces four blocks when a 64-output tile
// finishes (the worst wide layer takes four clocks per tile), so the streaming path needs a block every clock.
//
// This block is a pure feed-forward pipeline:
//   stage A  scale_snap, three clocks (it already accepts one block every clock)
//   stage B  quant_shift registered once, alongside the sixteen magnitudes and signs
//   stage C  sixteen payload_quant units in parallel, four clocks
//
// The inputs and outputs are the same contract as `enc_block` for STOCH=0: the caller already supplies
// amax (the maximum magnitude of the block). There is no backpressure: `in_valid` may be high every clock.
// The output order is the input order. Latency is nine clocks; throughput is one block per clock.
`timescale 1ns/1ps

module enc_block_pipe
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT   = SCALE_UE6M2,
    parameter int unsigned LANES = BLOCK
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    in_valid,
    input  logic signed [8:0]       p_exp,
    input  logic                    up,
    input  logic signed [ACC_W-1:0] v[LANES],    // magnitudes
    input  logic                    vs[LANES],   // signs
    input  logic [ACC_W-1:0]        amax,        // largest magnitude of this block
    output logic                    out_valid,
    output payload_t                p[LANES],
    output scale_t                  scale,
    output logic                    clip
);

    // ------------------------------------------------------------------ stage A: scale snap and delay the block
    localparam int unsigned SNAP_LAT = 3;
    scale_t              snap_code;
    logic                snap_valid;

    scale_snap #(.FMT(FMT)) u_snap (
        .clk(clk), .in_valid(in_valid), .p_exp(p_exp), .amax(amax), .up(up),
        .code(snap_code), .out_valid(snap_valid));

    logic signed [ACC_W-1:0] v_snap   [0:SNAP_LAT-1][LANES];
    logic                    vs_snap  [0:SNAP_LAT-1][LANES];
    logic signed [8:0]       pe_snap  [0:SNAP_LAT-1];
    logic                    up_snap  [0:SNAP_LAT-1];
    logic                    vv_snap  [0:SNAP_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int d = 0; d < SNAP_LAT; d++) begin
                pe_snap[d] <= '0;
                up_snap[d] <= 1'b0;
                vv_snap[d] <= 1'b0;
                for (int k = 0; k < LANES; k++) begin
                    v_snap[d][k]  <= '0;
                    vs_snap[d][k] <= 1'b0;
                end
            end
        end else begin
            for (int k = 0; k < LANES; k++) begin
                v_snap[0][k]  <= v[k];
                vs_snap[0][k] <= vs[k];
            end
            pe_snap[0] <= p_exp;
            up_snap[0] <= up;
            vv_snap[0] <= in_valid;
            for (int d = 1; d < SNAP_LAT; d++) begin
                for (int k = 0; k < LANES; k++) begin
                    v_snap[d][k]  <= v_snap[d-1][k];
                    vs_snap[d][k] <= vs_snap[d-1][k];
                end
                pe_snap[d] <= pe_snap[d-1];
                up_snap[d] <= up_snap[d-1];
                vv_snap[d] <= vv_snap[d-1];
            end
        end
    end

    // ------------------------------------------------------------------ stage B: scale register, then shared shift
    // Two clocks, not one. `scale_snap` presents its code combinationally after its last register, so feeding
    // that code through `quant_shift` into `sft_q` in the same clock put the whole scale ladder plus the shift
    // adder on one path (measured 10.323 ns at the 8 ns gate). Register the code first, then compute the shift.
    logic                    valid_s1;
    scale_t                  scale_s1;
    logic signed [8:0]       pe_s1;
    logic signed [ACC_W-1:0] v_s1[LANES];
    logic                    vs_s1[LANES];

    logic signed [6:0]       sft_c;
    quant_shift #(.FMT(FMT)) u_qsh (
        .p_exp(pe_s1), .code(scale_s1), .sft(sft_c));

    logic                    valid_q;
    logic signed [6:0]       sft_q;
    scale_t                  scale_q;
    logic signed [ACC_W-1:0] v_q[LANES];
    logic                    vs_q[LANES];

    always_ff @(posedge clk) begin
        if (clr) begin
            valid_s1 <= 1'b0;
            scale_s1 <= '0;
            pe_s1    <= '0;
            valid_q  <= 1'b0;
            sft_q    <= '0;
            scale_q  <= '0;
            for (int k = 0; k < LANES; k++) begin
                v_s1[k] <= '0; vs_s1[k] <= 1'b0;
                v_q[k]  <= '0; vs_q[k] <= 1'b0;
            end
        end else begin
            valid_s1 <= snap_valid;
            if (snap_valid) begin
                scale_s1 <= snap_code;
                pe_s1    <= pe_snap[SNAP_LAT-1];
                for (int k = 0; k < LANES; k++) begin
                    v_s1[k]  <= v_snap[SNAP_LAT-1][k];
                    vs_s1[k] <= vs_snap[SNAP_LAT-1][k];
                end
            end

            valid_q <= valid_s1;
            if (valid_s1) begin
                sft_q   <= sft_c;
                scale_q <= scale_s1;
                for (int k = 0; k < LANES; k++) begin
                    v_q[k]  <= v_s1[k];
                    vs_q[k] <= vs_s1[k];
                end
            end
        end
    end

    // ------------------------------------------------------------------ shared thresholds for sixteen quantisers
    // All sixteen quantisers use the same block scale, so the eight threshold values are identical. Compute
    // and register them once here, aligned with the quantiser stage-1 register.
    localparam int unsigned WW = (FMT == SCALE_UE6M2) ? 8 : 9;
    logic [3:0] thr_n;
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: thr_n = 4'd4 + {2'b00, scale_q[1:0]};
            SCALE_UE5M3: thr_n = 4'd8 + {1'b0, scale_q[2:0]};
        endcase
    end
    logic [WW-1:0] tb1, tb3, tb5, tb7, tb10, tb14, tb20, tb24;
    assign tb1  = WW'(thr_n);
    assign tb3  = (WW'(thr_n) << 1) + WW'(thr_n);
    assign tb5  = (WW'(thr_n) << 2) + WW'(thr_n);
    assign tb7  = (WW'(thr_n) << 3) - WW'(thr_n);
    assign tb10 = (WW'(thr_n) << 3) + (WW'(thr_n) << 1);
    assign tb14 = (WW'(thr_n) << 4) - (WW'(thr_n) << 1);
    assign tb20 = (WW'(thr_n) << 4) + (WW'(thr_n) << 2);
    assign tb24 = (WW'(thr_n) << 4) + (WW'(thr_n) << 3);
    logic [8*WW-1:0] thr_q;
    always_ff @(posedge clk) begin
        if (clr) thr_q <= '0;
        else if (valid_q) thr_q <= {tb24, tb20, tb14, tb10, tb7, tb5, tb3, tb1};
    end

    // The shift controls are the same for all sixteen quantisers. Decode them once here and
    // pass them to the quantisers; each norm_window then skips its own shift-control decode.
    logic       nw_left;
    logic [5:0] nw_d, nw_dl;
    logic       nw_big;
    assign nw_left = sft_q[6];
    assign nw_d    = nw_left ? 6'd0 : sft_q[5:0];
    assign nw_dl   = 6'(-sft_q);
    assign nw_big  = |nw_dl[5:4];

    // ------------------------------------------------------------------ stage C: sixteen quantisers, one clock per block
    payload_t pq[LANES];
    logic     pclip[LANES], pnan[LANES], pq_valid[LANES];

    genvar q;
    generate
        for (q = 0; q < LANES; q++) begin : g_quant
            payload_quant #(.FMT(FMT), .STOCH(1'b0), .SHARE_THR(1'b1), .PRE_CTL(1'b1)) u_quant (
                .clk(clk), .in_valid(valid_q), .en_sr(1'b0), .sft(sft_q),
                .nw_left(nw_left), .nw_d(nw_d), .nw_dl(nw_dl), .nw_big(nw_big),
                .mag(ACC_W'(v_q[q])), .sign(vs_q[q]), .code(scale_q), .thr_pack(thr_q), .draw(16'd0),
                .p(pq[q]), .clip(pclip[q]), .nan(pnan[q]), .out_valid(pq_valid[q]));
        end
    endgenerate

    // The quantiser has four pipeline clocks. Delay the scale and valid by the same amount so every output
    // block leaves with its own scale and its own clip flag.
    localparam int unsigned OUT_LAT = 4;
    (* shreg_extract = "no" *) scale_t scale_d[0:OUT_LAT-1];
    (* shreg_extract = "no" *) logic   valid_d[0:OUT_LAT-1];

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int d = 0; d < OUT_LAT; d++) begin
                scale_d[d] <= '0;
                valid_d[d] <= 1'b0;
            end
        end else begin
            scale_d[0] <= scale_q;
            valid_d[0] <= valid_q;
            for (int d = 1; d < OUT_LAT; d++) begin
                scale_d[d] <= scale_d[d-1];
                valid_d[d] <= valid_d[d-1];
            end
        end
    end

    logic clip_c;
    always_comb begin
        clip_c = 1'b0;
        for (int k = 0; k < LANES; k++) clip_c |= pclip[k];
    end

    assign out_valid = pq_valid[0] && valid_d[OUT_LAT-1];
    assign scale     = scale_d[OUT_LAT-1];
    assign clip      = clip_c;
    always_comb for (int k = 0; k < LANES; k++) p[k] = pq[k];

endmodule
