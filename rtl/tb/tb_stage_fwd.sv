`timescale 1ns/1ps

// tb_stage_fwd: THE FORWARD PASS on the training engine's own walker — the 1-D block form (`st_mode = 0`).
//
// The store is loaded with 1-D blocks (payload + scale per 16 values) from the reference's own encoder, the walk runs on
// the SAME `engine_core` the gradient stages use, and the drained accumulators are compared with the reference's own
// `block_gemm` (python/fwd_walk_vectors.py). Shapes: 128 images x 64 features -> 12 classes, 4 blocks along K.
module tb_stage_fwd;
    import fpg4_pkg::*;
    localparam int BLOCK = 16;
    localparam int LANES = 4;
    localparam int DW    = 40;
    localparam int AW    = 6;
    localparam int BAW   = 3;
    localparam int GAW   = 2;
    localparam int TAW   = 8;
    localparam int NT    = 256;
    localparam int GW    = 48;

    logic clk = 1'b0, clr = 1'b1;
    always #5 clk = ~clk;

    logic        start = 1'b0;
    logic        fwd_mode;
    logic [7:0]  fwd_kb, fwd_n, fwd_m;
    logic [TAW+3:0] fwd_ac_base, fwd_wc_base;
    logic signed [8:0] fwd_p;
    logic        blk_we = 1'b0;
    logic [TAW+3:0] blk_addr = '0;
    payload_t    blk_data[BLOCK];
    scale_t      blk_scale = '0;
    logic [BLOCK-1:0] blk_msk = '0;

    logic        busy, done;
    logic        fw_take;
    logic signed [GW-1:0] fw_acc[LANES];

    stage_seq #(.BLOCK(BLOCK), .LANES(LANES), .DW(DW), .AW(AW), .BAW(BAW), .GAW(GAW), .TAW(TAW), .NT(NT), .GW(GW)) dut (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .p_a(9'sd0), .p_z(9'sd0), .p_w(9'sd0), .p_g_dw(9'sd0), .p_g_da(9'sd0),
        .n_img(16'd0), .n_feat(16'd0), .n_cls(16'd0), .nb_a(16'd0), .ng_a(16'd0), .ng_w(16'd0),
        .base_a(16'd0), .base_z(16'd0), .base_w(16'd0),
        .fwd_mode(fwd_mode), .fwd_kb(fwd_kb), .fwd_n(fwd_n), .fwd_m(fwd_m),
        .fwd_ac_base(fwd_ac_base), .fwd_wc_base(fwd_wc_base), .fwd_p(fwd_p), .fwd_wstream(1'b0),
        .wl_start(1'b0), .wl_tiles('0), .wl_kb('0), .wl_beat_valid(1'b0), .wl_beat_data(64'd0),
        .wl_beat_ready(), .wl_super_loaded(),
        .fwd_acc_base('0), .fwd_ext_rd(1'b0), .ext_rd_en(1'b0), .ext_rd_addr('0), .ext_rd_data(),
        .dbg_en(1'b0), .dbg_addr('0), .dbg_word(), .dbg_lane_valid(), .dbg_acc_we(), .dbg_acc_addr(),
        .dbg_acc0(), .dbg_first_fire(), .dbg_fires(), .dbg_phase(), .walk_busy(),
        .busy(busy), .done(done),
        .blk_we(blk_we), .blk_addr(blk_addr), .blk_data(blk_data), .blk_scale(blk_scale), .blk_msk(blk_msk),
        .fw_take(fw_take), .fw_acc(fw_acc),
        .win_req(), .win_sel(), .win_ack(1'b0),
        .wn_wr_en(1'b0), .wn_wr_blk('0), .wn_wr_img(4'd0), .wn_wr_pos('0), .wn_wr_val('0),
        .dw_take(), .dw_m(), .dw_n0(), .dw_acc(),
        .da_take(), .da_m(), .da_n0(), .da_acc(),
        .mk_en(1'b0), .mk_tile('0), .mk_bank('0), .mk_bits(),
        .rb_tile('0), .rb_bank('0), .rb_en(1'b0),
        .row_block(), .row_scale(), .row_msk(), .row_valid(),
        .tiles_a(), .tiles_z(), .tiles_w(), .clocks(),
        // THE SHARED ENCODER IS NOT USED BY THIS BENCH: the forward pass never encodes. Tie its inputs off.
        .tenc_start(), .tenc_p_exp(), .tenc_up(), .tenc_v(), .tenc_vs(), .tenc_amax(), .tenc_amax_ok(),
        .tenc_p('{default:'0}), .tenc_scale('0), .tenc_clip(1'b0), .tenc_done(1'b0),
        .tmax_start(), .tmax_valid(), .tmax_last(), .tmax_v(),
        .tmax_mag('0), .tmax_mag_now('{default:'0}), .tmax_done(1'b0));

    int M, N, KB, PEXP, ACB, WCB;
    int dummy1, dummy2, vtmp;
    int fd;
    int k;
    int checks = 0, fails = 0;
    int taken = 0;
    logic done_seen = 1'b0;
    always @(posedge clk) if (done) done_seen <= 1'b1;

    // expected answers, element (m, n)
    longint exp_acc[128][16];

    initial begin
        fd = $fopen("tb/vec_fwd_walk.txt", "r");
        if (fd == 0) begin $display("FAIL: no fixture"); $finish; end
        k = $fscanf(fd, "%d %d %d %d %d %d", M, N, KB, PEXP, ACB, WCB);
        k = $fscanf(fd, "%d %d", dummy1, dummy2);
        checks = 0;
        fwd_kb = 8'(KB); fwd_n = 8'(N); fwd_m = 8'(M);
        fwd_ac_base = (TAW+4)'(ACB); fwd_wc_base = (TAW+4)'(WCB);
        fwd_p = 9'(PEXP);
        fwd_mode = 1'b1;

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- load the A blocks: address ac_base + m*KB + kb
        for (int m = 0; m < M; m++) begin
            for (int b = 0; b < KB; b++) begin
                @(negedge clk);
                blk_we = 1'b1;
                blk_addr = (TAW+4)'(ACB + m * KB + b);
                for (int i = 0; i < BLOCK; i++) begin
                    dummy1 = $fscanf(fd, "%d", vtmp);
                    blk_data[i] = payload_t'(vtmp);
                end
                dummy1 = $fscanf(fd, "%d", vtmp);
                blk_scale = scale_t'(vtmp);
            end
        end
        // ---- load the W blocks: address wc_base + kb*N + n
        for (int b = 0; b < KB; b++) begin
            for (int n = 0; n < N; n++) begin
                @(negedge clk);
                blk_we = 1'b1;
                blk_addr = (TAW+4)'(WCB + b * N + n);
                for (int i = 0; i < BLOCK; i++) begin
                    dummy1 = $fscanf(fd, "%d", vtmp);
                    blk_data[i] = payload_t'(vtmp);
                end
                dummy1 = $fscanf(fd, "%d", vtmp);
                blk_scale = scale_t'(vtmp);
            end
        end
        @(negedge clk);
        blk_we = 1'b0;
        @(negedge clk);
        // expected answers: M lines of N values
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) begin
                dummy1 = $fscanf(fd, "%d", vtmp);
                exp_acc[m][n] = vtmp;
            end
        $fclose(fd);

        // ---- the forward walk
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        for (int t = 0; t < 200000 && !done_seen; t++) @(posedge clk);
        repeat (5) @(posedge clk);
        checks++;
        if (!done_seen) begin fails++; $display("FAIL: the forward walk never finished"); end
        checks++;
        if (taken != (M * N) / LANES) begin fails++; $display("FAIL: took %0d words, want %0d", taken, (M * N) / LANES); end
        if (fails == 0) $display(" PASS: stage_fwd forward pass on the training engine's walker, %0d checks, 0 failures", checks);
        else            $display("FAIL: stage_fwd %0d checks, %0d failures", checks, fails);
        $finish;
    end

    // capture answers: one word per take, lanes in element order (rows outer, columns inner)
    always @(posedge clk) begin
        if (fw_take) begin
            int m, n0;
            m  = taken / (N / LANES);
            n0 = (taken % (N / LANES)) * LANES;
            for (int l = 0; l < LANES; l++) begin
                checks++;
                if (fw_acc[l] !== GW'(exp_acc[m][n0 + l])) begin
                    fails++;
                    if (fails <= 8)
                        $display("FAIL: element m %0d n %0d got %0d want %0d", m, n0 + l, fw_acc[l], exp_acc[m][n0 + l]);
                end
            end
            taken++;
        end
    end
endmodule
