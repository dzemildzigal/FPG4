`timescale 1ns/1ps

// tb_step_full: A WHOLE THREE-LAYER TRAINING STEP, reduction to new weights, in one simulation.
//
// For each layer: the reduction reduces over the batch and answers the gradient, `grad_rec` puts it in the record,
// `opt_seq` reads the record and writes the fields it owns, and the memory afterwards must be Python's weight tensor
// after `train_step`. Nothing is handed in that the hardware did not produce, except the state the optimizer reads —
// which is the state the host holds, and is the fixture's business.
//
// THE FIXTURES COME FROM ONE DRAW. `train_state_vectors.py` writes the state of every record and one walk file per
// layer, and it **checks** that each reduction's answer equals the gradient the optimizer saw before writing either.
//
// WHAT THIS BENCH DOES NOT COVER. The bias columns. A bias's gradient is the column sum of dZ, not a GEMM, and
// `dz_colsum` is gated on its own and not sequenced here; the bias state is proven by `train_state`. The claim this
// bench makes is about the three weight tensors, and it says so.
//
// THE LAYERS, from the fixture: 784 x 64 at point 34, 64 x 64 at point 45, 64 x 12 at point 47. Every reduction runs
// eight blocks of sixteen over a batch of one hundred and twenty-eight.

module tb_step_layer
  import fpg4_pkg::*;
  ();

    localparam int N     = 16;
    localparam int MW    = 16;
    localparam int VW    = 40;
    localparam int EW    = 11;
    localparam int GW    = 48;
    localparam int PW    = 7;
    localparam int WW    = 8;
    localparam int AW    = 48;
    localparam int QU    = 2;
    localparam int NWW   = 32;
    localparam int MAXR  = 3136;
    localparam int TOTAL = 3136 + 256 + 48;   // layer 0, layer 1, layer 2: 78 x 64, 4 x 64, 4 x 12 blocks by columns
    localparam int MAXM  = 784;
    localparam int MAXK  = 128;
    localparam int MAXN  = 64;
    localparam int LANES = 4;
    localparam int WOFF_ME = 4*64, WOFF_VM = WOFF_ME + 64, WOFF_VE = WOFF_VM + 640;
    localparam int WOFF_WC = WOFF_VE + 192, WOFF_WS = WOFF_WC + 64, WOFF_G = WOFF_WS + 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] wmem[MAXR*NWW], wexp[MAXR*NWW];
    logic        wfilled[MAXR*NWW];
    logic [GW-1:0] got[MAXR][N];
    logic [GW-1:0] gfix[MAXR][N];

    int  cM, cK, cN, cNB, cP;
    int  va[MAXM][MAXK], vsa[MAXM][8];
    int  vw[MAXK][MAXN], vsw[8][MAXN];

    logic r_start = 1'b0, r_busy, r_done;
    logic [15:0] r_nm = '0, r_nn = '0;
    logic [7:0]  r_nb = '0;
    logic signed [8:0] r_p = '0;
    payload_t r_ia[LANES][N], r_iw[LANES][N];
    scale_t   r_sca[LANES], r_scw[LANES];
    logic [15:0] o_m, o_n0, r_m, r_n0;
    logic [7:0]  o_b;
    logic        r_feed, r_take;
    logic signed [47:0] r_acc[LANES];

    dgemm #(.LANES(LANES)) u_dg (
        .clk(clk), .clr(clr), .start(r_start), .n_m(r_nm), .n_n(r_nn), .n_b(r_nb), .p_exp(r_p), .hold(1'b0),
        .busy(r_busy), .done(r_done), .ia(r_ia), .iw(r_iw), .sc_a(r_sca), .sc_w(r_scw),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(r_feed),
        .a_m(), .a_n0(), .a_b(), .ahead(),
        .r_m(r_m), .r_n0(r_n0), .acc(r_acc), .take(r_take));

    logic [31:0] o_nrec = '0;
    logic g_start = 1'b0, g_vld = 1'b0, g_ready, g_done, g_wr;
    logic [31:0] g_addr;
    logic [63:0] g_data;
    logic [LANES*GW-1:0] lane_g = '0;

    grad_rec #(.N(16), .GW(GW), .AW(32), .LANES(LANES)) u_gr (
        .clk(clk), .clr(clr), .start(g_start), .stall(1'b0), .base(32'd0), .stride(32'(NWW)),
        .nrec(o_nrec[15:0]), .goff(16'(WOFF_G/64)), .vld(g_vld), .lane_g(lane_g),
        .wr_en(g_wr), .wr_addr(g_addr), .wr_data(g_data),
        .dbg_rec(), .dbg_beat(), .ready(g_ready), .busy(), .done(g_done));

    logic o_start = 1'b0, o_busy, o_done, o_rd_en, o_rd_vld, o_wr_en;
    logic [AW-1:0] o_rd_addr, o_wr_addr;
    logic [63:0] o_rd_data, o_wr_data;
    logic [31:0] o_nwalk;
    logic o_rd_q;
    logic [PW-1:0] o_P = '0, o_pg = '0;
    logic signed [AW-1:0] o_ct = '0, o_at = '0;

    always_ff @(posedge clk) begin
        o_rd_q <= o_rd_en;
        if (o_rd_en) o_rd_data <= wmem[o_rd_addr];
        o_rd_vld <= o_rd_q;
        if (g_wr)    wmem[g_addr]    <= g_data;
        if (o_wr_en) wmem[o_wr_addr] <= o_wr_data;
    end

    opt_seq #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_op (
        .clk(clk), .clr(clr), .start(o_start), .nrec(o_nrec), .base(48'd0), .stride(48'd32),
        .P(o_P), .pg(o_pg), .ct(o_ct), .at_in(o_at), .seed_bus('0),
        .rd_en(o_rd_en), .rd_addr(o_rd_addr), .rd_data(o_rd_data), .rd_valid(o_rd_vld),
        .wr_en(o_wr_en), .wr_addr(o_wr_addr), .wr_data(o_wr_data),
        .nwalk(o_nwalk), .hot_o(), .clip_o(), .inj_o(),
        .dbg_base(), .dbg_stride(), .dbg_rec_q(), .dbg_wcnt(),
        .busy(o_busy), .done(o_done));

    int checks = 0, fails = 0;
    longint t16[N];

    task automatic place(input int baseword, input int off, input int w, input int i, input longint v,
                         input bit as_exp);
        for (int j = 0; j < w; j++) begin
            int bp;
            bp = off + i*w + j;
            if (as_exp) begin
                wexp[baseword + bp/64][bp%64] = v[j];
                wfilled[baseword + bp/64] = 1'b1;
            end else begin
                wmem[baseword + bp/64][bp%64] = v[j];
            end
        end
    endtask

    initial begin
        int fd, k, tens, nrec_t, isb, Pv, pgv, ctv, atv, nwr;
        string fg;
        int layer_rec[3];

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int lay = 0; lay < 3; lay++) begin : layers
            // ---- phase one: the reduction
            $sformat(fg, "tb/vec_gw%0d_128.txt", lay);
            fd = $fopen(fg, "r");
            if (fd == 0) begin $display("FAIL: cannot open %s", fg); $fatal; end
            k = $fscanf(fd, "%d %d %d %d %d\n", cM, cK, cN, cNB, cP);
            for (int m = 0; m < cM; m++) for (int j = 0; j < cK; j++) k = $fscanf(fd, "%d", va[m][j]);
            for (int m = 0; m < cM; m++) for (int b = 0; b < cNB; b++) k = $fscanf(fd, "%d", vsa[m][b]);
            for (int j = 0; j < cK; j++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vw[j][n]);
            for (int b = 0; b < cNB; b++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vsw[b][n]);
            for (int m = 0; m < cM; m++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", t16[0]);
            $fclose(fd);
            nwr = (cM/16)*cN;
            layer_rec[lay] = nwr;
            o_nrec = 32'(nwr);
            $display("NOTE step_full layer %0d: reduction M %0d, N %0d, %0d blocks, point %0d, %0d records",
                     lay, cM, cN, cNB, cP, nwr);

            r_nm = 16'(cM); r_nn = 16'(cN); r_nb = 8'(cNB); r_p = 9'(cP);
            @(negedge clk);
            r_start = 1'b1;
            @(negedge clk);
            r_start = 1'b0;
            // THE REDUCTION HAS TO BE SEEN RUNNING BEFORE ITS DONE IS TRUSTED. `done` is a level held from the run
            // before, so a wait on it alone returns at once and the bench compares the memory of the previous layer.
            while (r_busy !== 1'b1) @(negedge clk);
            begin
                int waited;
                waited = 0;
                while (r_done !== 1'b1 && waited < 900000) begin
                    if (r_feed === 1'b1) begin
                        int cb;
                        cb = int'(o_b);
                        for (int l = 0; l < LANES; l++) begin
                            for (int i = 0; i < N; i++) begin
                                r_ia[l][i] = payload_t'(va[int'(o_m)][cb*N + i]);
                                r_iw[l][i] = payload_t'(vw[cb*N + i][int'(o_n0) + l]);
                            end
                            r_sca[l] = scale_t'(vsa[int'(o_m)][cb]);
                            r_scw[l] = scale_t'(vsw[cb][int'(o_n0) + l]);
                        end
                    end
                    if (r_take === 1'b1)
                        for (int l = 0; l < LANES; l++)
                            got[(int'(r_m)/N)*cN + int'(r_n0) + l][int'(r_m)%N] = GW'(r_acc[l]);
                    waited++;
                    @(negedge clk);
                end
                $display("NOTE step_full layer %0d: the reduction took %0d clocks", lay, waited);
            end
            checks += 2;
            if (r_done !== 1'b1) begin fails++; $display("FAIL: layer %0d reduction never finished", lay); end

            // ---- phase two: this layer's weight state, out of the same run
            for (int i = 0; i < nwr*NWW; i++) begin wmem[i] = '0; wexp[i] = '0; wfilled[i] = 1'b0; end
            fd = $fopen("tb/vec_ts_128.txt", "r");
            if (fd == 0) begin $display("FAIL: cannot open tb/vec_ts_128.txt"); $fatal; end
            tens = 0;
            while (!$feof(fd)) begin
                k = $fscanf(fd, "%d %d %d %d %d %d", isb, nrec_t, Pv, pgv, ctv, atv);
                if (k != 6 || nrec_t == 0) break;
                tens++;
                for (int r = 0; r < nrec_t; r++) begin
                    int wsv, nws, mei, meo, bw;
                    bw = r*NWW;
                    k = $fscanf(fd, "%d %d", wsv, nws);
                    if (tens == 2*lay + 1) place(bw, WOFF_WS, WW, 0, longint'(wsv), 1'b0);
                    for (int fld = 0; fld < 5; fld++) begin
                        int off, w;
                        case (fld)
                            0: begin off = 0;         w = MW; end
                            1: begin off = WOFF_VM;   w = VW; end
                            2: begin off = WOFF_VE;   w = EW; end
                            3: begin off = WOFF_G;    w = GW; end
                            default: begin off = WOFF_WC; w = 4; end
                        endcase
                        for (int i = 0; i < N; i++) begin
                            k = $fscanf(fd, "%h", t16[i]);
                            if (tens != 2*lay + 1) continue;
                            if (fld == 3) begin
                                for (int j = 0; j < GW; j++) gfix[r][i][j] = t16[i][j];
                            end else begin
                                place(bw, off, w, i, t16[i], 1'b0);
                            end
                        end
                    end
                    k = $fscanf(fd, "%d %d", mei, meo);
                    if (tens == 2*lay + 1) begin
                        place(bw, WOFF_ME, EW, 0, longint'(mei), 1'b0);
                        place(bw, WOFF_ME, EW, 0, longint'(meo), 1'b1);
                        place(bw, WOFF_WS, WW, 0, longint'(nws), 1'b1);
                        o_P = PW'(Pv); o_pg = PW'(pgv); o_ct = AW'(ctv); o_at = AW'(atv);
                    end
                    for (int fld = 0; fld < 4; fld++) begin
                        int off, w;
                        case (fld)
                            0: begin off = 0;         w = MW; end
                            1: begin off = WOFF_VM;   w = VW; end
                            2: begin off = WOFF_VE;   w = EW; end
                            default: begin off = WOFF_WC; w = 4; end
                        endcase
                        for (int i = 0; i < N; i++) begin
                            k = $fscanf(fd, "%h", t16[i]);
                            if (tens == 2*lay + 1) place(bw, off, w, i, t16[i], 1'b1);
                        end
                    end
                    for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);    // dw
                    for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);    // err
                    if (tens == 2*lay + 1)
                        for (int i = 0; i < N; i++) place(bw, WOFF_G, GW, i, longint'(got[r][i]), 1'b1);
                end
            end
            $fclose(fd);
            checks += 2;
            if (tens != 6) begin fails++; $display("FAIL: %0d tensors in the state file, the step has 6", tens); end

            // ---- the reduction's answer against the gradient the optimizer saw
            for (int r = 0; r < nwr; r++) begin
                for (int i = 0; i < N; i++) begin
                    checks++;
                    if (got[r][i] !== gfix[r][i]) begin
                        fails++;
                        if (fails <= 8)
                            $display("FAIL: layer %0d record %0d element %0d: the reduction says %0d, the optimizer's gradient is %0d",
                                     lay, r, i, longint'($signed(got[r][i])), longint'($signed(gfix[r][i])));
                    end
                end
            end

            // ---- phase three: the record writer, then the optimizer
            @(negedge clk);
            g_start = 1'b1;
            @(negedge clk);
            g_start = 1'b0;
            @(negedge clk);
            for (int r = 0; r < nwr; r++) begin
                for (int b = 0; b < N/LANES; b++) begin
                    while (g_ready !== 1'b1) @(negedge clk);
                    for (int l = 0; l < LANES; l++) lane_g[l*GW +: GW] = got[r][b*LANES + l];
                    g_vld = 1'b1;
                    @(negedge clk);
                end
                g_vld = 1'b0;
            end
            g_vld = 1'b0;
            begin
                int c;
                c = 0;
                while (g_done !== 1'b1 && c < 200000) begin @(negedge clk); c++; end
                $display("NOTE step_full layer %0d: the record writer took %0d clocks", lay, c);
            end
            for (int r = 0; r < nwr; r++) begin
                logic [N*GW-1:0] gv;
                gv = '0;
                for (int i = 0; i < N; i++) gv[i*GW +: GW] = got[r][i];
                for (int wd = 0; wd < 12; wd++) begin
                    checks++;
                    if (wmem[r*NWW + WOFF_G/64 + wd] !== gv[wd*64 +: 64]) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: layer %0d record %0d word %0d of the gradient is %h, the reduction said %h",
                                                 lay, r, wd, wmem[r*NWW + WOFF_G/64 + wd], gv[wd*64 +: 64]);
                    end
                end
            end

            @(negedge clk);
            o_start = 1'b1;
            @(negedge clk);
            o_start = 1'b0;
            while (o_busy !== 1'b1) @(negedge clk);
            begin
                int c;
                c = 0;
                while (o_done !== 1'b1 && c < 900000) begin @(negedge clk); c++; end
                $display("NOTE step_full layer %0d: the optimizer took %0d clocks", lay, c);
            end
            checks += 2;
            if (o_done !== 1'b1) begin fails++; $display("FAIL: layer %0d optimizer never finished", lay); end

            // ---- the weights after the step
            for (int r = 0; r < nwr; r++) begin
                for (int wd = 0; wd < NWW; wd++) begin
                    if (!wfilled[r*NWW + wd]) continue;
                    checks++;
                    if (wmem[r*NWW + wd] !== wexp[r*NWW + wd]) begin
                        fails++;
                        if (fails <= 12)
                            $display("FAIL: layer %0d record %0d word %0d is %h, python %h",
                                     lay, r, wd, wmem[r*NWW + wd], wexp[r*NWW + wd]);
                    end
                end
            end
        end

        checks += 2;
        if (layer_rec[0] + layer_rec[1] + layer_rec[2] != TOTAL) begin
            fails++;
            $display("FAIL: %0d records over the three layers, the step has %0d",
                     layer_rec[0] + layer_rec[1] + layer_rec[2], TOTAL);
        end

        if (fails == 0)
            $display(" PASS: step_full three layers, %0d weight records, %0d checks, 0 failures",
                     layer_rec[0] + layer_rec[1] + layer_rec[2], checks);
        else
            $display("FAIL: step_full %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
