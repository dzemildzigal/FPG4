`timescale 1ns/1ps

// tb_step_layer: ONE LAYER'S WHOLE TRAINING STEP, from the reduction to the new weights.
//
// The reduction reduces over the batch and answers a gradient. `grad_rec` puts it in the record. `opt_seq` reads the
// record, runs Adam, the point step, the store projection and the injection, and writes the fields it owns back. What the
// memory holds afterwards must be Python's weight tensor after `train_step` — the same run, not a second one.
//
// THE TWO FIXTURES COME FROM ONE DRAW. `train_state_vectors.py` writes both: the state of every record and layer one's dW
// in the walk's format, and it **checks** that the reduction's answer equals the gradient the optimizer saw before it
// writes either. Two files from two draws would agree in shape and differ in digits, and every check downstream would be
// measuring the difference between two random draws.
//
// THIS IS THE JOINT THE PROJECT HAS BEEN MISSING. Everything here is gated on its own; this bench proves the three of them
// agree, and the gradient is produced and consumed inside one simulation rather than handed in by a text file.
//
// LAYER ONE'S WEIGHT. 64 by 64, four blocks of sixteen rows, sixty-four columns: 256 records of 32 words.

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
    localparam int NWR   = 256;
    localparam int MAXR  = 3136;
    localparam int WOFF_ME = 4*64, WOFF_VM = WOFF_ME + 64, WOFF_VE = WOFF_VM + 640;
    localparam int WOFF_WC = WOFF_VE + 192, WOFF_WS = WOFF_WC + 64, WOFF_G = WOFF_WS + 64;
    localparam int LANES = 4;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] wmem[NWR*NWW], wexp[NWR*NWW];
    logic        wfilled[NWR*NWW];
    logic [GW-1:0] got[NWR][N];
    logic [GW-1:0] gfix[NWR][N];

    // ---- the reduction
    int  cM, cK, cN, cNB, cP;
    int  va[64][128], vsa[64][8];
    int  vw[128][64], vsw[8][64];
    int  vacc[64][64];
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
        .clk(clk), .clr(clr), .start(r_start), .n_m(r_nm), .n_n(r_nn), .n_b(r_nb), .p_exp(r_p),
        .busy(r_busy), .done(r_done), .ia(r_ia), .iw(r_iw), .sc_a(r_sca), .sc_w(r_scw),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(r_feed),
        .a_m(), .a_n0(), .a_b(), .ahead(),
        .r_m(r_m), .r_n0(r_n0), .acc(r_acc), .take(r_take));

    // ---- the record writer
    logic g_start = 1'b0, g_vld = 1'b0, g_ready, g_done, g_wr;
    logic [31:0] g_addr;
    logic [63:0] g_data;
    logic [LANES*GW-1:0] lane_g = '0;
    logic [15:0] g_dbg;

    grad_rec #(.N(16), .GW(GW), .AW(32), .LANES(LANES)) u_gr (
        .clk(clk), .clr(clr), .start(g_start), .base(32'd0), .stride(32'(NWW)),
        .nrec(16'(NWR)), .goff(16'(WOFF_G/64)), .vld(g_vld), .lane_g(lane_g),
        .wr_en(g_wr), .wr_addr(g_addr), .wr_data(g_data),
        .dbg_rec(g_dbg), .dbg_beat(), .ready(g_ready), .busy(), .done(g_done));

    // ---- the optimizer
    logic o_start = 1'b0, o_busy, o_done, o_rd_en, o_rd_vld, o_wr_en;
    logic [AW-1:0] o_rd_addr, o_wr_addr;
    logic [63:0] o_rd_data, o_wr_data;
    logic [31:0] o_nwalk;
    logic o_rd_q;
    logic [PW-1:0] o_P = '0, o_pg = '0;
    logic signed [AW-1:0] o_ct = '0, o_at = '0;

    // ONE MEMORY, THREE WRITERS THAT NEVER RUN AT ONCE: the bench's placement, the record writer and the optimizer.
    always_ff @(posedge clk) begin
        o_rd_q <= o_rd_en;
        if (o_rd_en) o_rd_data <= wmem[o_rd_addr];
        o_rd_vld <= o_rd_q;
        if (g_wr)      wmem[g_addr]    <= g_data;
        if (o_wr_en)   wmem[o_wr_addr] <= o_wr_data;
    end

    opt_seq #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_op (
        .clk(clk), .clr(clr), .start(o_start), .nrec(32'(NWR)), .base(48'd0), .stride(48'd32),
        .P(o_P), .pg(o_pg), .ct(o_ct), .at_in(o_at), .seed_bus('0),
        .rd_en(o_rd_en), .rd_addr(o_rd_addr), .rd_data(o_rd_data), .rd_valid(o_rd_vld),
        .wr_en(o_wr_en), .wr_addr(o_wr_addr), .wr_data(o_wr_data),
        .nwalk(o_nwalk), .hot_o(), .clip_o(), .inj_o(),
        .dbg_base(), .dbg_stride(), .dbg_rec_q(), .dbg_wcnt(),
        .busy(o_busy), .done(o_done));

    int checks = 0, fails = 0;

    task automatic place(input int baseword, input int off, input int w, input int i, input longint v, input bit as_exp);
        for (int j = 0; j < w; j++) begin
            int bp;
            // `bp` IS A BIT OFFSET INSIDE THE RECORD AND `baseword` IS A WORD OF THE MEMORY. Adding them before the
            // division puts every element at a sixteenth of its address, and the record fills with single bits.
            bp = off + i*w + j;
            if (as_exp) begin
                wexp[baseword + bp/64][bp%64] = v[j];
                wfilled[baseword + bp/64] = 1'b1;
            end else begin
                wmem[baseword + bp/64][bp%64] = v[j];
            end
        end
    endtask

    longint t16[N];

    initial begin
        int fd, k, tens, nrec_t, isb, Pv, pgv, ctv, atv;
        string fg;

        // ---- phase one: the reduction, over the whole tensor
        fg = "tb/vec_gw1_128.txt";
        fd = $fopen(fg, "r");
        if (fd == 0) begin $display("FAIL: cannot open %s", fg); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d\n", cM, cK, cN, cNB, cP);
        for (int m = 0; m < cM; m++) for (int j = 0; j < cK; j++) k = $fscanf(fd, "%d", va[m][j]);
        for (int m = 0; m < cM; m++) for (int b = 0; b < cNB; b++) k = $fscanf(fd, "%d", vsa[m][b]);
        for (int j = 0; j < cK; j++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vw[j][n]);
        for (int b = 0; b < cNB; b++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vsw[b][n]);
        for (int m = 0; m < cM; m++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vacc[m][n]);
        $fclose(fd);
        $display("NOTE step_layer: the reduction is M %0d, K %0d, N %0d, %0d blocks, point %0d", cM, cK, cN, cNB, cP);

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        r_nm = 16'(cM); r_nn = 16'(cN); r_nb = 8'(cNB); r_p = 9'(cP);
        @(negedge clk);
        r_start = 1'b1;
        @(negedge clk);
        r_start = 1'b0;
        begin
            int waited;
            waited = 0;
            while (r_done !== 1'b1 && waited < 400000) begin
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
                if (r_take === 1'b1) begin
                    for (int l = 0; l < LANES; l++)
                        got[(int'(r_m)/N)*cN + int'(r_n0) + l][int'(r_m)%N] = GW'(r_acc[l]);
                end
                @(negedge clk);
            end
        end
        checks += 2;
        if (r_done !== 1'b1) begin fails++; $display("FAIL: the reduction never finished"); end

        // ---- phase two: the state of layer one's weight, out of the same run
        for (int i = 0; i < NWR*NWW; i++) begin wmem[i] = '0; wexp[i] = '0; wfilled[i] = 1'b0; end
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
                if (tens == 3) place(bw, WOFF_WS, WW, 0, longint'(wsv), 1'b0);
                for (int fld = 0; fld < 5; fld++) begin
                    int off, w;
                    case (fld)
                        0: begin off = 0;        w = MW; end
                        1: begin off = WOFF_VM;  w = VW; end
                        2: begin off = WOFF_VE;  w = EW; end
                        3: begin off = WOFF_G;   w = GW; end
                        default: begin off = WOFF_WC; w = 4; end
                    endcase
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (tens != 3) continue;
                        if (fld == 3) begin
                            // the gradient this bench produces, kept to compare against the reduction's answer
                            for (int j = 0; j < GW; j++) gfix[r][i][j] = t16[i][j];
                        end else begin
                            place(bw, off, w, i, t16[i], 1'b0);
                        end
                    end
                end
                k = $fscanf(fd, "%d %d", mei, meo);
                if (tens == 3) begin
                    place(bw, WOFF_ME, EW, 0, longint'(mei), 1'b0);
                    place(bw, WOFF_ME, EW, 0, longint'(meo), 1'b1);
                    place(bw, WOFF_WS, WW, 0, longint'(nws), 1'b1);
                    o_P = PW'(Pv); o_pg = PW'(pgv); o_ct = AW'(ctv); o_at = AW'(atv);
                end
                for (int fld = 0; fld < 4; fld++) begin
                    int off, w;
                    case (fld)
                        0: begin off = 0;        w = MW; end
                        1: begin off = WOFF_VM;  w = VW; end
                        2: begin off = WOFF_VE;  w = EW; end
                        default: begin off = WOFF_WC; w = 4; end
                    endcase
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (tens == 3) place(bw, off, w, i, t16[i], 1'b1);
                    end
                end
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);    // dw
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);    // err
                // the expected gradient is the one the reduction produced, not the file's copy of it
                if (tens == 3)
                    for (int i = 0; i < N; i++) place(bw, WOFF_G, GW, i, longint'(got[r][i]), 1'b1);
            end
        end
        $fclose(fd);
        checks += 2;
        if (tens != 6) begin fails++; $display("FAIL: %0d tensors in the state file, the step has 6", tens); end

        // ---- the reduction's answer against the gradient the optimizer saw
        for (int r = 0; r < NWR; r++) begin
            for (int i = 0; i < N; i++) begin
                checks++;
                if (got[r][i] !== gfix[r][i]) begin
                    fails++;
                    if (fails <= 8)
                        $display("FAIL: record %0d element %0d: the reduction says %0d, the optimizer's gradient is %0d",
                                 r, i, longint'($signed(got[r][i])), longint'($signed(gfix[r][i])));
                end
            end
        end

        // ---- phase three: the record writer, then the optimizer
        @(negedge clk);
        g_start = 1'b1;
        @(negedge clk);
        g_start = 1'b0;
        for (int r = 0; r < NWR; r++) begin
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
            while (g_done !== 1'b1 && c < 100000) begin @(negedge clk); c++; end
            $display("NOTE step_layer: the record writer finished in %0d clocks", c);
        end
        // the record now holds the reduction's gradient; the memory's copy must be the same
        for (int r = 0; r < NWR; r++) begin
            logic [N*GW-1:0] gv;
            gv = '0;
            for (int i = 0; i < N; i++) gv[i*GW +: GW] = got[r][i];
            for (int wd = 0; wd < 12; wd++) begin
                checks++;
                if (wmem[r*NWW + WOFF_G/64 + wd] !== gv[wd*64 +: 64]) begin
                    fails++;
                    if (fails <= 8) $display("FAIL: record %0d word %0d of the gradient is %h, the reduction said %h",
                                             r, wd, wmem[r*NWW + WOFF_G/64 + wd], gv[wd*64 +: 64]);
                end
            end
        end

        @(negedge clk);
        o_start = 1'b1;
        @(negedge clk);
        o_start = 1'b0;
        begin
            int c;
            c = 0;
            while (o_done !== 1'b1 && c < 200000) begin @(negedge clk); c++; end
            $display("NOTE step_layer: the optimizer finished in %0d clocks", c);
        end
        checks += 2;
        if (o_done !== 1'b1) begin fails++; $display("FAIL: the optimizer never finished"); end

        // ---- WHAT THE MEMORY HOLDS, word by word, before the comparison blames anything
        for (int wd = 0; wd < NWW; wd++)
            $display("NOTE record 0 word %0d: memory %h | python %h", wd, wmem[wd], wexp[wd]);

        // ---- the weights after the step
        for (int r = 0; r < NWR; r++) begin
            for (int wd = 0; wd < NWW; wd++) begin
                if (!wfilled[r*NWW + wd]) continue;
                checks++;
                if (wmem[r*NWW + wd] !== wexp[r*NWW + wd]) begin
                    fails++;
                    if (fails <= 10)
                        $display("FAIL: record %0d word %0d is %h, python %h", r, wd, wmem[r*NWW + wd], wexp[r*NWW + wd]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: step_layer reduction, record and optimizer, %0d records, %0d checks, 0 failures", NWR, checks);
        else
            $display("FAIL: step_layer %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
