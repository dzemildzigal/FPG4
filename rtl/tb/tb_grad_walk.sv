`timescale 1ns/1ps

// tb_grad_walk: ONE WHOLE dW TENSOR OUT OF THE REDUCTION, in the record shape the optimizer reads.
//
// `tb_dgemm` proves the sequencer against the reference's arrays and `tb_grad_rec` proves the record writer. This bench
// is the join of the two: it runs `dgemm` over every output element of layer one's weight gradient, keeps the sixteen
// answers of each (block, column) pair, and hands them to `grad_rec` as records. The memory afterwards must hold Python's
// gradient tensor, record for record.
//
// THE FIXTURE IS ONE CALL OF THE REFERENCE. `grad_walk_vectors.py` records `backward_fp4`'s own `block_gemm` calls and
// writes the one whose answer equals `grads[1]["g"]` — checked, not assumed. M 64 features, K 128 batch, sixty-four
// columns, eight reduction blocks, point 45.
//
// WHAT IS PLAYED AND WHAT IS REAL. The tile memory is played by arrays: they hold exactly the cells a tile store returns,
// and `tb_tile_bank16` proves the store's own addressing. The sequencer, the accumulator read and the record writer are
// the real blocks. The buffer that collects sixteen rows before a record is complete is a bench array here; in the fabric
// it is two sixteen-by-four banks that take turns, which is a performance decision and not a correctness one.

module tb_grad_walk
  import fpg4_pkg::*;
  ();

    localparam int LANES = 4;
    localparam int BLOCK = 16;
    localparam int GW    = 48;
    localparam int MMAX  = 64;
    localparam int KMAX  = 128;
    localparam int NMAX  = 64;
    localparam int NBMAX = 8;
    localparam int NREC  = 256;
    localparam int NWW   = 32;
    localparam int WOFFGW = 20;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the case, as the fixture wrote it
    int  cM, cK, cN, cNB, cP;
    int  va[MMAX][KMAX], vsa[MMAX][NBMAX];
    int  vw[KMAX][NMAX], vsw[NBMAX][NMAX];
    int  vacc[MMAX][NMAX];
    int  vrec[NREC][BLOCK];

    // ---- the reduction
    logic start = 1'b0, busy, done;
    logic [15:0] n_m = '0, n_n = '0;
    logic [7:0]  n_b = '0;
    logic signed [8:0] p_exp = '0;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t   sc_a[LANES], sc_w[LANES];
    logic [15:0] o_m, o_n0, a_m, a_n0, r_m, r_n0;
    logic [7:0]  o_b, a_b;
    logic        feed, ahead, take;
    logic signed [47:0] acc[LANES];

    dgemm #(.LANES(LANES)) dut (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .n_m(n_m), .n_n(n_n), .n_b(n_b), .p_exp(p_exp),
        .busy(busy), .done(done),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .o_m(o_m), .o_n0(o_n0), .o_b(o_b), .feed(feed),
        .a_m(a_m), .a_n0(a_n0), .a_b(a_b), .ahead(ahead),
        .r_m(r_m), .r_n0(r_n0), .acc(acc), .take(take));

    // ---- the record writer
    logic [63:0] mem[NREC*NWW];
    logic g_start = 1'b0, g_vld = 1'b0, g_ready, g_busy, g_done, wr_en;
    logic [31:0] g_base = '0, g_stride = '0;
    logic [15:0] g_nrec = '0, g_goff = '0, dbg_rec;
    logic [3:0]  dbg_beat;
    logic [LANES*GW-1:0] lane_g = '0;
    logic [31:0] wr_addr;
    logic [63:0] wr_data;

    always_ff @(posedge clk) if (wr_en) mem[wr_addr] <= wr_data;

    grad_rec #(.N(16), .GW(GW), .AW(32), .LANES(LANES)) u_gr (
        .clk(clk), .clr(clr), .start(g_start), .stall(1'b0), .base(g_base), .stride(g_stride),
        .nrec(g_nrec), .goff(g_goff), .vld(g_vld), .lane_g(lane_g),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .dbg_rec(dbg_rec), .dbg_beat(dbg_beat), .ready(g_ready), .busy(g_busy), .done(g_done));

    // ---- the answers, kept in the (block, column) shape a record has
    logic [GW-1:0] got[NREC][BLOCK];
    int checks = 0, fails = 0, ntake = 0, nfeed = 0;

    initial begin
        int fd, k;
        fd = $fopen("tb/vec_grad_walk.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_grad_walk.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d\n", cM, cK, cN, cNB, cP);
        for (int m = 0; m < cM; m++) for (int j = 0; j < cK; j++) k = $fscanf(fd, "%d", va[m][j]);
        for (int m = 0; m < cM; m++) for (int b = 0; b < cNB; b++) k = $fscanf(fd, "%d", vsa[m][b]);
        for (int j = 0; j < cK; j++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vw[j][n]);
        for (int b = 0; b < cNB; b++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vsw[b][n]);
        for (int m = 0; m < cM; m++) for (int n = 0; n < cN; n++) k = $fscanf(fd, "%d", vacc[m][n]);
        for (int r = 0; r < NREC; r++) for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vrec[r][i]);
        $fclose(fd);
        $display("NOTE grad_walk case: M %0d K %0d N %0d blocks %0d point %0d", cM, cK, cN, cNB, cP);

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- the reduction
        n_m = 16'(cM); n_n = 16'(cN); n_b = 8'(cNB); p_exp = 9'(cP);
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        begin
            int waited = 0;
            while (done !== 1'b1 && waited < 400000) begin
                if (feed === 1'b1) begin
                    int cur_b;
                    nfeed++;
                    cur_b = int'(o_b);
                    for (int l = 0; l < LANES; l++) begin
                        for (int i = 0; i < BLOCK; i++) begin
                            ia[l][i] = payload_t'(va[int'(o_m)][cur_b*BLOCK + i]);
                            iw[l][i] = payload_t'(vw[cur_b*BLOCK + i][int'(o_n0) + l]);
                        end
                        sc_a[l] = scale_t'(vsa[int'(o_m)][cur_b]);
                        sc_w[l] = scale_t'(vsw[cur_b][int'(o_n0) + l]);
                    end
                end
                if (take === 1'b1) begin
                    int rec;
                    ntake++;
                    // ONE RECORD IS SIXTEEN ROWS OF ONE COLUMN: the block index is the row's block, the column is the
                    // output column. This is the same shape the optimizer reads out of the state record.
                    for (int l = 0; l < LANES; l++) begin
                        rec = (int'(r_m) / BLOCK) * cN + int'(r_n0) + l;
                        got[rec][int'(r_m) % BLOCK] = GW'(acc[l]);
                    end
                end
                @(negedge clk);
            end
            $display("NOTE grad_walk: %0d feeds, %0d element sets, %0d clocks", nfeed, ntake, waited);
        end
        checks += 2;
        if (done !== 1'b1) begin fails++; $display("FAIL: the reduction never finished after %0d clocks", 400000); end
        checks++;
        if (ntake != cM * (cN/LANES)) begin
            fails++;
            $display("FAIL: %0d element sets, the tensor has %0d", ntake, cM * (cN/LANES));
        end

        // ---- every answer against the reference, element by element
        for (int m = 0; m < cM; m++) begin
            for (int n = 0; n < cN; n++) begin
                checks++;
                // A CAST DROPS THE SIGN, SO THE COMPARISON TAKES IT BACK. `longint'` on a forty-eight-bit unsigned
                // value zero-extends, and a gradient of minus one thousand seven hundred and fifty reads as
                // 281474976708906: every negative answer "fails" and every positive one passes.
                if (longint'($signed(got[(m/BLOCK)*cN + n][m % BLOCK])) !== longint'(vacc[m][n])) begin
                    fails++;
                    if (fails <= 10)
                        $display("FAIL: gradient [%0d][%0d] is %0d, python %0d", m, n,
                                 longint'($signed(got[(m/BLOCK)*cN + n][m % BLOCK])), vacc[m][n]);
                end
            end
        end

        // ---- and the records through the writer
        g_base = 32'd0;
        g_stride = 32'(NWW);
        g_nrec = 16'(NREC);
        g_goff = 16'(WOFFGW);
        @(negedge clk);
        g_start = 1'b1;
        @(negedge clk);
        g_start = 1'b0;
        for (int r = 0; r < NREC; r++) begin
            for (int b = 0; b < BLOCK/LANES; b++) begin
                while (g_ready !== 1'b1) @(negedge clk);
                for (int l = 0; l < LANES; l++) lane_g[l*GW +: GW] = got[r][b*LANES + l];
                g_vld = 1'b1;
                checks++;
                if (dbg_rec !== 16'(r)) begin
                    fails++;
                    if (fails <= 10) $display("FAIL: record %0d beat %0d: the writer is on %0d", r, b, dbg_rec);
                end
                @(negedge clk);
            end
            g_vld = 1'b0;
        end
        g_vld = 1'b0;
        begin
            int c;
            c = 0;
            while (g_done !== 1'b1 && c < 100000) begin @(negedge clk); c++; end
            $display("NOTE grad_walk writer: %0d clocks for %0d records", c, NREC);
        end

        // ---- the memory against the reference's gradient, as records
        // A WORD IS NOT AN ELEMENT. Forty-eight bits into sixty-four means a word holds one element and a slice of the
        // next, so the comparison builds the record's field as one vector and takes twelve words out of it.
        for (int r = 0; r < NREC; r++) begin
            logic [BLOCK*GW-1:0] gv;
            gv = '0;
            for (int i = 0; i < BLOCK; i++) gv[i*GW +: GW] = vrec[r][i];
            for (int wd = 0; wd < 12; wd++) begin
                checks++;
                if (mem[r*NWW + WOFFGW + wd] !== gv[wd*64 +: 64]) begin
                    fails++;
                    if (fails <= 10)
                        $display("FAIL: record %0d word %0d is %h, python %h", r, wd,
                                 mem[r*NWW + WOFFGW + wd], gv[wd*64 +: 64]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: grad_walk %0d by %0d gradient, %0d records, %0d checks, 0 failures", cM, cN, NREC, checks);
        else
            $display("FAIL: grad_walk %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
