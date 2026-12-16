// tb_bwd_walk.sv
//
// THE PROOF THAT A BACKWARD GEMM IS THE FORWARD WALKER. This bench computes the SAME two GEMMs `tb_dgemm` computes —
// the last layer's `dW = A' dz` and a hidden layer's `dA = dz W'` — with `forward_seq`, `lane_array` and `acc_store`,
// which are the blocks the INFERENCE path runs on, and compares against the accumulator the Python reference produced.
//
// WHY IT MATTERS. `dgemm` was built as a second walker beside `tile_bank16`, a second store, and a second answer path.
// The arithmetic in both is one reduction along blocks of sixteen, four output elements at a time, one output row per
// input row. The fixture's own operand order already carries the transpose: `block_gemm(a, w)` is handed `A'` for `dW`
// and `dz` for `dA`. So the two GEMMs are one walk with the forward strides, and `dgemm` is a second copy of a block
// that already exists.
//
// THE STORE IS A MODEL AND IT IS SHAPED THE WAY `forward_seq` ADDRESSES IT: the activation of row `m`, block `kb` sits
// at `m * nb + kb`, and the weight of block `kb`, column `n` sits at `wc_base + kb * n_count + n`. That is exactly the
// layout the tile memory uses for the inference path, which is why no separate store is needed.
`timescale 1ns/1ps

module tb_bwd_walk;
    import fpg4_pkg::*;

    localparam int LANES  = 4;
    localparam int AW     = 12;
    localparam int MAXM   = 128;
    localparam int MAXK   = 128;
    localparam int MAXN   = 64;
    localparam int NCASE  = 2;

    logic clk = 1'b0;
    logic clr = 1'b1;
    always #5 clk = ~clk;

    // ---- the fixture, `tb_dgemm`'s own file, unchanged
    integer  fd, rc, ncase;
    integer  cm[0:NCASE-1], ck[0:NCASE-1], cn[0:NCASE-1], cnb[0:NCASE-1], cpe[0:NCASE-1];
    int      va[0:NCASE-1][0:MAXM-1][0:MAXK-1];
    int      vsa[0:NCASE-1][0:MAXM-1][0:MAXK/16];
    int      vw[0:NCASE-1][0:MAXK-1][0:MAXN-1];
    int      vsw[0:NCASE-1][0:MAXK/16][0:MAXN-1];
    int      vacc[0:NCASE-1][0:MAXM-1][0:MAXN-1];

    // ---- the store model
    localparam int MEM = 4096;
    payload_t     mp_a[0:MEM-1][BLOCK];
    scale_t       ms_a[0:MEM-1];
    payload_t     mp_w[0:MEM-1][BLOCK];
    scale_t       ms_w[0:MEM-1];

    // ---- what `forward_seq` reads
    logic                    rd_en;
    logic [AW-1:0]           rd_addr_a;
    logic [AW-1:0]           rd_addr_w[LANES];
    payload_t                rd_block_a[BLOCK];
    scale_t                  rd_scale_a;
    payload_t                rd_block_w[LANES][BLOCK];
    scale_t                  rd_scale_w[LANES];

    // ---- the walk's own controls
    logic                    start, clr_seq, acc_last, busy, done;
    logic [7:0]              kb_count, n_count, m_count, fires;
    logic [2:0]              phase;
    logic super_done;
    logic [AW-1:0]           ac_base, wc_base, acc_base;
    logic                    acc_we;
    logic [AW-1:0]           acc_addr;
    logic [AW-1:0]           w_nst_in;
    logic                    w_swap;

    // ---- the lanes
    logic                    lane_clr, lane_valid, lane_last;
    payload_t                ia[LANES][BLOCK];
    payload_t                iw[LANES][BLOCK];
    scale_t                  sc_a[LANES];
    scale_t                  sc_w[LANES];
    logic signed [ACC_W-1:0] lacc[LANES];
    logic                    lovf[LANES], lnan[LANES], lvalid, lacc_last;
    logic signed [8:0]       p_exp;

    // ---- the accumulator store
    logic                    a_rd_en;
    logic [AW-1:0]           a_rd_addr;
    logic signed [ACC_W-1:0] a_rd_data[LANES];

    forward_seq #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr | clr_seq), .start(start),
        .kb_count(kb_count), .n_count(n_count), .m_count(m_count),
        .ac_base(ac_base), .wc_base(wc_base),
        // THE FORWARD PASS IS 1-D BLOCKING: every stride here is the inference path's own, and `st_mode` is low. A port
        // left unconnected is `z` and not a default (fault 165), and this bench read zeros for that reason.
        .w_swap(w_swap), .wbuf_loaded(32'hFFFF_FFFF), .w_stream(1'b0), .w_nst_in(w_nst_in), .st_mode(1'b0),
        .ac_blk_st('0), .ac_row_st('0), .w_blk_st('0), .w_col_st('0), .ac_grp_st('0), .w_grp_st('0),
        .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
        .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a),
        .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
        .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .acc_last(acc_last), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base(acc_base),
        .busy(busy), .done(done), .fires(fires), .phase(phase), .super_done(super_done));

    lane_array #(.LANES(LANES)) u_lanes (
        .clk(clk), .clr(lane_clr | clr_seq), .in_valid(lane_valid), .in_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w), .p_exp(p_exp),
        .acc(lacc), .ovf(lovf), .nan(lnan),
        .acc_valid(lvalid), .acc_last(lacc_last));

    assign acc_last = lacc_last;

    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(MEM)) u_acc (
        .clk(clk),
        .wr_en(acc_we), .wr_addr(acc_addr), .wr_data(lacc),
        .rd_en(a_rd_en), .rd_addr(a_rd_addr), .rd_data(a_rd_data));

    // THE MEMORY ANSWERS ONE CLOCK AFTER THE ADDRESS, which is what `forward_seq` assumes: the block it fires on clock n+1
    // is the one it addressed on clock n.
    always_ff @(posedge clk) begin
        if (rd_en) begin
            rd_block_a  <= mp_a[rd_addr_a];
            rd_scale_a  <= ms_a[rd_addr_a];
            for (int l = 0; l < LANES; l++) begin
                rd_block_w[l] <= mp_w[rd_addr_w[l]];
                rd_scale_w[l] <= ms_w[rd_addr_w[l]];
            end
        end
    end

    // ---- THE TRACE: the address and the two scales of each fire, one clock behind the read, exactly as the memory is.
    logic [AW-1:0] qa, qw;
    int            tn = 0;
    always_ff @(posedge clk) begin
        if (rd_en) begin
            qa <= rd_addr_a;
            qw <= rd_addr_w[0];
        end
        if (lane_valid && tn < 10) begin
            tn <= tn + 1;
            $display("NOTE fire %0d: a_addr %0d w_addr %0d sa %0d sw %0d a0 %0d w0 %0d",
                     tn, qa, qw, rd_scale_a, rd_scale_w[0], rd_block_a[0], rd_block_w[0][0]);
        end
    end

    // ---- the run
    integer nfail = 0, ncheck = 0, clocks = 0;
    int     wbase;
    always_ff @(posedge clk) if (!clr) clocks <= clocks + 1;

    task automatic load_store(input int c);
        int nb, m, b, n;
        begin
            nb = ck[c] / 16;
            for (m = 0; m < MEM; m++) begin
                for (b = 0; b < BLOCK; b++) begin
                    mp_a[m][b] = '0;
                    mp_w[m][b] = '0;
                end
                ms_a[m] = '0;
                ms_w[m] = '0;
            end
            for (m = 0; m < cm[c]; m++) begin
                for (b = 0; b < nb; b++) begin
                    for (n = 0; n < BLOCK; n++) mp_a[m * nb + b][n] = payload_t'(va[c][m][b*16+n]);
                    ms_a[m * nb + b] = scale_t'(vsa[c][m][b]);
                end
            end
            for (b = 0; b < nb; b++) begin
                for (n = 0; n < cn[c]; n++) begin
                    for (m = 0; m < BLOCK; m++) mp_w[wbase + b * cn[c] + n][m] = payload_t'(vw[c][b*16+m][n]);
                    ms_w[wbase + b * cn[c] + n] = scale_t'(vsw[c][b][n]);
                end
            end
        end
    endtask

    initial begin
        start = 1'b0; clr_seq = 1'b0; a_rd_en = 1'b0; a_rd_addr = '0;
        w_swap = 1'b0; w_nst_in = '0; p_exp = '0;
        kb_count = '0; n_count = '0; m_count = '0; ac_base = '0; wc_base = '0; acc_base = '0;
        #22 clr = 1'b0;
        #20;

        fd = $fopen("tb/vec_dgemm.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_dgemm.txt");
            $finish;
        end
        rc = $fscanf(fd, "%d\n", ncase);
        for (int c = 0; c < ncase; c++) begin
            rc = $fscanf(fd, "%d %d %d %d %d\n", cm[c], ck[c], cn[c], cnb[c], cpe[c]);
            for (int m = 0; m < cm[c]; m++) for (int i = 0; i < ck[c]; i++) rc = $fscanf(fd, "%d", va[c][m][i]);
            for (int m = 0; m < cm[c]; m++) for (int b = 0; b < cnb[c]; b++) rc = $fscanf(fd, "%d", vsa[c][m][b]);
            for (int i = 0; i < ck[c]; i++) for (int n = 0; n < cn[c]; n++) rc = $fscanf(fd, "%d", vw[c][i][n]);
            for (int b = 0; b < cnb[c]; b++) for (int n = 0; n < cn[c]; n++) rc = $fscanf(fd, "%d", vsw[c][b][n]);
            for (int m = 0; m < cm[c]; m++) for (int n = 0; n < cn[c]; n++) rc = $fscanf(fd, "%d", vacc[c][m][n]);
        end
        $fclose(fd);
        if (ncase != NCASE) begin
            $display("FAIL: the fixture holds %0d cases and this bench is built for %0d", ncase, NCASE);
            $finish;
        end

        for (int c = 0; c < NCASE; c++) begin
            wbase = cm[c] * (ck[c] / 16) + 16;      // the weight region starts after every activation block
            load_store(c);
            kb_count = 8'(ck[c] / 16);
            n_count  = 8'(cn[c]);
            m_count  = 8'(cm[c]);
            ac_base  = '0;
            wc_base  = AW'(wbase);
            acc_base = '0;
            p_exp    = cpe[c];
            @(posedge clk);
            start = 1'b1;
            @(posedge clk);
            start = 1'b0;
            for (int t = 0; t < 200000 && !done; t++) @(posedge clk);
            $display("NOTE case %0d fires %0d, the walk needs %0d, clocks %0d",
                     c, fires, cm[c] * (cn[c]/LANES) * (ck[c]/16), clocks);
            for (int t = 0; t < 4; t++) begin
                a_rd_en = 1'b1; a_rd_addr = AW'(t);
                @(posedge clk); a_rd_en = 1'b0; @(posedge clk);
                $display("NOTE case %0d word %0d: %0d %0d %0d %0d", c, t,
                         a_rd_data[0], a_rd_data[1], a_rd_data[2], a_rd_data[3]);
            end
            if (!done) begin
                $display("FAIL: case %0d never finished, %0d fires, phase %0d", c, fires, phase);
                nfail = nfail + 1;
            end

            // ---- read every answer back and compare
            for (int m = 0; m < cm[c]; m++) begin
                for (int n = 0; n < cn[c]; n++) begin
                    a_rd_en = 1'b1;
                    a_rd_addr = AW'((m * cn[c] + n) >> 2);
                    @(posedge clk);
                    a_rd_en = 1'b0;
                    @(posedge clk);
                    ncheck = ncheck + 1;
                    if (a_rd_data[n % LANES] !== ACC_W'(vacc[c][m][n])) begin
                        nfail = nfail + 1;
                        if (nfail <= 8)
                            $display("FAIL: case %0d [%0d][%0d] read %0d, the reference says %0d",
                                     c, m, n, a_rd_data[n % LANES], vacc[c][m][n]);
                    end
                end
            end
        end

        if (nfail == 0)
            $display(" PASS: bwd_walk two backward GEMMs on the forward walker, %0d checks, 0 failures", ncheck);
        else
            $display("FAIL: bwd_walk %0d checks, %0d failures", ncheck, nfail);
        $finish;
    end

endmodule
