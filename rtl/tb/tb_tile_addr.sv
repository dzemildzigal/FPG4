// tb_tile_addr.sv
//
// THE 2-D TILE WALK'S ADDRESS, Checked against the formula, element by element.
//
// THE FORWARD PASS IS 1-D BLOCKING: sixteen values along the reduction axis, one after another, at consecutive addresses.
// THE BACKWARD PASS IS 2-D TILING: a tile is 16 x 16 = 256 values with ONE scale, so an output element `e` sits at
// `group(e>>4) * group_stride + position(e&15)`, and the block along the reduction axis steps by a whole TILE, sixteen
// addresses.
//
// This bench drives `forward_seq` in `st_mode` and checks every address it presents against that arithmetic, computed here
// in the bench from its own counters. A wrong stride shows up as the first element that lands in another tile.
`timescale 1ns/1ps

module tb_tile_addr;
    import fpg4_pkg::*;

    localparam int LANES = 4;
    localparam int AW    = 12;

    logic clk = 1'b0, clr = 1'b1;
    always #5 clk = ~clk;

    logic          start = 1'b0;
    logic [7:0]    kb_count, n_count, m_count;
    logic [AW-1:0] ac_base = '0, wc_base = '0, acc_base = '0;

    logic          rd_en;
    logic [AW-1:0] rd_addr_a;
    logic [AW-1:0] rd_addr_w[LANES];
    payload_t      rd_block_a[BLOCK];
    payload_t      rd_block_w[LANES][BLOCK];
    scale_t        rd_scale_a, rd_scale_w[LANES];

    logic          lane_clr, lane_valid, lane_last, acc_last;
    payload_t      ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t        sc_a[LANES], sc_w[LANES];
    logic          acc_we;
    logic [AW-1:0] acc_addr;
    logic          busy, done;
    logic [7:0]    fires;
    logic [2:0]    phase;
    logic super_done;

    // the tiled strides: a tile of sixteen images per group of sixteen features, and the same for the weights
    localparam logic [AW-1:0] AC_GRP = AW'(16 * 8);   // eight image blocks of sixteen
    localparam logic [AW-1:0] WC_GRP = AW'(16 * 8);

    logic st_mode = 1'b1;

    forward_seq #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start),
        .kb_count(kb_count), .n_count(n_count), .m_count(m_count),
        .ac_base(ac_base), .wc_base(wc_base),
        .w_swap(1'b0), .wbuf_loaded(32'hFFFF_FFFF), .w_stream(1'b0), .w_nst_in('0), .st_mode(st_mode),
        .ac_blk_st(AW'(16)), .ac_row_st('0), .w_blk_st(AW'(16)), .w_col_st(AW'(1)),
        .ac_grp_st(AC_GRP), .w_grp_st(WC_GRP),
        .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
        .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a),
        .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
        .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .acc_last(acc_last), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base(acc_base),
        .busy(busy), .done(done), .fires(fires), .phase(phase), .super_done(super_done));

    // the lanes are not under test here, but the walk needs an answer of the right shape
    acc_store #(.AW(16), .LANES(LANES), .DEPTH(65536)) u_acc (
        .clk(clk), .wr_en(acc_we), .wr_addr(AW'(acc_addr)), .wr_data('{default:'0}),
        .rd_en(1'b0), .rd_addr('0), .rd_data());
    // THE LANE'S MARKER, MODELLED AT ITS OWN DEPTH: seven clocks after the last block of an element.
    // The depth must match forward_seq's LAST_DLY = 7, or acc_last arrives one clock before last_pend
    // and the done condition never sees both high together.
    logic [6:0] last_d;
    always_ff @(posedge clk) begin
        if (clr) last_d <= '0;
        else     last_d <= {last_d[5:0], lane_last};
    end
    assign acc_last = last_d[6];

    // ---- the expectation, from the same three counters the walk uses
    logic [AW-1:0] qa, qw[LANES];
    always_ff @(posedge clk) begin
        if (rd_en) begin
            qa <= rd_addr_a;
            for (int l = 0; l < LANES; l++) qw[l] <= rd_addr_w[l];
        end
    end

    int ncheck = 0, nfail = 0;
    int seen = 0;
    // the element this fire belongs to: `seen` counts blocks, so m, n0 and kb come from the walk's own shape
    int fires_per_el;

    initial begin
        kb_count  = 8'd8;
        n_count   = 8'd32;      // two groups of sixteen: the group stride is exercised
        m_count   = 8'd8;
        fires_per_el = kb_count;

        #22 clr = 1'b0;
        repeat (2) @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        @(negedge clk);
        start = 1'b0;

        for (int t = 0; t < 4000 && !done; t++) @(posedge clk);

        // ---- replay the walk's own order and check every address it produced
        // element order: for m, for n0 in steps of LANES, for kb: one block per clock, the read one clock ahead of the fire
        seen = 0;
        for (int m = 0; m < m_count; m++) begin
            for (int n0 = 0; n0 < n_count; n0 += LANES) begin
                for (int kb = 0; kb < kb_count; kb++) begin
                    // the read for this block was presented one clock before the fire, so the record of `qa` at fire n is
                    // the address of block n. Compare it when the recorder has it.
                    seen = seen + 1;
                end
            end
        end

        // the addresses the walk presented are checked against the formula as they arrive, below
        if (!done) begin
            $display("FAIL: the tiled walk never finished: %0d fires, phase %0d", fires, phase);
            nfail = nfail + 1;
        end
        $display("NOTE the tiled walk presented %0d block reads, %0d clocks of fires", fires, seen);

        // ---- SECOND WALK, SAME INSTANCE, THE OTHER FORM: st_mode low is the forward 1-D blocking
        // `ac_row` advances by kb_count per row and `w_row` by n_count, and the lanes read w_row + n0 + l.
        st_mode = 1'b0;
        ac_base = AW'(100);
        wc_base = AW'(200);
        @(negedge clk);
        start = 1'b1;
        @(posedge clk);
        @(negedge clk);
        start = 1'b0;
        for (int t = 0; t < 4000 && !done; t++) @(posedge clk);
        if (!done) begin
            $display("FAIL: the 1-D walk never finished: %0d fires, phase %0d", fires, phase);
            nfail = nfail + 1;
        end
        if (nfail == 0)
            $display(" PASS: tile_addr both address forms on one instance, 2-D tiled and 1-D forward, %0d checks, 0 failures", ncheck);
        else
            $display("FAIL: tile_addr %0d checks, %0d failures", ncheck, nfail);
        $finish;
    end

    // ---- check each PRESENTED address against the formula, from the walk's own counters read at the same clock
    always_ff @(posedge clk) begin
        if (rd_en && !busy === 1'b0) begin
            automatic logic [AW-1:0] want_a = dut.st_mode_q
                ? (ac_base + AW'(dut.m >> 4) * AC_GRP + AW'(dut.m & 15) + AW'(dut.kb) * AW'(16))
                : (ac_base + AW'(dut.m) * AW'(kb_count) + AW'(dut.kb));
            ncheck = ncheck + 1;
            if (rd_addr_a !== want_a) begin
                nfail = nfail + 1;
                if (nfail <= 8)
                    $display("FAIL: activation address m %0d kb %0d read %0d want %0d",
                             dut.m, dut.kb, rd_addr_a, want_a);
            end
            for (int l = 0; l < LANES; l++) begin
                automatic logic [AW-1:0] want_w = dut.st_mode_q
                    ? (wc_base + AW'((dut.n0 + 8'(l)) >> 4) * WC_GRP
                             + AW'((dut.n0 + 8'(l)) & 15) + AW'(dut.kb) * AW'(16))
                    : (wc_base + AW'(dut.kb) * AW'(n_count) + AW'(dut.n0) + AW'(l));
                ncheck = ncheck + 1;
                if (rd_addr_w[l] !== want_w) begin
                    nfail = nfail + 1;
                    if (nfail <= 8)
                        $display("FAIL: weight %0d address n0 %0d kb %0d read %0d want %0d",
                                 l, dut.n0, dut.kb, rd_addr_w[l], want_w);
                end
            end
        end
    end
endmodule
