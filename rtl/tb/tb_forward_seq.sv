// tb_forward_seq.sv
//
// ONE BUILDING BLOCK: the sequencer's cost in clocks, its order, and its store addresses, at SEVERAL SHAPES.
//
// WHAT THIS BENCH JOINS. `forward_seq` and a memory model with ONE clock of read latency, which is what `tile_mem_bank5`
// is. Every other bench in the tree reaches the sequencer through the engine, where a clock the walk wastes between two
// output elements is invisible: the answers are still correct, only slower. This bench counts clocks.
//
// WHY IT RUNS MORE THAN ONE SHAPE. It first ran ONE shape, four elements of four blocks through two rows, and passed
// while `tb_fwd_engine` and `tb_fwd_model` failed from the first element. A bench that passes where the consumer fails is
// a bench at the wrong size, which is fault 24 of `docs/rtl-plan.md` in its exact form. So the bench walks five shapes,
// from the smallest the engine ever runs to the shape of the first layer of the fixture, and each shape checks:
//
//   the number of blocks fired                    every block of the walk, once
//   the activations and weights, in order         element by element, block by block
//   the marker on the last block of each element  once per element, and nowhere else
//   the accumulator words written                 one per element, in order, at the word the element lands in
//   the clocks from start to done                 blocks + one clock of fill + six clocks of lane
//
// THE LAST LINE IS THE COST. A walk that reads every clock spends one clock per block, one clock for the first block to
// arrive, and six clocks for the last answer to reach the store. A walk that stops reading on the closing block of an
// element and starts again on the first block of the next one spends one EXTRA clock per element after the first, which is
// the `1.0000 x (N/4)` term that `docs/rtl-plan.md` 5.63 measured on silicon at twenty shapes and named the read fill
// clock. Measured on that design: sixteeen blocks in four elements took 26 clocks. On this one: 23.
//
// WHY THE MEMORY IS A MODEL AND NOT THE BLOCK. The bench must count clocks and not block RAM. The model answers in one
// clock, like the real one, and it puts the address on the payload so the bench sees WHICH block each fire used without
// trusting the sequencer to tell it.
`timescale 1ns/1ps

module tb_forward_seq
  import fpg4_pkg::*;
();

    localparam int unsigned LANES = 4;
    localparam int unsigned AW    = 10;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic [7:0] kb_count = 8'd4, n_count = 8'd8, m_count = 8'd2;
    logic [AW-1:0] ac_base = '0, wc_base = 8'd128, acc_base = '0;
    logic w_stream = 1'b0;

    logic          rd_en;
    logic [AW-1:0] rd_addr_a;
    logic [AW-1:0] rd_addr_w [LANES];
    payload_t      rd_block_a [BLOCK];
    payload_t      rd_block_w [LANES][BLOCK];
    scale_t        rd_scale_a, rd_scale_w [LANES];

    logic          lane_clr, lane_valid, lane_last;
    payload_t      ia [LANES][BLOCK];
    payload_t      iw [LANES][BLOCK];
    scale_t        sc_a [LANES], sc_w [LANES];
    logic          acc_last = 1'b0;
    logic          acc_we;
    logic [AW-1:0] acc_addr;
    logic          busy, done;
    logic [7:0]    fires;
    logic [2:0]    phase;
    logic          super_done;

    forward_seq #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start), .kb_count(kb_count), .n_count(n_count), .m_count(m_count),
        .ac_base(ac_base), .wc_base(wc_base),
        .w_swap(1'b0), .w_stream(w_stream), .wbuf_loaded(32'hFFFF_FFFF), .w_nst_in('0), .st_mode(1'b0), .ac_blk_st('0), .ac_row_st('0),
        .w_blk_st('0), .w_col_st('0), .ac_grp_st('0), .w_grp_st('0),
        .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
        .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a),
        .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
        .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .acc_last(acc_last), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base(acc_base),
        .busy(busy), .done(done), .fires(fires), .phase(phase), .super_done(super_done)
    );

    // ---------------------------------------------------------------- the memory model, one clock of read latency
    logic [AW-1:0] m_a = '0;                 // the address of the block on the wires right now
    logic [AW-1:0] m_w [LANES];              // the four weight addresses of the block on the wires right now

    always_ff @(posedge clk) begin
        if (rd_en) begin
            m_a <= rd_addr_a;
            for (int k = 0; k < LANES; k++) m_w[k] <= rd_addr_w[k];
            for (int i = 0; i < BLOCK; i++) begin
                rd_block_a[i] <= payload_t'(4'(rd_addr_a[3:0]) + 4'(i));
                for (int k = 0; k < LANES; k++) begin
                    rd_block_w[k][i] <= payload_t'(4'(rd_addr_w[k][3:0]) + 4'(i));
                end
            end
            rd_scale_a <= scale_t'(8'd1 + 8'(rd_addr_a));
            for (int k = 0; k < LANES; k++) rd_scale_w[k] <= scale_t'(8'd1 + 8'(rd_addr_w[k]));
        end
    end

    // ---------------------------------------------------------------- the recorders, cleared per shape
    localparam int unsigned MAXFIRE = 4096;
    logic rst_cnt = 1'b0;
    int   fire_n, we_n, busy_n;
    logic [AW-1:0] rec_a [MAXFIRE];
    logic [AW-1:0] rec_w [LANES][MAXFIRE];
    logic          rec_last [MAXFIRE];
    logic [AW-1:0] wrote_at [MAXFIRE];

    always_ff @(posedge clk) begin
        if (rst_cnt) begin
            fire_n <= 0;
            we_n   <= 0;
            busy_n <= 0;
        end else begin
            if (lane_valid && fire_n < MAXFIRE) begin
                rec_a[fire_n]    <= m_a;
                for (int k = 0; k < LANES; k++) rec_w[k][fire_n] <= m_w[k];
                rec_last[fire_n] <= lane_last;
                fire_n++;
            end
            if (acc_we && we_n < MAXFIRE) begin
                wrote_at[we_n] <= acc_addr;
                we_n++;
            end
            if (busy) busy_n++;
        end
    end

    // THE LANE'S SEVEN STAGES, modelled here as a delay of the marker, because the engine hands `acc_last` back seven
    // clocks after the closing valid. The bench is not testing the lane; it is testing that the sequencer's write enable
    // arrives seven clocks after the marker it raised.
    localparam int unsigned LANE_STAGES = 7;
    logic [LANE_STAGES-1:0] last_pipe = '0;
    always_ff @(posedge clk) last_pipe <= { last_pipe[LANE_STAGES-2:0], lane_last };
    always_comb acc_last = last_pipe[LANE_STAGES-1];

    int checks = 0, fails = 0;
    task automatic check(input bit ok, input string what);
        checks++;
        if (!ok) begin
            fails++;
            $display("FAIL: FORWARD_SEQ: %s", what);
        end
    endtask

    // ---------------------------------------------------------------- one shape
    task automatic run_case(input int kb_c, input int n_c, input int m_c);
        automatic int elem_n = m_c * n_c / LANES;      // output elements in the walk
        automatic int block_n = elem_n * kb_c;         // blocks in the walk
        automatic int expect_w;
        automatic int e, kb, m, n0;
        automatic bit ok;

        $display("INFO: FORWARD_SEQ case kb %0d n %0d m %0d, %0d elements, %0d blocks", kb_c, n_c, m_c, elem_n, block_n);

        // ---- reset the walk and the recorders, then set the shape
        w_stream = 1'b0;
        kb_count = 8'(kb_c); n_count = 8'(n_c); m_count = 8'(m_c);
        clr = 1'b1; rst_cnt = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0; rst_cnt = 1'b0;
        repeat (2) @(negedge clk);

        // ---- one start
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        fork : guard
            begin
                wait (done === 1'b1);
                disable guard;
            end
            begin
                repeat (block_n * 4 + 400) @(negedge clk);
                check(1'b0, $sformatf("case kb %0d n %0d m %0d never finished: fires %0d busy %0b", kb_c, n_c, m_c, fires, busy));
                disable guard;
            end
        join
        repeat (2) @(negedge clk);

        // ---- every block fired once, in order
        check(fire_n == block_n, $sformatf("case kb %0d n %0d m %0d fired %0d blocks, the walk has %0d", kb_c, n_c, m_c, fire_n, block_n));
        for (e = 0; e < elem_n; e++) begin
            m  = (e * LANES) / n_c;
            n0 = (e * LANES) % n_c;
            for (kb = 0; kb < kb_c; kb++) begin
                automatic int i = e * kb_c + kb;
                if (i < fire_n) begin
                    expect_w = 128 + kb * n_c + n0;
                    ok = (rec_a[i] == AW'(m * kb_c + kb));
                    check(ok, $sformatf("case kb %0d n %0d m %0d fire %0d activation %0d, expected %0d",
                                        kb_c, n_c, m_c, i, rec_a[i], m * kb_c + kb));
                    ok = (rec_w[0][i] == AW'(expect_w));
                    check(ok, $sformatf("case kb %0d n %0d m %0d fire %0d weight %0d, expected %0d",
                                        kb_c, n_c, m_c, i, rec_w[0][i], expect_w));
                    ok = (rec_last[i] == (kb == kb_c - 1));
                    check(ok, $sformatf("case kb %0d n %0d m %0d fire %0d marker %0b, expected %0b",
                                        kb_c, n_c, m_c, i, rec_last[i], kb == kb_c - 1));
                end
            end
        end

        // ---- one store write per element, in order, at the word the element lands in
        check(we_n == elem_n, $sformatf("case kb %0d n %0d m %0d wrote %0d words, the walk has %0d elements", kb_c, n_c, m_c, we_n, elem_n));
        for (e = 0; e < elem_n; e++) begin
            m  = (e * LANES) / n_c;
            n0 = (e * LANES) % n_c;
            if (e < we_n) begin
                ok = (wrote_at[e] == AW'((m * n_c + n0) / LANES));
                check(ok, $sformatf("case kb %0d n %0d m %0d write %0d landed at %0d, expected %0d",
                                    kb_c, n_c, m_c, e, wrote_at[e], (m * n_c + n0) / LANES));
            end
        end

        // ---- THE COST: one clock per block, one for the fill, six for the lane, and nothing else
        check(busy_n == block_n + 8, $sformatf("case kb %0d n %0d m %0d took %0d clocks, and %0d blocks with one of fill and seven of lane is %0d",
                                               kb_c, n_c, m_c, busy_n, block_n, block_n + 7));
        $display("INFO: FORWARD_SEQ case kb %0d n %0d m %0d: %0d clocks, %0d fires, %0d words", kb_c, n_c, m_c, busy_n, fire_n, we_n);
    endtask

    // ---------------------------------------------------------------- the batched streamed-weight walk
    // N0 OUTER, M INNER, weights in a compact two-buffer window. The walk visits group g, then image m, then block kb.
    // The weight address is `wc_base + (g&1)*kb*4 + kb*4 + lane`; the activation address is `m*kb + kb`; the answer word
    // is `base + m*(n/4) + g`.
    task automatic run_batch_case(input int kb_c, input int n_c, input int m_c);
        automatic int groups = n_c / LANES;
        automatic int block_n = groups * m_c * kb_c;
        automatic int elem_n = groups * m_c;
        automatic int expect_w, p, par, qq;
        automatic int g, m, kb, idx, e;
        automatic bit ok;

        $display("INFO: FORWARD_SEQ batch kb %0d n %0d m %0d, %0d groups, %0d blocks", kb_c, n_c, m_c, groups, block_n);

        w_stream = 1'b1;
        kb_count = 8'(kb_c); n_count = 8'(n_c); m_count = 8'(m_c);
        clr = 1'b1; rst_cnt = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0; rst_cnt = 1'b0;
        repeat (2) @(negedge clk);

        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        fork : guard
            begin
                wait (done === 1'b1);
                disable guard;
            end
            begin
                repeat (block_n * 4 + 400) @(negedge clk);
                check(1'b0, $sformatf("batch kb %0d n %0d m %0d never finished: fires %0d busy %0b", kb_c, n_c, m_c, fires, busy));
                disable guard;
            end
        join
        repeat (2) @(negedge clk);

        check(fire_n == block_n, $sformatf("batch kb %0d n %0d m %0d fired %0d blocks, the walk has %0d", kb_c, n_c, m_c, fire_n, block_n));
        for (g = 0; g < groups; g++) begin
            par = (g / (16 / LANES)) % 2;
            qq  = g % (16 / LANES);
            for (m = 0; m < m_c; m++) begin
                for (kb = 0; kb < kb_c; kb++) begin
                    idx = ((g * m_c + m) * kb_c) + kb;
                    if (idx < fire_n) begin
                        expect_w = (par * 256) + (qq * 64) + kb;
                        ok = (rec_a[idx] == AW'(m * kb_c + kb));
                        check(ok, $sformatf("batch kb %0d n %0d m %0d fire %0d group %0d img %0d kb %0d activation %0d, expected %0d",
                                            kb_c, n_c, m_c, idx, g, m, kb, rec_a[idx], m * kb_c + kb));
                        for (int k = 0; k < LANES; k++) begin
                            ok = (rec_w[k][idx] == AW'(expect_w));
                            check(ok, $sformatf("batch kb %0d n %0d m %0d fire %0d lane %0d weight %0d, expected %0d",
                                                kb_c, n_c, m_c, idx, k, rec_w[k][idx], expect_w));
                        end
                        ok = (rec_last[idx] == (kb == kb_c - 1));
                        check(ok, $sformatf("batch kb %0d n %0d m %0d fire %0d marker %0b, expected %0b",
                                            kb_c, n_c, m_c, idx, rec_last[idx], kb == kb_c - 1));
                    end
                end
            end
        end
        check(we_n == elem_n, $sformatf("batch kb %0d n %0d m %0d wrote %0d words, the walk has %0d elements", kb_c, n_c, m_c, we_n, elem_n));
        for (g = 0; g < groups; g++) begin
            for (m = 0; m < m_c; m++) begin
                e = g * m_c + m;
                if (e < we_n) begin
                    ok = (wrote_at[e] == AW'(m * groups + g));
                    check(ok, $sformatf("batch kb %0d n %0d m %0d write %0d landed at %0d, expected %0d",
                                        kb_c, n_c, m_c, e, wrote_at[e], m * groups + g));
                end
            end
        end
        check(busy_n == block_n + 8, $sformatf("batch kb %0d n %0d m %0d took %0d clocks, and %0d blocks with one of fill and seven of lane is %0d",
                                               kb_c, n_c, m_c, busy_n, block_n, block_n + 7));
        $display("INFO: FORWARD_SEQ batch kb %0d n %0d m %0d: %0d clocks, %0d fires, %0d words", kb_c, n_c, m_c, busy_n, fire_n, we_n);
    endtask

    initial begin
        repeat (2) @(negedge clk);
        // THE SMALLEST, then the shapes the engine actually runs: a short reduction, a long one, a row of many elements,
        // and the first layer of the fixture at 49 blocks and 64 outputs in one row.
        run_case(2,  8, 3);
        run_case(4,  8, 2);
        run_case(4, 64, 1);
        run_case(49, 8, 1);
        run_case(49, 64, 1);
        // THE BATCHED STREAMED-WEIGHT WALK
        run_batch_case(2, 8, 2);
        run_batch_case(3, 8, 4);
        run_batch_case(4, 12, 3);
        run_batch_case(2, 32, 2);

        if (fails == 0) begin
            // THE LEADING SPACE IS THE HOUSE STYLE AND IT IS LOAD BEARING: `gate.bat` looks for the string " PASS: " to
            // prove a bench reached its summary, so a summary without it fails the gate while the bench passes.
            $display(" PASS: FORWARD_SEQ five shapes and four batch shapes, order and words and clocks exact, %0d checks", checks);
        end else begin
            $display("Fatal: FORWARD_SEQ: %0d of %0d checks failed", fails, checks);
        end
        $finish;
    end

endmodule
