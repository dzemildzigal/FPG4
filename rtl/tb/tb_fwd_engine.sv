// tb/tb_fwd_engine.sv
//
// The gate for the whole forward engine: descriptor, sequencer, lanes, accumulator store, bias, output path.
//
// THE EXPECTED NUMBERS COME FROM PYTHON AND NOWHERE ELSE. python/fwd_vectors.py computes the accumulators with
// block_gemm, the same module the lane was gated against, and adds the bias in the same order this bench reads it
// back. The bench drives no arithmetic of its own.
//
// THE ORDER OF A RUN, and it is the order the processing system will use:
//   1  the store arrives as a byte stream through the bridge, seventeen beats per block
//   2  the bias is written four elements per address
//   3  the descriptor is set and `start` is pulsed
//   4  `done` says the accumulators are in the store
//   5  `o_req` reads six addresses back, four elements at a time
`timescale 1ns/1ps

module tb_fwd_engine
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_fwd.txt", parameter string STO = "tb/vec_fwd_store.txt",
  parameter string NAME = "FWD_ENGINE");

  // THE LAYER POINT IS A DATAPATH PARAMETER AND THE LANE IS BUILT AT IT. The engine carries P_EXP as a parameter
  // because the lane needs it wired into its barrel shift, and a case computed at one point and run at another
  // answers zero. The vector file states the point it was computed at.
  localparam int unsigned AW    = 10;   // the model needs 810 weight blocks plus 49 activation blocks
  localparam int unsigned DEPTH = 1024;
  localparam int unsigned LANES = 4;
  localparam int unsigned WIN_ONE = 1;   // the bench window is one block, so each run moves the base by one

  logic                      clk = 1'b0;
  logic                      clr = 1'b1;
  logic                      s_valid = 1'b0;
  payload_t                  s_block[BLOCK];
  scale_t                    s_scale = '0;
  logic                      s_ready;
  logic [AW-1:0]             base_addr = '0;
  logic [31:0]               words_loaded;

  logic [7:0]                d_kb = '0, d_n = '0, d_m = '0;
  logic [AW-1:0]             d_ac_base = '0, d_wc_base = '0;
  logic [15:0]               d_img_n = 16'd1;
  // TWO ACCUMULATOR WORDS PER IMAGE IN THE BENCH, so the second automatic run must write words two and three.
  logic [AW-1:0]             acc_words = 10'd8;   // one image uses six words here, so eight clears it
  logic [31:0]               acc_stats_dbg;
  int                        maxaddr_p3 = 0;
  // ONE CLOCK PER FINISHED RUN. The ring releases a window on this signal, so a single start that runs two images must
  // raise it twice, and it must raise it once for a single image. Declared BEFORE the instance, because a name first
  // used in a port connection becomes an implicit net and the later declaration is then a redeclaration.
  logic                      run_done;
  logic [AW-1:0]             ac_base_dbg;
  // THE BASE EVERY RUN ACTUALLY USED, recorded at the clock the run starts. A run that starts one clock early reads the
  // previous window, and this is the only signal in the design that shows it.
  logic [AW-1:0]             run_base [0:7];
  int                        run_count = 0;
  logic                      busy_d = 1'b0;
  int                        run_pulses = 0;
  logic                      start = 1'b0;
  logic                      busy, done;

  logic                      bw_en = 1'b0;
  logic [AW-1:0]             bw_addr = '0;
  logic signed [ACC_W-1:0]   bw_data[LANES];

  logic                      o_req = 1'b0;
  logic [AW-1:0]             o_addr = '0;
  logic                      o_valid;
  logic [AW-1:0]             o_addr_out;
  logic signed [ACC_W-1:0]   o_data[LANES];
  logic [7:0]                fires;
  logic [31:0]               fires32;
  logic [31:0]               wr_pulses;
  logic [31:0]               bridge_bytes;
  logic [2:0]                phase_dbg;
  logic [31:0]               busy_cycles;
  logic                      acc_we_seen;
  int                        acc_writes = 0;
  int                        M_ELEM = 3, groups_dbg = 2;

  // EVERY WRITE, ON THE RECORD. The address and the four lane values at the clock the write happens.
  logic signed [ACC_W-1:0] wr_snap[LANES] = '{default: '0};
  always @(posedge clk) if (dut.u_train.u_step.u_stage.u_core.acc_we) begin
    for (int k = 0; k < LANES; k++) wr_snap[k] <= dut.u_train.u_step.u_stage.u_core.acc[k];
  end
  always @(negedge clk) if (dut.u_train.u_step.u_stage.u_core.acc_we) begin
    $display("NOTE %s WRITE addr %0d = %0d %0d %0d %0d at %0t",
             NAME, dut.u_train.u_step.u_stage.u_core.acc_addr, wr_snap[0], wr_snap[1], wr_snap[2], wr_snap[3], $time);
    $fflush();
  end

  // ---------------------------------------------------------------- the encoder, added 2026-12-04
  logic                      enc_en = 1'b0, enc_up = 1'b0;
  logic [AW-1:0]             enc_base = '0;
  logic [31:0]               enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
  logic                      enc_pend_w;
  logic [AW-1:0]             dbg_addr = '0;
  logic                      dbg_req = 1'b0;
  logic [71:0]               dbg_word;

  // THE REFERENCE ENCODER. A second copy of the same block, fed by hand with the sixteen values the way out produced, in
  // the order the collector gathered them. Its answer is compared with the word that landed in the tile memory. That
  // separates two questions: the encoder's arithmetic is proven against Python by `tb_enc_block`, and what is proven here
  // is the wiring, the gather order and the write.
  logic signed [ACC_W-1:0]   ref_v[BLOCK];
  // THE REFERENCE ENCODER TAKES MAGNITUDES AND SIGNS, the same pair the collector hands the real one.
  logic        [ACC_W-1:0]   ref_vm[BLOCK];
  logic                      ref_vs[BLOCK];
  logic signed [ACC_W-1:0]   ref_amax;
  logic                      ref_amax_ok = 1'b1, ref_amax_take;
  payload_t                  ref_p[BLOCK];
  scale_t                    ref_scale;
  logic                      ref_clip, ref_start = 1'b0, ref_done;

  localparam logic signed [8:0] P_EXP_CASE = 9'sd40;   // the point python/fwd_vectors.py computed at

  enc_block #(.FMT(SCALE_UE6M2), .LANES(BLOCK)) u_ref (
      .clk(clk), .clr(clr), .p_exp(P_EXP_CASE), .start(ref_start), .up(enc_up), .v(ref_vm), .vs(ref_vs),
      .amax(ref_amax), .amax_ok(ref_amax_ok), .amax_take(ref_amax_take),
      .p(ref_p), .scale(ref_scale), .clip(ref_clip), .nan(), .done(ref_done));
  // THE MAXIMUM THE COLLECTOR WOULD HAVE SENT. The reference encoder no longer measures anything, so the bench computes
  // the same number from the same sixteen values the engine's collector gathered. `ref_amax_ok` is tied high because
  // this bench proves the wiring and the gather order, and `tb_enc_block` proves the waiting.
  always_comb begin
      logic [ACC_W-1:0] w, m;
      w = '0;
      for (int i = 0; i < BLOCK; i++) begin
          m = ref_v[i][ACC_W-1] ? (~ref_v[i] + 48'd1) : ref_v[i];
          if (m > w) w = m;
      end
      ref_amax = w;
  end

  logic [AW-1:0] acc_base_w;   // where the engine says this image's answers are
  logic          acc_over_w;

  fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) dut (
      .clk(clk), .clr(clr), .s_valid(s_valid), .s_block(s_block), .s_scale(s_scale), .s_ready(s_ready), .base_addr(base_addr),
      .words_loaded(words_loaded), .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base),
      .d_wc_base(d_wc_base), .d_p_exp(P_EXP_CASE), .d_p_next(P_EXP_CASE), .d_img_n(d_img_n), .run_done(run_done), .d_acc_words(acc_words),
      .acc_base_o(acc_base_w), .acc_over(acc_over_w),
      // THE LAYER WALK IS OFF IN THIS BENCH, and it has to be NAMED OFF. An unconnected input port reads X, and an X on
      // `quiet` or on `desc_last` would show up as a mysterious stall rather than as a missing connection.
      .model_en(1'b0), .desc_last(1'b0), .d_bias_base('0), .quiet(1'b1), .img_done(), .mlayer(), .stall(),
      .start(start), .busy(busy), .done(done), .bw_en(bw_en), .bw_addr(bw_addr),
      // THE ACTIVATION IS OFF IN THIS BENCH, AND THE VECTORS ARE PRE ACTIVATION VALUES. Build 58 added the port and
      // this instance never named it, so it floated. Naming it zero says which personality the bench is testing.
      .relu_en(1'b0),
      // ONE IMAGE HERE, SO THE ADDRESS INSIDE THE IMAGE IS THE ADDRESS. Leaving this port open made the bias read address
      // unknown and every element of the answer came back as x: the port is new, and an unconnected input is not a default,
      // it is a hole.
      .bw_data(bw_data), .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr), .o_valid(o_valid),
      .o_addr_out(o_addr_out),
      .o_data(o_data), .fires(fires), .acc_we_seen(acc_we_seen),
      .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base), .enc_blocks(enc_blocks), .enc_clips(enc_clips),
      .enc_drops(enc_drops), .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_pend(enc_pend_w),
      // the read back ports: the bench drives the debug request and reads the store word back
      .dbg_addr(dbg_addr), .dbg_req(dbg_req), .dbg_word(dbg_word), .raw_acc(), .fires32(fires32), .acc_stats(acc_stats_dbg), .busy_cycles(busy_cycles),
      .wr_pulses(wr_pulses), .first_fire(), .bridge_bytes(bridge_bytes), .tick_eng(), .phase(phase_dbg),
      // the ring is disabled in this bench: zero windows means the bridge free runs, which is a store load
      // WIN_N IS ZERO ON PURPOSE. The ring is off, so the credit gate is bypassed and the bench can drive the bytes
      // itself. WIN_BLK is one block, so the automatic second run must move the activation base by exactly one.
      .win_base('0), .win_blk(AW'(1)), .win_n(5'd0), .win_start(1'b0),
      .win_credits(), .win_w(), .win_bcnt(), .ac_base_dbg(ac_base_dbg), .wait_cycles(),
      .idle_cycles(), .noreq_cycles(), .tick32(), .last_run_at(), .done_at());

  always @(posedge clk) if (acc_we_seen) acc_writes++;

  always @(posedge clk) if (run_done) run_pulses++;

  // A TRACE ON CHANGE ONLY. Every run edge and every change of busy, so the restart sequence is visible without
  // thousands of identical lines.
  logic trace_on = 1'b0;
  initial if ($test$plusargs("trace")) trace_on = 1'b1;
  logic busy_dd = 1'b0;
  always @(negedge clk) begin
    if (trace_on && (run_done || busy !== busy_dd)) begin
      $display("TRACE busy %b done %b run_done %b base %0d pulses %0d t=%0t",
               busy, done, run_done, ac_base_dbg, run_pulses, $time);
    end
    busy_dd <= busy;
  end

  // EVERY RUN'S BASE IS RECORDED AT THE CLOCK IT STARTS. This is the check that the automatic run needed and did not
  // have: the second run started one clock too early, latched the first run's window, and every count in the bench was
  // still correct, so the gate passed a broken machine.
  always @(posedge clk) begin
    busy_d <= busy;
    if (busy && !busy_d) begin
      if (run_count < 8) run_base[run_count] = ac_base_dbg;
      run_count++;
    end
  end

  // O_VALID IS A ONE CLOCK PULSE THREE CLOCKS AFTER THE REQUEST. The bench used to sample it six clocks later and
  // therefore never saw it, which produced "no o_valid" on every address while the data was correct. This latch
  // remembers that it arrived and the address it came with.
  logic seen_valid = 1'b0;
  logic [7:0] seen_addr = '0;
  always @(posedge clk) if (o_valid) begin
    seen_valid <= 1'b1;
    seen_addr  <= o_addr_out;
  end

  always #5 clk = ~clk;

  // TEMPORARY: every accumulator write and every hold, so a stall shows itself.
  always @(posedge clk) begin
    if (dut.u_train.u_step.u_stage.u_core.acc_we)
      $display("NOTE %s acc_we at %0t kb %0d n0 %0d m %0d last_pend %b addr %0d",
               NAME, $time, dut.u_train.u_step.u_stage.u_core.u_seq.kb, dut.u_train.u_step.u_stage.u_core.u_seq.n0, dut.u_train.u_step.u_stage.u_core.u_seq.m, dut.u_train.u_step.u_stage.u_core.u_seq.last_pend,
               dut.u_train.u_step.u_stage.u_core.acc_addr);
    if (dut.u_train.u_step.u_stage.u_core.lane_valid)
      $display("NOTE %s fire at %0t kb %0d n0 %0d m %0d | a0 %02x w0 %02x sca %02x scw %02x | acc %0d | rd_en %b addr_a %0d addr_w0 %0d",
               NAME, $time, dut.u_train.u_step.u_stage.u_core.u_seq.kb, dut.u_train.u_step.u_stage.u_core.u_seq.n0, dut.u_train.u_step.u_stage.u_core.u_seq.m,
               dut.u_train.u_step.u_stage.u_core.ia[0][0], dut.u_train.u_step.u_stage.u_core.iw[0][0], dut.u_train.u_step.u_stage.u_core.sc_a[0], dut.u_train.u_step.u_stage.u_core.sc_w[0], dut.u_train.u_step.u_stage.u_core.acc[0],
               dut.u_train.u_step.u_stage.u_core.rd_en, dut.u_train.u_step.u_stage.u_core.rd_addr_a, dut.u_train.u_step.u_stage.u_core.rd_addr_w[0]);
  end

  // THE GLOBAL WATCHDOG. A testbench that waits on a handshake with no bound hangs instead of failing, and a hang
  // costs a whole run and looks like a slow machine. This ends the run at 500,000 clocks and prints nothing more,
  // so the last NOTE line of the log names the phase that stuck.
  initial begin
    #5000000;
    $display("FAIL %s: GLOBAL WATCHDOG fired at %0t, the last NOTE line names the stuck phase", NAME, $time);
    $fflush();
    $fatal(1, "%s: watchdog", NAME);
  end

  task automatic marker(input string what);
    $display("NOTE %s %s at %0t", NAME, what, $time);
    $fflush();
  endtask

  int checks = 0, fails = 0;
  int fires_p3 = 0, busy_p3 = 0, accw_p3 = 0, runs_p3 = 0, rc_p3 = 0;
  int fd, n;
  int m_i, n_i;
  logic signed [ACC_W-1:0] want;

  task automatic fail(input string what);
    fails++;
    if (fails <= 10) $display("FAIL %s: %s", NAME, what);
  endtask

  initial begin
    for (int k = 0; k < LANES; k++) bw_data[k] = '0;

    // ------------------------------------------------------------------ 1 the store
    fd = $fopen(STO, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s", NAME, STO);
    n = 0;
    repeat (3) @(negedge clk);
    clr = 1'b0;
    begin : load_store
      int a, sc, pv [BLOCK];
      int nblocks = 0;
      while (!$feof(fd)) begin
        if (nblocks > 4000) $fatal(1, "%s: the store file ran away", NAME);
        n = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                    a, sc, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
                    pv[8], pv[9], pv[10], pv[11], pv[12], pv[13], pv[14], pv[15]);
        if (n == 18) begin
          nblocks++;
          if (a != nblocks - 1) begin
            $display("FAIL %s: the store file is not in address order at block %0d", NAME, nblocks);
            fails++;
          end
          // ONE WHOLE BLOCK AT A TIME. The bridge takes a block per clock now, so the store file's sixteen payloads
          // and its scale go in together instead of seventeen bytes one after another.
          for (int b = 0; b < BLOCK; b++) s_block[b] = payload_t'(pv[b]);
          s_scale = scale_t'(sc);
          s_valid = 1'b1;
          @(negedge clk);
          while (!s_ready) @(negedge clk);
          s_valid = 1'b0;
          repeat (2) @(negedge clk);
        end else if (n < 0) begin
          break;
        end
      end
      $display("NOTE %s loaded %0d blocks, the bridge counted %0d", NAME, nblocks, words_loaded);
      if (nblocks == 0) $fatal(1, "%s: the store file gave no block", NAME);
    end
    $fclose(fd);
    repeat (4) @(negedge clk);

    marker("phase 1 done, the store is loaded");
    // ------------------------------------------------------------------ 2 the case and the bias
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s", NAME, VEC);
    begin : head
      int M, K, N, kb, acb, wcb, pe;
      n = $fscanf(fd, "%d %d %d %d %d %d %d\n", M, K, N, kb, acb, wcb, pe);
      if (n != 7) $fatal(1, "%s: the case line did not parse", NAME);
      $display("NOTE %s case M %0d K %0d N %0d blocks %0d activation base %0d weight base %0d point %0d",
               NAME, M, K, N, kb, acb, wcb, pe);
      if (pe != P_EXP_CASE) begin
        fails++;
        $display("FAIL %s: the case was computed at point %0d and the lane is built at %0d", NAME, pe, P_EXP_CASE);
      end
      M_ELEM = M;  groups_dbg = (N + 3) / 4;
      d_m = 8'(M);  d_n = 8'(N);  d_kb = 8'(kb);  d_ac_base = AW'(acb);  d_wc_base = AW'(wcb);
      marker("the case line parsed");
      // the bias, four at a time, and it REPEATS for every row because one read address serves the accumulator and
      // the bias together.
      for (int g = 0; g < M * ((N + 3) / 4); g++) begin
        int bv [LANES];
        n = $fscanf(fd, "%d %d %d %d\n", bv[0], bv[1], bv[2], bv[3]);
        if (n != 4) $fatal(1, "%s: a bias line did not parse", NAME);
        bw_addr = AW'(g);
        bw_en   = 1'b1;
        for (int k = 0; k < LANES; k++) bw_data[k] = ACC_W'(bv[k]);
        @(negedge clk);
      end
      bw_en = 1'b0;
    end
    $fclose(fd);
    repeat (3) @(negedge clk);

    marker("phase 2 done, the bias and the descriptor are set");
    // ------------------------------------------------------------------ 3 the run
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;
    begin : wait_done
      int guard = 0;
      while (!done) begin
        @(negedge clk);
        guard++;
        if (guard % 500 == 0 && guard < 3000)
          $display("NOTE %s guard %0d busy %b done %b kb %0d n0 %0d m %0d pend %b run %b acc_last %b fires %0d",
                   NAME, guard, dut.u_train.u_step.u_stage.u_core.busy, dut.u_train.u_step.u_stage.u_core.done, dut.u_train.u_step.u_stage.u_core.u_seq.kb, dut.u_train.u_step.u_stage.u_core.u_seq.n0, dut.u_train.u_step.u_stage.u_core.u_seq.m,
                   dut.u_train.u_step.u_stage.u_core.u_seq.last_pend, dut.u_train.u_step.u_stage.u_core.u_seq.running, dut.u_train.u_step.u_stage.u_core.acc_last, dut.u_train.u_step.u_stage.u_core.fires);
        if (guard > 200000) $fatal(1, "%s: done never arrived", NAME);
      end
    end
    $display("NOTE %s done after %0d clocks, %0d fires, %0d accumulator writes, %0d fires at full width, %0d store writes, %0d bridge bytes, %0d busy clocks",
             NAME, $time / 10, fires, acc_writes, fires32, wr_pulses, bridge_bytes, busy_cycles);
    // THE READ BACK IS THE TRUTH, NOT A PEEK INTO A MEMORY. That peek named a signal that does not exist in that
    // shape, so it printed zeros and told me nothing. What is needed is the write side: every store write, with its
    // address and its four values, so a wrong element can be traced to the tile that produced it.
    for (int a = 0; a < M_ELEM * groups_dbg; a++) begin
      o_addr = AW'(a);
      o_req  = 1'b1;
      @(negedge clk);
      o_req  = 1'b0;
      repeat (10) @(negedge clk);
      $display("NOTE %s after the run, word %0d = %0d %0d %0d %0d",
               NAME, a, o_data[0], o_data[1], o_data[2], o_data[3]);
    end
    repeat (4) @(negedge clk);
    marker("phase 3 done");
    // one run has finished: remember what one run costs, because the next phase must cost exactly twice this
    begin : one_run
      fires_p3 = fires32;
      busy_p3  = busy_cycles;
      accw_p3  = acc_writes;
      runs_p3  = run_pulses;
      rc_p3    = run_count;     // the runs already recorded, so the two automatic runs are rc_p3 and rc_p3+1
      // THE HIGHEST ADDRESS IS TEN BITS NOW (`rtl-plan` 5.70): eight bits folded address sixteen onto nought.
      maxaddr_p3 = acc_stats_dbg[31:22];
    end

    // ------------------------------------------------------------------ 4 the read back
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot reopen %s", NAME, VEC);
    begin : read_back
      // THE FILE IS READ ONCE, IN ORDER: the case line, then one bias line per four outputs, then one line per
      // expected element. Every line is checked for the field count it must have, because a single misread line
      // silently shifts every expectation after it and the bench then compares good hardware against the wrong
      // numbers. That is how three of the bugs in this bench hid.
      int M, K, N, kb, acb, wcb, pe;
      int groups, addr, idx;
      n = $fscanf(fd, "%d %d %d %d %d %d %d\n", M, K, N, kb, acb, wcb, pe);
      if (n != 7) $fatal(1, "%s: the case line did not parse on the second pass", NAME);
      groups = (N + 3) / 4;
      for (int g = 0; g < M * groups; g++) begin
        int bv [LANES];
        n = $fscanf(fd, "%d %d %d %d\n", bv[0], bv[1], bv[2], bv[3]);
        if (n != 4) $fatal(1, "%s: bias line %0d did not parse", NAME, g);
      end
      $display("NOTE %s read back %0d groups of four after %0d bias groups", NAME, M * groups, M * groups);
      for (int grp = 0; grp < M * groups; grp++) begin
        addr = grp;
        seen_valid = 1'b0;
        seen_addr  = '0;
        o_addr = AW'(addr);
        o_req  = 1'b1;
        @(negedge clk);
        o_req  = 1'b0;
        repeat (6) @(negedge clk);
        checks += 1 + LANES;
        if (!seen_valid) begin
          fails++;
          $display("FAIL %s: no o_valid for address %0d", NAME, addr);
        end
        if (seen_addr !== AW'(addr)) begin
          fails++;
          $display("FAIL %s: the valid came for address %0d, want %0d", NAME, seen_addr, addr);
        end
        for (int k = 0; k < LANES; k++) begin
          n = $fscanf(fd, "%d %d %d\n", m_i, n_i, want);
          if (n != 3) $fatal(1, "%s: element line %0d did not parse", NAME, grp * LANES + k);
          idx = grp * LANES + k;
          if (m_i * N + n_i != idx) begin
            fails++;
            $display("FAIL %s: the expectation file is out of order at element %0d", NAME, idx);
          end
          if (o_data[k] !== want) begin
            fails++;
            if (fails <= 12) $display("FAIL %s: element m %0d n %0d got %0d want %0d",
                                      NAME, m_i, n_i, o_data[k], want);
          end
        end
      end
    end
    $fclose(fd);

    // ------------------------------------------------------------------ 5 two images from one start
    // THE ENGINE WALKS THE RING BY ITSELF. One start with `d_img_n = 2` must run the layer twice: twice the fires, twice
    // the busy clocks, twice the accumulator writes, and TWO run pulses, because each finished run releases a window for
    // the bridge to refill.
    begin : auto_run
      int f1, c1, a1, r1, guard;
      d_img_n = 16'd2;
      start = 1'b1;
      @(negedge clk);
      start = 1'b0;
      guard = 0;
      while (!done) begin
        @(negedge clk);
        guard++;
        if (guard > 400000) $fatal(1, "%s: done never arrived with two images", NAME);
      end
      repeat (6) @(negedge clk);
      f1 = fires32; c1 = busy_cycles; a1 = acc_writes; r1 = run_pulses;
      $display("NOTE %s auto run: fires %0d to %0d, busy %0d to %0d, accumulator writes %0d to %0d, run pulses %0d to %0d",
               NAME, fires_p3, f1, busy_p3, c1, accw_p3, a1, runs_p3, r1);
      checks += 4;
      if (f1 - fires_p3 !== 2 * fires_p3) begin
        fails++;
        $display("FAIL %s: two images fired %0d times, one image fires %0d", NAME, f1 - fires_p3, fires_p3);
      end
      if (c1 - busy_p3 !== 2 * busy_p3) begin
        fails++;
        $display("FAIL %s: two images were busy %0d clocks, one image is busy %0d", NAME, c1 - busy_p3, busy_p3);
      end
      if (a1 - accw_p3 !== 2 * accw_p3) begin
        fails++;
        $display("FAIL %s: two images wrote the accumulator %0d times, one image writes it %0d",
                 NAME, a1 - accw_p3, accw_p3);
      end
      if (r1 - runs_p3 !== 2) begin
        fails++;
        $display("FAIL %s: two images raised run done %0d times, want 2", NAME, r1 - runs_p3);
      end
      // THE TWO RUNS MUST READ DIFFERENT WINDOWS, exactly one window apart. The bench sets a window to one block, so the
      // second run must read one block further along than the first.
      checks += 2;
      $display("NOTE %s auto run bases: %0d then %0d, wanted %0d then %0d",
               NAME, run_base[rc_p3], run_base[rc_p3 + 1], d_ac_base, d_ac_base + AW'(WIN_ONE));
      if (run_base[rc_p3] !== d_ac_base) begin
        fails++;
        $display("FAIL %s: the first run read block %0d, want %0d", NAME, run_base[rc_p3], d_ac_base);
      end
      if (run_base[rc_p3 + 1] !== (d_ac_base + AW'(WIN_ONE))) begin
        fails++;
        $display("FAIL %s: the second run read block %0d, want %0d", NAME, run_base[rc_p3 + 1],
                 d_ac_base + AW'(WIN_ONE));
      end
      // AND THE SECOND RUN'S ANSWERS MUST LAND ABOVE THE FIRST RUN'S. Without the offset every image overwrote the one
      // before it, which is why only the last image of a stream could ever be checked.
      checks += 1;
      // THE STEP IS `ACC_RGN` AND NOT `acc_words`, and that is S1. `acc_words` is what the LAST layer walks; a region must
      // hold the words of the WIDEST layer, because every layer of an image writes from the image's base. Sixteen here,
      // so the second image starts sixteen words above the first (`rtl-plan` 5.68, precondition one).
      $display("NOTE %s accumulator address: highest was %0d after one image, %0d after two, the step is %0d",
               NAME, maxaddr_p3, acc_stats_dbg[31:22], 16);
      if (acc_stats_dbg[31:22] !== (maxaddr_p3 + 16)) begin
        fails++;
        $display("FAIL %s: the second image wrote up to word %0d, want %0d", NAME, acc_stats_dbg[31:22],
                 maxaddr_p3 + 16);
      end
      d_img_n = 16'd1;
    end

    // ------------------------------------------------------------------ 8 the encoder and the memory write
    // WHAT IS PROVEN HERE. Not the encoder's arithmetic: `tb_enc_block` proves that against Python on 128 blocks in both
    // formats. What is proven here is the part only this bench can see: the collector gathers the way out's answers in
    // ARRIVAL ORDER, the encoder is handed those sixteen values, and the block that lands in the tile memory is the
    // block the encoder made. The reference is a second copy of the same encoder, fed by hand in the same order, so a
    // swapped pair or a lost group changes the word.
    begin : encoder
      int j, guard;
      logic [71:0] want_word, got_word;
      logic [AW-1:0] last_grp, base_try;
      // A FREE AREA OF THE TILE MEMORY, AND IN RANGE. My first version used 1400 while this bench builds the engine with
      // AW of ten bits, so 1400 truncated to 376 and the address was not the one the test thought it was. The encoder and
      // the debug read both truncated, so they agreed with each other and the test looked fine.
      base_try = AW'(1000);
      enc_base = base_try;
      enc_up   = 1'b0;
      enc_en   = 1'b1;
      @(negedge clk);

      // The last image's four groups, read the way the stream reads them. Every value is also copied into the
      // reference encoder's input, in the order it arrives.
      // FOUR GROUPS, AND THIS CASE HAS TWO GROUPS PER IMAGE. `vec_fwd.txt` is eight outputs wide, so one image is eight
      // answers and two groups. Four groups is therefore the last two groups of one image plus the first two of the next,
      // which is exactly what the collector does in silicon when a layer has fewer than sixteen outputs. MY FIRST
      // VERSION read the last image plus two addresses past the end of the store, got X for the top half of the block,
      // and the X guard is what caught it.
      last_grp = AW'((M_ELEM - 2) * groups_dbg);
      for (j = 0; j < 4; j++) begin
        o_addr = last_grp + AW'(j);
        o_req  = 1'b1;
        @(negedge clk);
        o_req  = 1'b0;
        repeat (6) @(negedge clk);
        checks += 1 + LANES;
        if (!seen_valid) begin fails++; $display("FAIL %s: the encoder read of address %0d never answered", NAME, last_grp + AW'(j)); end
        for (int k = 0; k < LANES; k++) begin
          ref_v[j * LANES + k]  = o_data[k];
          ref_vm[j * LANES + k] = o_data[k][ACC_W-1] ? (ACC_W'(~o_data[k]) + 1'b1) : ACC_W'(o_data[k]);
          ref_vs[j * LANES + k] = o_data[k][ACC_W-1];
        end
      end

      // the reference encoder, started by hand once its sixteen values are in place
      ref_start = 1'b1;
      @(negedge clk);
      ref_start = 1'b0;
      guard = 0;
      while (ref_done !== 1'b1 && guard < 200) begin @(negedge clk); guard++; end
      if (ref_done !== 1'b1) begin fails++; $display("FAIL %s: the reference encoder never finished", NAME); end

      // the pend flag and the block count, checked before the write has had time to land
      guard = 0;
      while (enc_blocks !== 32'd1 && guard < 400) begin @(negedge clk); guard++; end
      checks += 2;
      if (enc_blocks !== 32'd1) begin fails++; $display("FAIL %s: the encoder finished %0d blocks, want 1", NAME, enc_blocks); end
      if (enc_drops !== 32'd0) begin fails++; $display("FAIL %s: the collector dropped %0d values it should have kept", NAME, enc_drops); end
      // FOUR GROUPS MAKE ONE BLOCK, and the accepted group count must agree with the block count. A short block with a
      // full group count means the encoder lost one; a short group count means the collector never saw one.
      if (enc_groups !== 32'd4) begin fails++; $display("FAIL %s: the collector accepted %0d groups for one block, want 4", NAME, enc_groups); end
      if (enc_lost !== 32'd0)   begin fails++; $display("FAIL %s: %0d blocks were overwritten before they were written", NAME, enc_lost); end

      // AND THE MEMORY WORD WHERE THE BLOCK ACTUALLY LANDED, WHICH IS NOT NECESSARILY THE BASE (S1).
      // The encoder now writes into the region of the image whose walk produced the values, so a block fed by hand after
      // two finished images lands one region above `enc_base`. The subject of this test is the PACKING: sixteen answers
      // become one block laid out the way the memory reads it. The address is the region ring's business and
      // `tb_img_batch` and `tb_board_path` own it. Hard coding the base here tested the region by accident and would
      // fail for the right reason on the wrong bench.
      repeat (4) @(negedge clk);
      checks += 2;
      if (dut.u_shell.enc_addr_q < base_try) begin
        fails++;
        $display("FAIL %s: the block landed at %0d, outside the four regions after %0d", NAME, dut.u_shell.enc_addr_q, base_try);
      end
      $display("NOTE %s encoded block landed at %0d, the layer's base is %0d", NAME, dut.u_shell.enc_addr_q, base_try);
      dbg_addr = dut.u_shell.enc_addr_q;
      dbg_req  = 1'b1;
      @(negedge clk);
      dbg_req  = 1'b0;
      repeat (4) @(negedge clk);

      // THE WORD IS PACKED THE SAME WAY THE MEMORY PACKS IT: bits 7:0 the scale, then four bits per payload from bit 8.
      want_word = '0;
      want_word[7:0] = ref_scale;
      for (int i = 0; i < BLOCK; i++) want_word[8 + 4*i +: 4] = ref_p[i];
      got_word = dbg_word;
      checks += 3;
      // AN X AGAINST AN X IS NOT A PASS. The first version compared two unknown words and printed PASS, because `!==`
      // says two identical unknowns are equal. An unwritten address, a truncated address or a decoder that never fired
      // all produce X, and both sides of the comparison had it.
      if ($isunknown(got_word)) begin
        fails++;
        $display("FAIL %s: the word at %0d is unknown, so the comparison proves nothing: %018h", NAME, dut.u_shell.enc_addr_q, got_word);
      end
      if ($isunknown(want_word)) begin
        fails++;
        $display("FAIL %s: the reference encoder's block is unknown: %018h", NAME, want_word);
      end
      if (got_word !== want_word) begin
        fails++;
        $display("FAIL %s: the encoded block in memory is %018h, the encoder made %018h", NAME, got_word, want_word);
      end
      if (enc_pend_w !== 1'b0) begin fails++; $display("FAIL %s: the block is still waiting after the write", NAME); end
      $display("NOTE %s encoder: scale %02h, clip %0d, word %018h, blocks %0d", NAME, ref_scale, ref_clip, got_word, enc_blocks);
      enc_en = 1'b0;
    end

    if (checks == 0) begin fails++; $display("FAIL %s: nothing was compared", NAME); end
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
