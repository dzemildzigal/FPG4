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

  logic                      clk = 1'b0;
  logic                      clr = 1'b1;
  logic                      s_valid = 1'b0;
  logic [7:0]                s_data = '0;
  logic                      s_ready;
  logic [AW-1:0]             base_addr = '0;
  logic [31:0]               words_loaded;

  logic [7:0]                d_kb = '0, d_n = '0, d_m = '0;
  logic [AW-1:0]             d_ac_base = '0, d_wc_base = '0;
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
  always @(posedge clk) if (dut.acc_we) begin
    for (int k = 0; k < LANES; k++) wr_snap[k] <= dut.acc[k];
  end
  always @(negedge clk) if (dut.acc_we) begin
    $display("NOTE %s WRITE addr %0d = %0d %0d %0d %0d at %0t",
             NAME, dut.acc_addr, wr_snap[0], wr_snap[1], wr_snap[2], wr_snap[3], $time);
    $fflush();
  end

  localparam logic signed [8:0] P_EXP_CASE = 9'sd40;   // the point python/fwd_vectors.py computed at
  fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) dut (
      .clk(clk), .clr(clr), .s_valid(s_valid), .s_data(s_data), .s_ready(s_ready), .base_addr(base_addr),
      .words_loaded(words_loaded), .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base),
      .d_wc_base(d_wc_base), .d_p_exp(P_EXP_CASE), .start(start), .busy(busy), .done(done), .bw_en(bw_en), .bw_addr(bw_addr),
      .bw_data(bw_data), .o_req(o_req), .o_addr(o_addr), .o_valid(o_valid), .o_addr_out(o_addr_out),
      .o_data(o_data), .fires(fires), .acc_we_seen(acc_we_seen),
      // the read back ports: the bench drives the debug request low and watches the two counters
      .dbg_addr('0), .dbg_req(1'b0), .dbg_word(), .raw_acc(), .fires32(fires32), .acc_stats(), .busy_cycles(busy_cycles),
      .wr_pulses(wr_pulses), .first_fire(), .bridge_bytes(bridge_bytes), .tick_eng(), .phase(phase_dbg),
      // the ring is disabled in this bench: zero windows means the bridge free runs, which is a store load
      .win_base('0), .win_blk('0), .win_n(3'd0), .win_start(1'b0),
      .win_credits(), .win_w(), .win_bcnt());

  always @(posedge clk) if (acc_we_seen) acc_writes++;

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
          for (int b = 0; b <= BLOCK; b++) begin
            s_data  = (b < BLOCK) ? 8'(pv[b]) : 8'(sc);
            s_valid = 1'b1;
            @(negedge clk);
            while (!s_ready) @(negedge clk);
            s_valid = 1'b0;
            s_data  = '0;
          end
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

    if (checks == 0) begin fails++; $display("FAIL %s: nothing was compared", NAME); end
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
