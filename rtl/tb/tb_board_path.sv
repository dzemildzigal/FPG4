// tb/tb_board_path.sv
//
// THE BENCH THAT REPRODUCES A BOARD RUN, SO THE GATE CAN SEE WHAT THE BOARD SEES.
//
// WHY IT EXISTS, AND IT IS FAULT 42. The board reports two hundred and fifty three idle clocks an image, and two hundred and
// forty eight of them are "the loop is busy and nothing is in the air". The two join benches report twelve and seventy
// three. Neither of them is mistaken: `tb_ro_join` ties the ring off and `tb_img_batch` feeds the engine's block port
// directly, so neither contains the path that owns the cost. Loading a store over a byte stream, assembling seventeen byte
// blocks from it, and handing windows to the engine is the ring's job, and the ring is a state machine with credits behind
// it. A bench without it measures zero for it, and a green gate then says the design is understood while seventeen and a
// half per cent of the run has never been run.
//
// WHAT IT IS. `engine_top`, whole: the register file, the ring, the byte assembler, the engine and the walk. It is driven the
// way `board/acc10k.py` drives the board and it reads the board's own files at run time, so it cannot drift from them.
//
// THE PATHS ARE ABSOLUTE because the simulator's working directory is not the one the gate starts in, and a relative path
// that silently finds the wrong file is worse than an absolute one that fails. The gate runs on the machine that also holds
// the board's files, and `push.sh` does not carry them: they are copied there once.
//
// WHAT IT MUST REPRODUCE. The line the board printed on build 99 at a batch of two hundred and fifty six images:
//
//   idle 253 clocks per image, no request 248, ring wait 3.0, encoder refusal 6.0
//
// A bench that misses that line is not a model of the board, and no number taken from it counts.
`timescale 1ns/1ps

module tb_board_path
  import fpg4_pkg::*;
#(
    parameter string STORE = "C:/Users/dzemi/fpg4/board/store3.txt",
    parameter string DESC  = "C:/Users/dzemi/fpg4/board/desc3.txt",
    parameter string BIAS  = "C:/Users/dzemi/fpg4/board/bias3.txt",
    parameter string ACT   = "C:/Users/dzemi/fpg4/board/act10k.bin",
    parameter string WANT  = "C:/Users/dzemi/fpg4/board/want10k.txt",
    parameter int unsigned NIMG   = 128,   // images in this run; the steady state is read from image four on
    parameter int unsigned NBATCH = 128,   // images per batch: the driver clears between batches
    parameter int unsigned NBATCH_MAX = 128,
    parameter int unsigned AW    = 12,
    parameter int unsigned DEPTH = 4096
)();

  localparam int unsigned LANES    = 4;
  localparam int unsigned PER_IMG  = 833;    // one window: 49 blocks of 17 bytes
  localparam int unsigned NBLK     = 4096;   // blocks in the store
  // THE FIVE NUMBERS THAT DESCRIBE THE BOARD'S MEMORY, taken from `board/acc10k.py` and not from a guess. The first
  // version of this bench used nought, four and eight hundred and thirty three and the engine ran four hundred clocks and
  // never finished: the ring really starts at three hundred and four, right above the weight store, and the walk really
  // walks three addresses because the last layer answers ten values padded to twelve.
  localparam int unsigned STRIDE   = 3;      // accumulator addresses the walk reads: twelve words, three addresses
  localparam int unsigned WPI      = STRIDE * LANES;  // answer words one image sends: 12
  localparam int unsigned WIN_BLK  = 49;     // blocks in one window
  localparam int unsigned WIN_N    = 12;     // windows in the ring
  localparam int unsigned WIN_BASE = 304;    // where the ring starts, above the weight store
  localparam int unsigned ENC0     = 892;    // where the encoder writes its blocks

  logic clk = 1'b0;
  logic clr = 1'b1;
  always #5 clk = ~clk;

  logic [11:0] awaddr  = '0;
  logic        awvalid = 1'b0;
  logic        awready;
  logic [31:0] wdata   = '0;
  logic        wvalid  = 1'b0;
  logic        wready;
  logic [1:0]  bresp;
  logic        bvalid;
  logic        bready  = 1'b1;
  logic [11:0] araddr  = '0;
  logic        arvalid = 1'b0;
  logic        arready;
  logic [31:0] rdata;
  logic [1:0]  rresp;
  logic        rvalid;
  logic        rready  = 1'b1;

  logic [63:0] s_tdata  = '0;
  logic        s_tvalid = 1'b0;
  logic        s_tready;
  logic        s_tlast  = 1'b0;
  logic [7:0]  s_tkeep  = 8'hFF;
  logic [31:0] axis_beats;
  logic        axis_last_seen;

  logic [63:0] m_tdata;
  logic        m_tvalid;
  logic        m_tready = 1'b1;
  logic        m_tlast;

  engine_top #(.AW(AW), .LANES(LANES)) dut (
      .clk(clk), .clr(clr),
      .s_axil_awaddr(awaddr), .s_axil_awprot(3'd0), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
      .s_axil_wdata(wdata), .s_axil_wstrb(4'hF), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
      .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
      .s_axil_araddr(araddr), .s_axil_arprot(3'd0), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
      .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
      .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
      .s_axis_tlast(s_tlast), .s_axis_tkeep(s_tkeep), .axis_beats(axis_beats), .axis_last_seen(axis_last_seen),
      .m_axis_result_tdata(m_tdata), .m_axis_result_tvalid(m_tvalid), .m_axis_result_tready(m_tready),
      .m_axis_result_tlast(m_tlast),
      // the record master is idle in this bench: the training window never starts a step here
      .m_axi_rec_awaddr(), .m_axi_rec_awlen(), .m_axi_rec_awsize(), .m_axi_rec_awburst(),
      .m_axi_rec_awlock(), .m_axi_rec_awcache(), .m_axi_rec_awprot(), .m_axi_rec_awqos(),
      .m_axi_rec_awregion(), .m_axi_rec_awvalid(), .m_axi_rec_awready(1'b0),
      .m_axi_rec_wdata(), .m_axi_rec_wstrb(), .m_axi_rec_wlast(), .m_axi_rec_wvalid(),
      .m_axi_rec_wready(1'b0), .m_axi_rec_bresp(2'b00), .m_axi_rec_bvalid(1'b0), .m_axi_rec_bready(),
      .m_axi_w_araddr(), .m_axi_w_arlen(), .m_axi_w_arsize(), .m_axi_w_arburst(), .m_axi_w_arlock(),
      .m_axi_w_arcache(), .m_axi_w_arprot(), .m_axi_w_arqos(), .m_axi_w_arregion(), .m_axi_w_arvalid(),
      .m_axi_w_arready(1'b0), .m_axi_w_rdata(64'd0), .m_axi_w_rresp(2'b00), .m_axi_w_rlast(1'b0),
      .m_axi_w_rvalid(1'b0), .m_axi_w_rready(),
      .m_axi_w1_araddr(), .m_axi_w1_arlen(), .m_axi_w1_arsize(), .m_axi_w1_arburst(), .m_axi_w1_arlock(),
      .m_axi_w1_arcache(), .m_axi_w1_arprot(), .m_axi_w1_arqos(), .m_axi_w1_arregion(), .m_axi_w1_arvalid(),
      .m_axi_w1_arready(1'b0), .m_axi_w1_rdata(64'd0), .m_axi_w1_rresp(2'b00), .m_axi_w1_rlast(1'b0),
      .m_axi_w1_rvalid(1'b0), .m_axi_w1_rready(),
      .m_axi_w2_araddr(), .m_axi_w2_arlen(), .m_axi_w2_arsize(), .m_axi_w2_arburst(), .m_axi_w2_arlock(),
      .m_axi_w2_arcache(), .m_axi_w2_arprot(), .m_axi_w2_arqos(), .m_axi_w2_arregion(), .m_axi_w2_arvalid(),
      .m_axi_w2_arready(1'b0), .m_axi_w2_rdata(64'd0), .m_axi_w2_rresp(2'b00), .m_axi_w2_rlast(1'b0),
      .m_axi_w2_rvalid(1'b0), .m_axi_w2_rready()
  );

  // ------------------------------------------------------------------ the bench's own counters
  int checks = 0, fails = 0;
  int words_out = 0, last_beats = 0;

  // EVERY ANSWER WORD THE STREAM SENDS IS COMPARED AGAINST THE GOLDEN. The bench counted beats and never looked at a
  // value, so it passed while S1's encoder region offset (write side only, no read offset) made images one to three on
  // silicon answer with image zero's logits. A bench that only counts words cannot see a wrong word.
  int cap[0:NIMG*WPI-1];
  int cap_n = 0;

  always @(posedge clk) begin
    if (!clr && m_tvalid && m_tready) begin
      words_out <= words_out + 1;
      if (m_tlast) last_beats <= last_beats + 1;
      if (cap_n + 1 < NIMG * WPI) begin
        cap[cap_n]     <= int'($signed(m_tdata[31:0]));
        cap[cap_n + 1] <= int'($signed(m_tdata[63:32]));
      end
      cap_n <= cap_n + 2;
    end
  end

  task automatic note_fail(input string what);
    fails++;
    if (fails <= 12) $display("FAIL: BOARD_PATH %s", what);
  endtask

  // ------------------------------------------------------------------ the clock, and what counts as progress
  // A WATCHDOG COUNTS CLOCKS AND FAILS ON A LACK OF PROGRESS, NEVER ON ELAPSED TIME AGAINST A GUESS. The first version of
  // the wait below added one hundred to a guard on every poll and gave up at four hundred thousand. A poll costs three
  // clocks, so it gave up after twelve thousand clocks, and sixteen images need eighteen thousand. The engine was at image
  // ten, running at full speed, and the bench printed a deadlock. Sixteen, one hundred and twenty eight and two hundred and
  // fifty six images all "hung" at the same ninety six hundred arithmetic clocks, which no deadlock does: that number came
  // from the guard and not from the design (`rtl-plan` 5.72, fault 44).
  //
  // PROGRESS is any of four events: a run starts, a run ends, the ring takes a block, the encoder lands a block. A design
  // that is alive does one of them every few hundred clocks. Six thousand clocks with none is five images' worth.
  localparam int STALL_LIMIT = 6000;
  int cyc = 0;
  int last_prog = 0;
  bit hung = 1'b0;
  int held_total = 0;           // clocks the stream stood still because the ring was full, which is flow control

  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (dut.u_engine.run_start || dut.u_engine.run_done || dut.u_engine.u_bridge.blk_done || dut.u_engine.enc_we)
      last_prog <= cyc;
  end

  // WHAT THE LOOP IS WAITING FOR, at the clock the watchdog gives up. Every name here is a register the loop's own next
  // state reads, so the dump says which condition never came true and not only that something did not.
  // A RUN TAKEN ON THE SAME CLOCK ANOTHER RUN REPORTS DONE. With one run in flight at a time this never happens: the
  // loop is in the walk state, so it offers nothing. It is the clock the sequencer's `busy` has fallen and the loop
  // has not yet left the walk state, and any offer made on it starts a second image on top of a read out.
  int n_same = 0;
  always @(posedge clk) begin
    if (!clr && dut.u_engine.run_start && dut.u_engine.run_done) begin
      n_same <= n_same + 1;
      if (n_same < 3)
        $display("NOTE BOARD_PATH a run was taken on the clock another run finished: clock %0d, offered layer %0d, slot %b",
                 cyc, dut.mlayer, dut.u_engine.slot);
    end
  end
  // WHICH LAST BIT THE WALK'S OWNER SEES, printed at every walk start for the first four images. `e_last` is the last
  // bit of the layer the descriptor addresses now; `run_last_q` is the copy the engine took on the clock the run was
  // taken; `img_done` uses the second one and behaves, so the two must be printed together to see where they differ.
  int n_walks = 0;
  always @(posedge clk) begin
    if (!clr && dut.ro_start && n_walks < 12) begin
      n_walks <= n_walks + 1;
      $display("NOTE BOARD_PATH walk %0d: e_last %b eng_last %b run_last_q %b desc_last %b layer %0d img_cnt %0d",
               n_walks, dut.e_last, dut.eng_last, dut.u_engine.run_last_q, dut.desc_q.last, dut.mlayer,
               dut.u_engine.img_cnt);
    end
  end
  // THE TWO EDGES OF ONE RUN, printed together, so the walk and the run can be compared directly. A run is taken on
  // `run_start` and its walk is asked for on `ro_start`, and the difference between the two lines is exactly what the
  // walk sees differently from the run.
  int n_edges = 0;
  always @(posedge clk) begin
    if (!clr && (dut.u_engine.run_start || dut.ro_start) && n_edges < 14) begin
      n_edges <= n_edges + 1;
      $display("NOTE BOARD_PATH %s: mlayer %0d ctx0 st %0d l %0d i %0d ctx1 st %0d l %0d i %0d sel %b want %b quiet %b img_cnt %0d",
               dut.u_engine.run_start ? "run  " : "walk ",
               dut.mlayer,
               dut.u_engine.u_layers.st[0], dut.u_engine.u_layers.lyr[0], dut.u_engine.u_layers.im[0],
               dut.u_engine.u_layers.st[1], dut.u_engine.u_layers.lyr[1], dut.u_engine.u_layers.im[1],
               dut.u_engine.u_layers.sel_q, dut.u_engine.want, dut.u_engine.quiet, dut.u_engine.img_cnt);
    end
  end
  int n_close = 0, n_we = 0;
  always @(posedge clk) begin
    if (dut.u_engine.run_start) begin n_close <= 0; n_we <= 0; end
    else begin
      if (dut.u_engine.lane_last) n_close <= n_close + 1;
      if (dut.u_engine.acc_we)    n_we    <= n_we + 1;
    end
  end

  task automatic snapshot(input string why);
    $display("FAIL: BOARD_PATH %s: no run, block or encoder write for %0d clocks, at clock %0d", why, cyc - last_prog, cyc);
    $display("NOTE BOARD_PATH contexts: ctx0 st %0d layer %0d img %0d | ctx1 st %0d layer %0d img %0d | slot %b",
             dut.u_engine.u_layers.st[0], dut.u_engine.u_layers.lyr[0], dut.u_engine.u_layers.im[0],
             dut.u_engine.u_layers.st[1], dut.u_engine.u_layers.lyr[1], dut.u_engine.u_layers.im[1], dut.u_engine.slot);
    $display("NOTE BOARD_PATH loop: layer %0d img %0d want %b ready %b credits %0d seq_busy %b img_adv %b desc_vld %b",
             dut.mlayer, dut.u_engine.u_layers.img, dut.u_engine.want, dut.u_engine.ready,
             dut.win_credits, dut.u_engine.busy, dut.u_engine.img_adv, dut.u_engine.desc_vld);
    $display("NOTE BOARD_PATH seq: running %b busy %b done %b kb %0d n0 %0d m %0d ans_v %b last_pend %b closings %0d writes %0d",
             dut.u_train.u_step.u_stage.u_core.u_seq.running, dut.u_train.u_step.u_stage.u_core.u_seq.busy, dut.u_train.u_step.u_stage.u_core.u_seq.done, dut.u_train.u_step.u_stage.u_core.u_seq.kb,
             dut.u_train.u_step.u_stage.u_core.u_seq.n0, dut.u_train.u_step.u_stage.u_core.u_seq.m, dut.u_train.u_step.u_stage.u_core.u_seq.ans_v,
             dut.u_train.u_step.u_stage.u_core.u_seq.last_pend[AW], n_close, n_we);
    $display("NOTE BOARD_PATH boundary: quiet %b ro_flush %0d enc_pend %b enc_hold %b ro_busy %b enc_running %b col_groups %0d",
             dut.quiet_w, dut.ro_flush, dut.enc_pend_w, dut.enc_hold, dut.ro_busy, dut.u_engine.enc_running,
             dut.u_engine.col_groups);
    $display("NOTE BOARD_PATH ring: credits %0d win_w %0d bcnt %0d s_ready %b",
             dut.u_engine.u_bridge.credits_q, dut.u_engine.u_bridge.win_w_q, dut.u_engine.u_bridge.bcnt, dut.s_ready);
  endtask

  // THE OLD WIRES AND THE NEW WIRES OF EVERY WALK, side by side, because the sweep moved four values and a wrong walk
  // names its own cause when both are printed at the same clock.
  always @(posedge clk) begin
    if (!clr && dut.ro_start && dut.u_engine.img_cnt < 3)
      $display("NOTE BOARD_PATH walk img %0d | last: desc %b eng %b | words: desc %0d eng %0d | base eng %0d",
               dut.u_engine.img_cnt, dut.e_last, dut.eng_last, dut.e_acc_words, dut.eng_words, dut.eng_base);
  end

  // ------------------------------------------------------------------ the boundary, one image, event by event
  // THE TIMELINE OF ONE STEADY STATE IMAGE. Image zero pays the ring fill and the last image pays the tail, so the image
  // in the middle is the one whose boundary is the design's own. Every line carries the clock it happened on, so the gaps
  // between lines are the answer to where the idle clocks go.
  localparam int TRACE_IMG = 5;
  logic quiet_d = 1'b1;
  logic rob_d   = 1'b0;
  always @(posedge clk) begin
    quiet_d <= dut.quiet_w;
    rob_d   <= dut.ro_busy;
    if (!clr && dut.u_engine.img_cnt == 16'(TRACE_IMG)) begin
      if (dut.u_engine.run_start)  $display("TRACE %0d run_start layer %0d", cyc, dut.mlayer);
      if (dut.u_engine.run_done)   $display("TRACE %0d run_done  layer %0d", cyc, dut.mlayer);
      if (dut.ro_busy && !rob_d)   $display("TRACE %0d walk_begin", cyc);
      if (!dut.ro_busy && rob_d)   $display("TRACE %0d walk_end", cyc);
      if (dut.u_engine.col_start)  $display("TRACE %0d enc_start", cyc);
      if (dut.u_engine.enc_done)   $display("TRACE %0d enc_done", cyc);
      if (dut.u_engine.enc_we)     $display("TRACE %0d enc_land", cyc);
      if (dut.quiet_w && !quiet_d) $display("TRACE %0d quiet", cyc);
    end
  end

  // ------------------------------------------------------------------ the steady state split, from the engine's own wires
  // THE BOARD'S NUMBERS ARE AVERAGES OVER 256 IMAGES, so the ring fill of image zero sits inside them as three clocks an
  // image. This bench runs sixteen, where the same fill would read as forty. So it counts the four quantities itself and
  // takes them twice: after `SLOPE_FROM` images and at the end. The difference over the remaining images is the steady
  // state, which has no fill in it and is the number to hold against the board.
  localparam int SLOPE_FROM = 4;
  longint n_busy = 0, n_idle = 0, n_noreq = 0, n_wait = 0;
  longint s_busy = 0, s_idle = 0, s_noreq = 0, s_wait = 0;
  bit s_taken = 1'b0;
  always @(posedge clk) begin
    if (!clr) begin
      if (dut.u_engine.busy)                                                  n_busy  <= n_busy  + 1;
      if (dut.u_engine.layer_busy && !dut.u_engine.busy)                      n_idle  <= n_idle  + 1;
      if (dut.u_engine.layer_busy && !dut.u_engine.busy && !dut.u_engine.want) n_noreq <= n_noreq + 1;
      if (dut.u_engine.want && !dut.u_engine.ready)                           n_wait  <= n_wait  + 1;
      if (!s_taken && dut.u_engine.img_cnt == 16'(SLOPE_FROM)) begin
        s_taken <= 1'b1;
        s_busy <= n_busy; s_idle <= n_idle; s_noreq <= n_noreq; s_wait <= n_wait;
      end
    end
  end

  // ------------------------------------------------------------------ AXI4-Lite, one access at a time
  task automatic axil_wr(input int unsigned a, input logic [31:0] d);
    @(negedge clk);
    awaddr  = a[11:0];
    awvalid = 1'b1;
    wdata   = d;
    wvalid  = 1'b1;
    begin
      int held = 0;
      while (!(awready && wready)) begin
        @(negedge clk);
        held++;
        if (held == 500) $display("FAIL: BOARD_PATH no awready/wready for a write to 0x%02x", a);
      end
    end
    @(negedge clk);
    awvalid = 1'b0;
    wvalid  = 1'b0;
    begin
      int held = 0;
      while (!bvalid) begin
        @(negedge clk);
        held++;
        if (held == 500) $display("FAIL: BOARD_PATH no bvalid for a write to 0x%02x", a);
      end
    end
  endtask

  task automatic axil_rd(input int unsigned a, output logic [31:0] d);
    @(negedge clk);
    araddr  = a[11:0];
    arvalid = 1'b1;
    while (!arready) @(negedge clk);
    @(negedge clk);
    arvalid = 1'b0;
    while (!rvalid) @(negedge clk);
    d = rdata;
  endtask

  // ------------------------------------------------------------------ the byte stream
  byte unsigned buf_b[];

  task automatic stream_send(input int n, input string tag);
    int sent = 0;
    logic [31:0] beats_before;
    beats_before = axis_beats;
    @(negedge clk);
    while (sent < n) begin
      for (int b = 0; b < 8; b++) begin
        s_tdata[8*b +: 8] = (sent + b < n) ? buf_b[sent + b] : 8'd0;
      end
      s_tlast  = (sent + 8 >= n);
      s_tvalid = 1'b1;
      @(negedge clk);
      begin
        int held = 0;
        while (!s_tready) begin
          @(negedge clk);
          held++;
          held_total++;
        end
      end
      sent += 8;
    end
    s_tvalid = 1'b0;
    s_tlast  = 1'b0;
    $display("NOTE BOARD_PATH %s: %0d bytes, %0d beats accepted", tag, n, axis_beats - beats_before);
  endtask

  // ------------------------------------------------------------------ the board's files
  logic [31:0] desc_w[3][3];

  task automatic read_store();
    int fd, block, scale, p, got;
    int v[16];
    fd = $fopen(STORE, "r");
    if (fd == 0) $fatal(1, "BOARD_PATH cannot open %s", STORE);
    for (int b = 0; b < NBLK; b++) begin
      got = $fscanf(fd, "%d %d", block, scale);
      for (int k = 0; k < 16; k++) got = $fscanf(fd, "%d", v[k]);
      if (block !== b) $fatal(1, "BOARD_PATH store file jumps at block %0d", b);
      p = b * 17;
      for (int k = 0; k < 16; k++) buf_b[p + k] = 8'(v[k]);
      buf_b[p + 16] = 8'(scale);
    end
    $fclose(fd);
  endtask

  task automatic read_desc();
    int fd, got;
    logic [31:0] a, b, c;
    fd = $fopen(DESC, "r");
    if (fd == 0) $fatal(1, "BOARD_PATH cannot open %s", DESC);
    for (int l = 0; l < 3; l++) begin
      got = $fscanf(fd, "%h %h %h", a, b, c);
      if (got != 3) $fatal(1, "BOARD_PATH descriptor line %0d did not parse", l);
      desc_w[l][0] = a; desc_w[l][1] = b; desc_w[l][2] = c;
    end
    $fclose(fd);
  endtask

  // THE GOLDEN, from `python/model3_board.py`'s `want10k.txt`: one line per image of twelve words.
  int wants[0:NIMG*WPI-1];

  task automatic read_want();
    int fd, got, v;
    fd = $fopen(WANT, "r");
    if (fd == 0) $fatal(1, "BOARD_PATH cannot open %s", WANT);
    for (int i = 0; i < NIMG * WPI; i++) begin
      got = $fscanf(fd, "%d", v);
      if (got != 1) $fatal(1, "BOARD_PATH want file is short at word %0d", i);
      wants[i] = v;
    end
    $fclose(fd);
  endtask

  // A BIAS IS A 48-BIT SIGNED VALUE IN TWO WRITES. `int v[4]` truncated it to 32 bits, and `v[k] >> 32` on a 32-bit
  // int is zero in xsim, so every negative bias was written as its low 32 bits alone and read back as +4.29 G. The
  // bench counted words and never looked at an answer, so it passed. `longint` keeps the sign for the high half.
  task automatic write_bias();
    int fd, base, got;
    longint v[4];
    fd = $fopen(BIAS, "r");
    if (fd == 0) $fatal(1, "BOARD_PATH cannot open %s", BIAS);
    while (!$feof(fd)) begin
      got = $fscanf(fd, "%d %d %d %d %d", base, v[0], v[1], v[2], v[3]);
      if (got != 5) break;
      axil_wr(8'h80, 32'(base));
      for (int k = 0; k < LANES; k++) begin
        axil_wr(8'h84 + 8'(8 * k), 32'(v[k] & 64'hFFFFFFFF));
        axil_wr(8'h88 + 8'(8 * k), 32'((v[k] >> 32) & 64'hFFFF));
      end
      axil_wr(8'hA4, 32'd1);
    end
    $fclose(fd);
  endtask

  // THE DESCRIPTOR INDEX CARRIES THE WORD AS WELL AS THE LAYER, which is what `board/acc10k.py` writes: `0x24 = (word <<
  // 4) | layer`. The first version of this task wrote the layer once and then three data words, so every write landed on
  // word nought of the same entry, `stride` stayed X, and the walk ran one thousand six hundred and seventy four clocks
  // with `w_left` unknown and reported nought words out.
  task automatic write_desc_entry(input int layer);
    for (int w = 0; w < 3; w++) begin
      axil_wr(8'h24, 32'((w << 4) | layer));
      axil_wr(8'h28, desc_w[layer][w]);
    end
  endtask

  // ------------------------------------------------------------------ one batch, the way the driver runs it
  logic [31:0] idle_c, wait_c, noreq_c, stall_c, busy_c, st_w;
  int          idle_t, wait_t, noreq_t, stall_t, busy_t;
  int fd_act;

  // THE WHOLE ACTIVATION FILE IS READ ONCE AND SLICED PER BATCH, exactly as the driver holds eight megabytes and hands the
  // channel a slice. Reading per batch from the file would work and would not model the board's own behaviour.
  byte unsigned act_all[];

  task automatic read_act_all();
    int got;
    act_all = new[NIMG * PER_IMG];
    for (int i = 0; i < NIMG * PER_IMG; i++) begin
      got = $fgetc(fd_act);
      if (got < 0) $fatal(1, "BOARD_PATH the activation file is short at byte %0d, it needs %0d", i, NIMG * PER_IMG);
      act_all[i] = 8'(got);
    end
  endtask

  task automatic wait_start_stream(input int nimg);
    fork
      stream_send(nimg * PER_IMG, "activation");
    join_none
    repeat (4) @(negedge clk);
    axil_wr(8'h04, 32'd1 | 32'h20);
  endtask

  // THE WAIT ENDS ON DONE, ON A STALL, OR ON A LIMIT THAT SCALES WITH THE BATCH. It counts clocks, from `cyc`, and not polls.
  task automatic wait_done(input int nimg);
    logic [31:0] s;
    int t0;
    t0 = cyc;
    last_prog = cyc;
    axil_rd(8'h08, s);
    while (!s[1] && !hung && (cyc - t0) < (nimg * 4000 + 100000)) begin
      repeat (8) @(negedge clk);
      axil_rd(8'h08, s);
      if (cyc - last_prog > STALL_LIMIT) begin
        hung = 1'b1;
        snapshot("the engine stopped");
      end
    end
    if (!s[1] && !hung) begin
      hung = 1'b1;
      snapshot("the engine ran past its time limit");
    end
  endtask

  // ONE BATCH, THE DRIVER'S OWN SEQUENCE: clear, the ring's base again, the image count, the feed, the start. The clear
  // lands between batches on the board and this bench does the same, so a bench of several batches exercises the same
  // clear-then-restart path the driver does thirty nine times in a run.
  task automatic run_batch(input int start_img, input int nimg);
    for (int i = 0; i < nimg * PER_IMG; i++) buf_b[i] = act_all[start_img * PER_IMG + i];
    axil_wr(8'h04, 32'd2);          // clear
    axil_wr(8'h04, 32'd0);
    axil_wr(8'h18, 32'(WIN_BASE));  // where the incoming window goes, after every clear
    axil_wr(8'hBC, 32'(nimg));      // the image count
    wait_start_stream(nimg);
    wait_done(nimg);
    repeat (300) @(negedge clk);
  endtask

  // ------------------------------------------------------------------ the run
  initial begin
    clr = 1'b1;
    repeat (4) @(negedge clk);
    clr = 1'b0;
    repeat (2) @(negedge clk);

    buf_b = new[NBLK * 17];
    read_store();
    read_desc();
    read_want();
    fd_act = $fopen(ACT, "rb");
    if (fd_act == 0) $fatal(1, "BOARD_PATH cannot open %s", ACT);

    // THE STORE, ONE STREAM, in the driver's own order: clear, then the ring's window count set to nought, then the
    // transfer. `board/acc10k.py` writes `0xB4` before the store load and this bench hung for two runs because it did
    // not, which turned out to be a real fault in the design and not in the bench (`rtl-plan` 5.72, fault 43).
    axil_wr(8'h04, 32'd2);
    axil_wr(8'h04, 32'd0);
    axil_wr(8'hB4, 32'd0);
    axil_wr(8'hAC, 32'(WIN_BASE));
    axil_wr(8'hB0, 32'(WIN_BLK));
    stream_send(NBLK * 17, "store");
    repeat (20) @(negedge clk);
    begin
      logic [31:0] sb;
      axil_rd(8'h50, sb);
      checks++;
      if (sb !== 32'(NBLK * 17)) note_fail($sformatf("the store load reads %0d bytes, the file is %0d", sb, NBLK * 17));
      else $display("NOTE BOARD_PATH store bytes %0d MATCH", sb);
    end
    for (int l = 0; l < 3; l++) write_desc_entry(l);
    write_bias();
    axil_wr(8'hAC, 32'(WIN_BASE));   // ring base
    axil_wr(8'hB0, 32'(WIN_BLK));    // blocks per window
    axil_wr(8'hB4, 32'(WIN_N));      // windows in the ring
    axil_wr(8'hC0, 32'(STRIDE));     // accumulator addresses per layer
    axil_wr(8'hE8, 32'(ENC0));       // the encoder's base

    // THE BATCHES, EACH WITH ITS OWN CLEAR, AND THE COUNTERS ACCUMULATED: a clear wipes them, so the bench reads them at
    // the end of every batch and adds. The board's driver does the same thing for the same reason.
    buf_b = new[NBATCH_MAX * PER_IMG];
    read_act_all();
    idle_t = 0; wait_t = 0; noreq_t = 0; stall_t = 0; busy_t = 0;
    for (int b0 = 0; b0 < NIMG; b0 += NBATCH) begin
      automatic int b = (b0 + NBATCH > NIMG) ? (NIMG - b0) : NBATCH;
      run_batch(b0, b);
      axil_rd(8'hC8, idle_c);  idle_t  += idle_c;
      axil_rd(8'hC4, wait_c);  wait_t  += wait_c;
      axil_rd(8'hCC, noreq_c); noreq_t += noreq_c;
      axil_rd(8'h90, stall_c); stall_t += stall_c;
      axil_rd(8'hA8, busy_c);  busy_t  += busy_c;
      $display("NOTE BOARD_PATH batch at image %0d of %0d done, idle %0d clocks", b0, b, idle_c);
    end
    idle_c = idle_t; wait_c = wait_t; noreq_c = noreq_t; stall_c = stall_t; busy_c = busy_t;
    $display("NOTE BOARD_PATH idle %0.1f clocks per image: no request %0.1f, ring wait %0.1f, encoder refusal %0.1f, arithmetic %0.1f",
             real'(idle_c) / real'(NIMG), real'(noreq_c) / real'(NIMG), real'(wait_c) / real'(NIMG),
             real'(stall_c) / real'(NIMG), real'(busy_c) / real'(NIMG));
    $display("NOTE BOARD_PATH words out %0d, last beats %0d", words_out, last_beats);
    // THE STEADY STATE, which is the number to hold against the board. Arithmetic is a fact of the fixture and is checked;
    // the three idle figures are the design's and are printed beside the board's own, build 99, 256 images.
    // ARITHMETIC IS 884 SINCE THE LANE MARKER WENT FROM SIX STAGES TO SEVEN: three layers per image gain one clock each,
    // which adds three clocks to the board's 881. The values are unchanged and every layer still matches the golden.
    begin
      real d;
      d = real'(NIMG - SLOPE_FROM);
      $display("NOTE BOARD_PATH steady state, images %0d to %0d, per image: arithmetic %0.1f, idle %0.1f, no request %0.1f, ring wait %0.1f",
               SLOPE_FROM, NIMG - 1, real'(n_busy - s_busy) / d, real'(n_idle - s_idle) / d, real'(n_noreq - s_noreq) / d,
               real'(n_wait - s_wait) / d);
      $display("NOTE BOARD_PATH the board, build 99, 256 images:               arithmetic 881.0, idle 253.0, no request 248.0, ring wait 3.0, encoder refusal 6.0");
      $display("NOTE BOARD_PATH current lane marker, seven stages:             arithmetic 884.0 = 881 + 3 layers x 1 clock");
      $display("NOTE BOARD_PATH the stream stood still %0d clocks, a full ring holding it", held_total);
      checks++;
      if (!hung && (n_busy - s_busy) * 1 !== longint'(884) * longint'(NIMG - SLOPE_FROM))
        note_fail($sformatf("arithmetic is %0d clocks over %0d images, 884 an image says %0d",
                            n_busy - s_busy, NIMG - SLOPE_FROM, 884 * (NIMG - SLOPE_FROM)));
    end

    // THE COUNTERS MUST ADD UP TO THE RUN. Arithmetic plus idle is the whole of the 256 image batch on the board.
    // The current design adds three clocks per image to the build-99 arithmetic: 884 plus the current idle split.
    // ONLY THE LAST LAYER'S WALK REACHES THE STREAM, because the earlier layers' answers are the next layer's input and
    // `out_ok` drops them. So one image sends `STRIDE * LANES` words, which is twelve, and that is the board's own number:
    // one hundred and twenty thousand words for ten thousand images.
    // A BEAT CARRIES TWO WORDS SINCE BUILD 98, and the monitor counts beats. Twelve words an image is six beats, so the
    // first version of this check demanded ninety six beats and the design was right with forty eight.
    checks++;
    if (words_out !== (NIMG * STRIDE * LANES) / 2) begin
      note_fail($sformatf("%0d beats out, want %0d: one image sends %0d words in %0d beats", words_out,
                          (NIMG * STRIDE * LANES) / 2, STRIDE * LANES, (STRIDE * LANES) / 2));
    end
    checks++;
    if (last_beats !== 1) note_fail($sformatf("%0d last beats, want one", last_beats));

    // THE VALUES. Two words a beat, low half first, in image order.
    begin
      int bad;
      bad = 0;
      for (int i = 0; i < NIMG; i++) begin
        for (int w = 0; w < WPI; w++) begin
          checks++;
          if (cap[i * WPI + w] !== wants[i * WPI + w]) begin
            if (bad < 6) $display("FAIL: BOARD_PATH image %0d word %0d is %0d, the golden says %0d",
                                  i, w, cap[i * WPI + w], wants[i * WPI + w]);
            bad++;
          end
        end
      end
      if (bad != 0) note_fail($sformatf("%0d of %0d answer words differ from the golden", bad, NIMG * WPI));
      else $display("NOTE BOARD_PATH %0d images x %0d words exact against the golden", NIMG, WPI);
    end

    // WHERE THE ANSWERS SIT, WHICH IS THE WHOLE VISIBLE EFFECT OF S1. Every layer of an image writes from the image's own
    // base, so the base must step by the WIDEST layer's word count (sixteen) and not by what the last layer walks (three).
    // Four regions wrap, so the highest address any image writes is three regions plus one region, less one word: 63.
    // Before S1 it was 15, because the base never moved and every image wrote image nought's region.
    begin
      logic [31:0] st;
      int hi, wr;
      axil_rd(8'h74, st);
      hi = int'((st >> 22) & 32'h3FF);
      wr = int'((st >> 14) & 32'hFF);
      $display("NOTE BOARD_PATH store: highest written address %0d, writes %0d, acc_words %0d", hi, wr, STRIDE);
      checks++;
      if (hi !== 63) note_fail($sformatf("the highest accumulator address written is %0d, the region ring says 63", hi));
    end

    if (fails == 0) $display(" PASS: BOARD_PATH %0d images through the whole top, the idle split printed, %0d checks",
                             NIMG, checks);
    else            $display("BOARD_PATH FAIL: %0d checks, %0d failures", checks, fails);
    $finish;
  end

  initial begin
    #(40000000);
    $display("FAIL: BOARD_PATH timeout, the run never finished");
    $finish;
  end

endmodule
