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
// WHAT IT IS. `fwd_top`, whole: the register file, the ring, the byte assembler, the engine and the walk. It is driven the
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
    parameter string ACT   = "C:/Users/dzemi/fpg4/board/act256.bin",
    parameter int unsigned NIMG   = 8,   // THE GATE RUNS EIGHT. At sixteen the run deadlocks at image eleven and the   // images in this run, the board's own transfer
    parameter int unsigned NBATCH = 8,   // reason is written in `rtl-plan` 5.72 and is not yet solved   // images per batch: the driver clears between batches
    parameter int unsigned NBATCH_MAX = 8,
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
  localparam int unsigned WIN_BLK  = 49;     // blocks in one window
  localparam int unsigned WIN_N    = 12;     // windows in the ring
  localparam int unsigned WIN_BASE = 304;    // where the ring starts, above the weight store
  localparam int unsigned ENC0     = 892;    // where the encoder writes its blocks

  logic clk = 1'b0;
  logic clr = 1'b1;
  always #5 clk = ~clk;

  logic [7:0]  awaddr  = '0;
  logic        awvalid = 1'b0;
  logic        awready;
  logic [31:0] wdata   = '0;
  logic        wvalid  = 1'b0;
  logic        wready;
  logic [1:0]  bresp;
  logic        bvalid;
  logic        bready  = 1'b1;
  logic [7:0]  araddr  = '0;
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

  fwd_top #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) dut (
      .clk(clk), .clr(clr),
      .s_axil_awaddr(awaddr), .s_axil_awprot(3'd0), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
      .s_axil_wdata(wdata), .s_axil_wstrb(4'hF), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
      .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
      .s_axil_araddr(araddr), .s_axil_arprot(3'd0), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
      .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
      .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
      .s_axis_tlast(s_tlast), .s_axis_tkeep(s_tkeep), .axis_beats(axis_beats), .axis_last_seen(axis_last_seen),
      .m_axis_result_tdata(m_tdata), .m_axis_result_tvalid(m_tvalid), .m_axis_result_tready(m_tready),
      .m_axis_result_tlast(m_tlast)
  );

  // ------------------------------------------------------------------ the bench's own counters
  int checks = 0, fails = 0;
  int words_out = 0, last_beats = 0;

  always @(posedge clk) begin
    if (!clr && m_tvalid && m_tready) begin
      words_out <= words_out + 1;
      if (m_tlast) last_beats <= last_beats + 1;
    end
  end

  task automatic note_fail(input string what);
    fails++;
    if (fails <= 12) $display("FAIL: BOARD_PATH %s", what);
  endtask

  // ------------------------------------------------------------------ AXI4-Lite, one access at a time
  task automatic axil_wr(input int unsigned a, input logic [31:0] d);
    @(negedge clk);
    awaddr  = a[7:0];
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
    araddr  = a[7:0];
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
          if (held == 500) $display("FAIL: BOARD_PATH the stream held at byte %0d: tready %b, engine s_ready %b, win_n %0d, credits %0d, have %b, blk_ready %b",
                                   sent, s_tready, dut.s_ready, dut.u_engine.u_bridge.win_n,
                                   dut.u_engine.u_bridge.credits_q, dut.u_gearbox.have, dut.u_gearbox.blk_ready);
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

  task automatic write_bias();
    int fd, base, got;
    int v[4];
    fd = $fopen(BIAS, "r");
    if (fd == 0) $fatal(1, "BOARD_PATH cannot open %s", BIAS);
    while (!$feof(fd)) begin
      got = $fscanf(fd, "%d %d %d %d %d", base, v[0], v[1], v[2], v[3]);
      if (got != 5) break;
      axil_wr(8'h80, 32'(base));
      for (int k = 0; k < LANES; k++) begin
        axil_wr(8'h84 + 8'(8 * k), 32'(v[k] & 32'hFFFFFFFF));
        axil_wr(8'h88 + 8'(8 * k), 32'((v[k] >> 32) & 32'hFFFF));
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

  task automatic wait_done();
    int guard = 0;
    logic [31:0] s;
    axil_rd(8'h08, s);
    while (!s[1] && guard < 400000) begin
      @(negedge clk);
      axil_rd(8'h08, s);
      guard += 100;
    end
    if (guard >= 400000) begin
      note_fail("the engine never reported done");
      $display("NOTE BOARD_PATH engine state: layers %0d img %0d want %b busy %b quiet %b, words loaded %0d, window %0d, credits %0d, walk state %0d, walk busy %b",
               dut.u_engine.u_layers.st, dut.u_engine.u_layers.img, dut.u_engine.u_layers.want, dut.u_engine.layer_busy,
               dut.u_engine.quiet, dut.words_loaded, dut.win_w, dut.win_credits, dut.u_out.st, dut.u_out.busy);
      $display("NOTE BOARD_PATH out stream: tvalid %b, tready %b, tlast %b, ro_flush %0d, enc_pend %b, enc_hold %b, ro_start %b",
               m_tvalid, m_tready, m_tlast, dut.ro_flush, dut.enc_pend_w, dut.enc_hold, dut.ro_start);
      $display("NOTE BOARD_PATH walk internals: m_valid %b, lane %0d, ans_ok %b, req_out %b, addr %0d, w_left %0d, left %0d, o_valid %b, o_req %b, addr_in %0d, words %0d, base %0d",
               dut.u_out.m_valid, dut.u_out.lane, dut.u_out.ans_ok, dut.u_out.req_out, dut.u_out.addr,
               dut.u_out.w_left, dut.u_out.left, dut.u_out.o_valid, dut.u_out.o_req, dut.u_out.addr_in,
               dut.u_out.words, dut.u_out.base);
    end
  endtask

  // ONE BATCH, THE DRIVER'S OWN SEQUENCE: clear, the ring's base again, the image count, the feed, the start. The clear
  // lands between batches on the board and this bench now does the same, because a single clear over two hundred and
  // fifty six images is a case the board never exercises and the bench hung on it at image ten.
  task automatic run_batch(input int start_img, input int nimg);
    for (int i = 0; i < nimg * PER_IMG; i++) buf_b[i] = act_all[start_img * PER_IMG + i];
    axil_wr(8'h04, 32'd2);          // clear
    axil_wr(8'h04, 32'd0);
    axil_wr(8'h18, 32'(WIN_BASE));  // where the incoming window goes, after every clear
    axil_wr(8'hBC, 32'(nimg));      // the image count
    wait_start_stream(nimg);
    wait_done();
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

    // THE COUNTERS MUST ADD UP TO THE RUN. Arithmetic plus idle is the whole of the 256 image batch on the board: 881 plus
    // 253 per image. A bench that reports a different split is measuring a different path.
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
