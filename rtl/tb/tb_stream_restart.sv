`timescale 1ns/1ps
// tb_stream_model: the streaming layer-major inference path on engine_top, small batch G=4.
// DDR weight bytes come from board/wstream3_L4.bin through the AXI4 read master; descriptors from board/desc3_L4.txt
// with w_base shifted by WBASE; input activations first G windows of act10k.bin; output compared with want10k.txt.
module tb_stream_restart
  import fpg4_pkg::*;
#(
    parameter string WSTREAM = "C:/Users/dzemi/fpg4/board/wstream3_L4.bin",
    parameter string DESC    = "C:/Users/dzemi/fpg4/board/desc3_L4.txt",
    parameter string BIAS    = "C:/Users/dzemi/fpg4/board/bias3_L4.txt",
    parameter string ACT     = "C:/Users/dzemi/fpg4/board/act10k.bin",
    parameter string WANT    = "C:/Users/dzemi/fpg4/board/want10k.txt",
    parameter int unsigned G = 4,
    parameter int unsigned AW = 12,
    parameter logic [31:0] WBASE = 32'h0020_0000
)();
  localparam int LANES = 4;
  localparam int PER_IMG = 833;
  localparam int WIN_BLK = 49;
  localparam int WIN_N = G;
  localparam int WIN_BASE = 0;
  localparam int WPI = 12;
  localparam int WBYTES = 31104;
  localparam int NIMG = G;

  logic clk = 1'b0;
  always #5 clk = ~clk;
  logic clr = 1'b1;

  logic [11:0] awaddr = '0, araddr = '0;
  logic awvalid = 1'b0, wvalid = 1'b0, arvalid = 1'b0;
  logic awready, wready, bvalid, arready, rvalid;
  logic [31:0] wdata = '0, rdata;
  logic [1:0] bresp, rresp;
  logic bready = 1'b1, rready = 1'b1;
  logic [63:0] s_tdata = '0;
  logic s_tvalid = 1'b0, s_tready, s_tlast = 1'b0;
  logic [7:0] s_tkeep = 8'hFF;
  logic [31:0] axis_beats;
  logic axis_last_seen;
  logic [63:0] m_tdata;
  logic m_tvalid, m_tlast;
  logic m_tready = 1'b1;

  // weight read AXI pins
  logic [31:0] wr_araddr;
  logic [7:0] wr_arlen;
  logic [2:0] wr_arsize;
  logic [1:0] wr_arburst;
  logic wr_arlock;
  logic [3:0] wr_arcache;
  logic [2:0] wr_arprot;
  logic [3:0] wr_arqos, wr_arregion;
  logic wr_arvalid, wr_arready;
  logic [63:0] wr_rdata;
  logic [1:0] wr_rresp;
  logic wr_rlast, wr_rvalid, wr_rready;
  logic [31:0] w1_araddr, w2_araddr;
  logic [7:0]  w1_arlen,  w2_arlen;
  logic [2:0]  w1_arsize, w2_arsize;
  logic [1:0]  w1_arburst, w2_arburst;
  logic w1_arlock, w2_arlock;
  logic [3:0] w1_arcache, w2_arcache;
  logic [2:0] w1_arprot, w2_arprot;
  logic [3:0] w1_arqos, w1_arregion, w2_arqos, w2_arregion;
  logic w1_arvalid, w1_arready, w2_arvalid, w2_arready;
  logic [63:0] w1_rdata, w2_rdata;
  logic [1:0] w1_rresp, w2_rresp;
  logic w1_rlast, w1_rvalid, w1_rready, w2_rlast, w2_rvalid, w2_rready;
  logic [31:0] wm_idx0, wm_idx1, wm_idx2;
  logic [63:0] wm_data0, wm_data1, wm_data2;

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
    .m_axi_rec_awaddr(), .m_axi_rec_awlen(), .m_axi_rec_awsize(), .m_axi_rec_awburst(),
    .m_axi_rec_awlock(), .m_axi_rec_awcache(), .m_axi_rec_awprot(), .m_axi_rec_awqos(),
    .m_axi_rec_awregion(), .m_axi_rec_awvalid(), .m_axi_rec_awready(1'b0),
    .m_axi_rec_wdata(), .m_axi_rec_wstrb(), .m_axi_rec_wlast(), .m_axi_rec_wvalid(),
    .m_axi_rec_wready(1'b0), .m_axi_rec_bresp(2'b00), .m_axi_rec_bvalid(1'b0), .m_axi_rec_bready(),
    .m_axi_w_araddr(wr_araddr), .m_axi_w_arlen(wr_arlen), .m_axi_w_arsize(wr_arsize), .m_axi_w_arburst(wr_arburst),
    .m_axi_w_arlock(wr_arlock), .m_axi_w_arcache(wr_arcache), .m_axi_w_arprot(wr_arprot), .m_axi_w_arqos(wr_arqos),
    .m_axi_w_arregion(wr_arregion), .m_axi_w_arvalid(wr_arvalid), .m_axi_w_arready(wr_arready),
    .m_axi_w_rdata(wr_rdata), .m_axi_w_rresp(wr_rresp), .m_axi_w_rlast(wr_rlast), .m_axi_w_rvalid(wr_rvalid),
    .m_axi_w_rready(wr_rready),
    .m_axi_w1_araddr(w1_araddr), .m_axi_w1_arlen(w1_arlen), .m_axi_w1_arsize(w1_arsize), .m_axi_w1_arburst(w1_arburst),
    .m_axi_w1_arlock(w1_arlock), .m_axi_w1_arcache(w1_arcache), .m_axi_w1_arprot(w1_arprot), .m_axi_w1_arqos(w1_arqos),
    .m_axi_w1_arregion(w1_arregion), .m_axi_w1_arvalid(w1_arvalid), .m_axi_w1_arready(w1_arready),
    .m_axi_w1_rdata(w1_rdata), .m_axi_w1_rresp(w1_rresp), .m_axi_w1_rlast(w1_rlast), .m_axi_w1_rvalid(w1_rvalid),
    .m_axi_w1_rready(w1_rready),
    .m_axi_w2_araddr(w2_araddr), .m_axi_w2_arlen(w2_arlen), .m_axi_w2_arsize(w2_arsize), .m_axi_w2_arburst(w2_arburst),
    .m_axi_w2_arlock(w2_arlock), .m_axi_w2_arcache(w2_arcache), .m_axi_w2_arprot(w2_arprot), .m_axi_w2_arqos(w2_arqos),
    .m_axi_w2_arregion(w2_arregion), .m_axi_w2_arvalid(w2_arvalid), .m_axi_w2_arready(w2_arready),
    .m_axi_w2_rdata(w2_rdata), .m_axi_w2_rresp(w2_rresp), .m_axi_w2_rlast(w2_rlast), .m_axi_w2_rvalid(w2_rvalid),
    .m_axi_w2_rready(w2_rready));

  // ------------------------------------------------------------------ weight memory and read slave
  logic [63:0] wm [0:4095];
  byte unsigned wb[];
  byte unsigned act_b[];
  logic [31:0] desc_w[3][4];
  int wants[0:NIMG*WPI-1];
  int fails = 0, checks = 0;
  task automatic note_fail(input string s);
    fails++;
    if (fails < 16) $display("FAIL: STREAM_MODEL %s", s);
  endtask

  // Three independent AXI4 read slave channels into one weight word memory.
  assign wm_data0 = wm[wm_idx0];
  assign wm_data1 = wm[wm_idx1];
  assign wm_data2 = wm[wm_idx2];

  axi_rd_slave #(.BASE(WBASE)) u_wr_sl0 (
    .clk(clk), .clr(clr),
    .araddr(wr_araddr), .arlen(wr_arlen), .arvalid(wr_arvalid), .arready(wr_arready),
    .rdata(wr_rdata), .rresp(wr_rresp), .rlast(wr_rlast), .rvalid(wr_rvalid), .rready(wr_rready),
    .mem_idx(wm_idx0), .mem_data(wm_data0));
  axi_rd_slave #(.BASE(WBASE)) u_wr_sl1 (
    .clk(clk), .clr(clr),
    .araddr(w1_araddr), .arlen(w1_arlen), .arvalid(w1_arvalid), .arready(w1_arready),
    .rdata(w1_rdata), .rresp(w1_rresp), .rlast(w1_rlast), .rvalid(w1_rvalid), .rready(w1_rready),
    .mem_idx(wm_idx1), .mem_data(wm_data1));
  axi_rd_slave #(.BASE(WBASE)) u_wr_sl2 (
    .clk(clk), .clr(clr),
    .araddr(w2_araddr), .arlen(w2_arlen), .arvalid(w2_arvalid), .arready(w2_arready),
    .rdata(w2_rdata), .rresp(w2_rresp), .rlast(w2_rlast), .rvalid(w2_rvalid), .rready(w2_rready),
    .mem_idx(wm_idx2), .mem_data(wm_data2));

  // ------------------------------------------------------------------ AXI-Lite and stream helpers
  task automatic axil_wr(input int unsigned a, input logic [31:0] d);
    @(negedge clk);
    awaddr = a[11:0]; awvalid = 1'b1; wdata = d; wvalid = 1'b1;
    while (!(awready && wready)) @(negedge clk);
    @(negedge clk);
    awvalid = 1'b0; wvalid = 1'b0;
    while (!bvalid) @(negedge clk);
  endtask
  task automatic axil_rd(input int unsigned a, output logic [31:0] d);
    @(negedge clk);
    araddr = a[11:0]; arvalid = 1'b1;
    while (!arready) @(negedge clk);
    @(negedge clk);
    arvalid = 1'b0;
    while (!rvalid) @(negedge clk);
    d = rdata;
  endtask

  task automatic stream_send(input int n);
    int sent = 0;
    @(negedge clk);
    while (sent < n) begin
      for (int b = 0; b < 8; b++) begin
        s_tdata[8*b +: 8] = (sent + b < n) ? act_b[sent + b] : 8'd0;
        s_tkeep[b] = (sent + b < n);
      end
      s_tlast = (sent + 8 >= n);
      s_tvalid = 1'b1;
      @(negedge clk);
      while (!s_tready) @(negedge clk);
      sent += 8;
    end
    s_tvalid = 1'b0; s_tlast = 1'b0;
  endtask

  int cap[0:NIMG*WPI-1];
  int cap_n = 0;
  int words_out = 0, last_beats = 0;
  logic cap_clr = 1'b0;
  always @(posedge clk) begin
    if (cap_clr) begin cap_n <= 0; words_out <= 0; last_beats <= 0; end
    else if (!clr && m_tvalid && m_tready) begin
      words_out <= words_out + 1;
      if (m_tlast) last_beats <= last_beats + 1;
      if (cap_n + 1 < NIMG * WPI) begin
        cap[cap_n]     <= int'($signed(m_tdata[31:0]));
        cap[cap_n + 1] <= int'($signed(m_tdata[63:32]));
      end
      cap_n <= cap_n + 2;
    end
  end

  task automatic write_bias();
    int fd, base, got;
    longint v[4];
    fd = $fopen(BIAS, "r");
    if (fd == 0) $fatal(1, "STREAM_MODEL cannot open bias");
    while (!$feof(fd)) begin
      got = $fscanf(fd, "%d %d %d %d %d", base, v[0], v[1], v[2], v[3]);
      if (got != 5) break;
      axil_wr(8'h80, 32'(base));
      for (int k = 0; k < 4; k++) begin
        axil_wr(8'h84 + 8'(8 * k), 32'(v[k] & 64'hFFFFFFFF));
        axil_wr(8'h88 + 8'(8 * k), 32'((v[k] >> 32) & 64'hFFFF));
      end
      axil_wr(8'hA4, 32'd1);
    end
    $fclose(fd);
  endtask

  always @(posedge clk) begin
    if (!clr && dut.u_engine.wload_start)
      $display("MON wload layer %0d tiles %0d kb %0d base %h beats %0d credits %0d win_w %0d addr %0d bcnt %0d rel_left %0d",
               dut.mlayer, dut.u_engine.wload_tiles, dut.u_engine.wload_kb, dut.u_engine.wload_base,
               dut.u_engine.wload_beats, dut.u_engine.u_bridge.credits_q, dut.u_engine.u_bridge.win_w_q,
               dut.u_engine.u_bridge.addr, dut.u_engine.u_bridge.bcnt, dut.u_engine.s_rel_left);
    if (!clr && dut.u_engine.run_start)
      $display("MON run_start layer %0d start %b", dut.mlayer, dut.u_engine.run_start);
    if (!clr && dut.u_engine.run_done)
      $display("MON run_done layer %0d raw_a0 %0d raw_a1 %0d fires %0d enc_blocks %0d loader_recs %0d loader_super %0d wread %0d credits %0d wbuf %0d ws_first %b%0d",
               dut.mlayer,
               $signed(dut.u_train.u_step.u_stage.u_core.u_acc.g_bank.g_bank_lane[0].mem_b[0]),
               $signed(dut.u_train.u_step.u_stage.u_core.u_acc.g_bank.g_bank_lane[0].mem_b[1]),
               dut.u_train.u_step.u_stage.u_core.u_seq.fires,
               dut.u_engine.enc_blocks,
               dut.u_train.u_step.u_stage.g_wl3.u_wload.rec_q,
               dut.u_train.wl_super_loaded,
               dut.u_wread0.beats,
               dut.win_credits,
               dut.u_train.u_step.u_stage.u_core.u_seq.wbuf_loaded,
               dut.u_train.u_step.u_stage.u_core.u_seq.sc_w[0], dut.u_train.u_step.u_stage.u_core.u_seq.sc_a[0]);
    if (!clr && dut.u_engine.run_done && dut.mlayer == 0)
      $display("MON ring0 %018h ring12 %018h ring49 %018h",
               dut.u_train.u_step.u_stage.u_store.fm0[0],
               dut.u_train.u_step.u_stage.u_store.fm0[12],
               dut.u_train.u_step.u_stage.u_store.fm0[49]);
  end
  initial begin
    int fd, got;
    // read weight bytes into word memory
    wb = new[WBYTES];
    fd = $fopen(WSTREAM, "rb");
    if (fd == 0) $fatal(1, "STREAM_MODEL cannot open weight stream");
    for (int i = 0; i < WBYTES; i++) begin
      got = $fgetc(fd);
      if (got < 0) $fatal(1, "weight stream short");
      wb[i] = 8'(got);
    end
    $fclose(fd);
    for (int i = 0; i < WBYTES / 8; i++) begin
      wm[i] = 64'd0;
      for (int b = 0; b < 8; b++) wm[i][8*b +: 8] = wb[8*i + b];
    end
    // descriptors
    fd = $fopen(DESC, "r");
    if (fd == 0) $fatal(1, "STREAM_MODEL cannot open descriptors");
    for (int l = 0; l < 3; l++) begin
      got = $fscanf(fd, "%h %h %h %h", desc_w[l][0], desc_w[l][1], desc_w[l][2], desc_w[l][3]);
      if (got != 4) $fatal(1, "descriptor parse");
    end
    $fclose(fd);
    // want
    fd = $fopen(WANT, "r");
    if (fd == 0) $fatal(1, "STREAM_MODEL cannot open wants");
    for (int i = 0; i < NIMG * WPI; i++) begin
      got = $fscanf(fd, "%d", wants[i]);
      if (got != 1) $fatal(1, "want file short");
    end
    $fclose(fd);
    // activation bytes
    act_b = new[NIMG * PER_IMG];
    fd = $fopen(ACT, "rb");
    if (fd == 0) $fatal(1, "STREAM_MODEL cannot open activations");
    for (int i = 0; i < NIMG * PER_IMG; i++) begin
      got = $fgetc(fd);
      if (got < 0) $fatal(1, "activation file short");
      act_b[i] = 8'(got);
    end
    $fclose(fd);

    repeat (4) @(negedge clk);
    clr = 1'b0;
    repeat (2) @(negedge clk);

    write_bias();
    for (int l = 0; l < 3; l++) begin
      for (int w = 0; w < 4; w++) begin
        logic [31:0] val;
        val = (w == 3) ? (WBASE + desc_w[l][3]) : desc_w[l][w];
        axil_wr(8'h24, 32'((w << 4) | l));
        axil_wr(8'h28, val);
      end
    end
    axil_wr(8'hAC, 32'(WIN_BASE));
    axil_wr(8'hB0, 32'(WIN_BLK));
    axil_wr(8'hB4, 32'(WIN_N));
    axil_wr(8'hC0, 32'(3));
    axil_wr(8'hE8, 32'(1024));
    axil_wr(8'hBC, 32'(G));

    fork
      stream_send(NIMG * PER_IMG);
    join_none
    axil_wr(8'h04, 32'd1 | 32'h20);

    // wait for done (maximum ~2M clocks)
    begin
      logic [31:0] st;
      int t0;
      t0 = 0;
      axil_rd(8'h08, st);
      while (!st[1] && t0 < 50000) begin
        repeat (8) @(negedge clk);
        t0 += 8;
        axil_rd(8'h08, st);
      end
      checks++;
      if (!st[1]) begin
        note_fail($sformatf("timeout, status %08h, sw_state %0d layer %0d loader %0d/%0d wread beats %0d/%0d",
                            st, dut.u_engine.sw_state, dut.mlayer, dut.u_train.wl_super_loaded,
                            dut.u_engine.wload_tiles, dut.u_wread0.beats, dut.wload_beats));
        $display("DBG eng: busy %b done %b walk_busy %b kb %0d n %0d m %0d ac %0d wc %0d stream %b",
                 dut.sh_busy, dut.sh_done, dut.sh_walk_busy, dut.sh_kb, dut.sh_n, dut.sh_m,
                 dut.sh_ac_base, dut.sh_wc_base, dut.sh_wstream);
        $display("DBG seq: running %b busy %b done %b kb %0d n0 %0d m %0d kb_q %0d m_q %0d sg_ready %b wbuf %0d ans_v %b last_pend %b fires %0d",
                 dut.u_train.u_step.u_stage.u_core.u_seq.running,
                 dut.u_train.u_step.u_stage.u_core.u_seq.busy,
                 dut.u_train.u_step.u_stage.u_core.u_seq.done,
                 dut.u_train.u_step.u_stage.u_core.u_seq.kb,
                 dut.u_train.u_step.u_stage.u_core.u_seq.n0,
                 dut.u_train.u_step.u_stage.u_core.u_seq.m,
                 dut.u_train.u_step.u_stage.u_core.u_seq.kb_q,
                 dut.u_train.u_step.u_stage.u_core.u_seq.m_q,
                 dut.u_train.u_step.u_stage.u_core.u_seq.sg_ready,
                 dut.u_train.u_step.u_stage.u_core.u_seq.wbuf_loaded,
                 dut.u_train.u_step.u_stage.u_core.u_seq.ans_v,
                 dut.u_train.u_step.u_stage.u_core.u_seq.last_pend[dut.u_train.u_step.u_stage.u_core.u_seq.AW],
                 dut.u_train.u_step.u_stage.u_core.u_seq.fires);
        $display("DBG stage: st %0d fwd_mode_q %b lws %b fs_busy %b fs_done %b credits %0d bridge bytes %0d enc blocks %0d",
                 dut.u_train.u_step.u_stage.st, dut.u_train.u_step.u_stage.fwd_mode_q, dut.u_train.u_step.u_stage.lws,
                 dut.u_train.u_step.u_stage.fs_busy, dut.u_train.u_step.u_stage.fs_done,
                 dut.win_credits, dut.u_engine.bridge_bytes, dut.u_engine.enc_blocks);
      end
      else $display("NOTE STREAM_MODEL done at poll %0d, words out %0d, lasts %0d", t0, words_out, last_beats);
    end
    repeat (300) @(negedge clk);

    checks++;
    if (cap_n != NIMG * WPI) note_fail($sformatf("captured %0d words, want %0d", cap_n, NIMG * WPI));
    for (int i = 0; i < NIMG * WPI; i++) begin
      checks++;
      if (cap[i] !== wants[i]) note_fail($sformatf("word %0d got %0d want %0d", i, cap[i], wants[i]));
    end
    checks++;
    if (last_beats != 1) note_fail($sformatf("last_beats %0d", last_beats));

    // ---- second batch after a CTRL clear, the way the board driver loops over batches
    @(negedge clk); cap_clr = 1'b1;
    @(negedge clk); cap_clr = 1'b0;
    axil_wr(8'hAC, 32'(WIN_BASE));
    axil_wr(8'hB0, 32'(WIN_BLK));
    axil_wr(8'hB4, 32'(WIN_N));
    axil_wr(8'hBC, 32'(G));
    fork
      stream_send(NIMG * PER_IMG);
    join_none
    axil_wr(8'h04, 32'd1 | 32'h20);
    begin
      logic [31:0] st2;
      int t2;
      t2 = 0;
      axil_rd(8'h08, st2);
      while (!st2[1] && t2 < 50000) begin
        repeat (8) @(negedge clk);
        t2 += 8;
        axil_rd(8'h08, st2);
      end
      checks++;
      if (!st2[1]) note_fail($sformatf("second batch timeout status %08h sw_state %0d", st2, dut.u_engine.sw_state));
      else begin
        $display("NOTE STREAM_RESTART batch 2 done at poll %0d, words out %0d, lasts %0d", t2, words_out, last_beats);
        $display("DBG2 fires %0d loader_recs %0d loader_super %0d wread_beats %0d bridge_bytes %0d enc_blocks %0d acc_writes %0d",
                 dut.u_train.u_step.u_stage.u_core.u_seq.fires,
                 dut.u_train.u_step.u_stage.g_wl3.u_wload.rec_q,
                 dut.u_train.wl_super_loaded,
                 dut.u_wread0.beats,
                 dut.u_engine.bridge_bytes,
                 dut.u_engine.enc_blocks,
                 dut.u_engine.acc_stats);
      end
    end
    repeat (300) @(negedge clk);
    checks++;
    if (cap_n != NIMG * WPI) note_fail($sformatf("batch 2 captured %0d words, want %0d", cap_n, NIMG * WPI));
    for (int i = 0; i < NIMG * WPI; i++) begin
      checks++;
      if (cap[i] !== wants[i]) note_fail($sformatf("batch 2 word %0d got %0d want %0d", i, cap[i], wants[i]));
    end
    checks++;
    if (last_beats != 1) note_fail($sformatf("batch 2 last_beats %0d", last_beats));

    if (fails == 0) $display(" PASS: stream_restart %0d checks, two batches %0d words exact", checks, NIMG * WPI);
    else $display("FAIL: stream_restart %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
