`timescale 1ns/1ps
// tb_dma_fold: DMA fold-in bench. Reads a contiguous 64-bit range from DDR over AXI4-MM, streams it out
// (with random sink stalls), then takes an input stream into the FIFO and writes it back to DDR over AXI4-MM.
// Checks burst lengths, 4 KB splits, last markers, backpressure, and exact data.
module tb_dma_fold;
  logic clk = 1'b0;
  always #5 clk = ~clk;
  logic rst_n = 1'b0;

  // AXI-Lite
  logic [11:0] awaddr = 0, araddr = 0;
  logic [2:0] awprot = 0, arprot = 0;
  logic awvalid = 0, wvalid = 0, arvalid = 0;
  logic awready, wready, bvalid, arready, rvalid;
  logic [31:0] wdata = 0, rdata;
  logic [3:0] wstrb = 4'hF;
  logic [1:0] bresp, rresp;
  logic bready = 1'b1, rready = 1'b1;

  // AXI4 read master
  logic [31:0] ar_addr;
  logic [7:0]  ar_len;
  logic [2:0]  ar_size;
  logic [1:0]  ar_burst;
  logic        ar_lock;
  logic [3:0]  ar_cache;
  logic [2:0]  ar_prot;
  logic [3:0]  ar_qos, ar_region;
  logic        ar_valid, ar_ready;
  logic [63:0] rd_data;
  logic [1:0]  rd_resp;
  logic        rd_last, rd_valid, rd_ready;

  // AXI4 write master
  logic [31:0] aw_addr;
  logic [7:0]  aw_len;
  logic [2:0]  aw_size;
  logic [1:0]  aw_burst;
  logic        aw_lock;
  logic [3:0]  aw_cache;
  logic [2:0]  aw_prot;
  logic [3:0]  aw_qos, aw_region;
  logic        aw_valid, aw_ready;
  logic [63:0] wr_data;
  logic [7:0]  wr_strb;
  logic        wr_last, wr_valid, wr_ready;
  logic [1:0]  wr_resp;
  logic        wr_bvalid, wr_bready;

  // AXIS
  logic [63:0] m_tdata;
  logic        m_tvalid, m_tready, m_tlast;
  logic [7:0]  m_tkeep;
  logic [63:0] s_tdata = 0;
  logic        s_tvalid = 0, s_tready, s_tlast = 0;

  dma_fold_core dut (
    .clk(clk), .rst_n(rst_n),
    .s_axi_lite_awaddr(awaddr), .s_axi_lite_awprot(awprot), .s_axi_lite_awvalid(awvalid),
    .s_axi_lite_awready(awready), .s_axi_lite_wdata(wdata), .s_axi_lite_wstrb(wstrb),
    .s_axi_lite_wvalid(wvalid), .s_axi_lite_wready(wready), .s_axi_lite_bresp(bresp),
    .s_axi_lite_bvalid(bvalid), .s_axi_lite_bready(bready), .s_axi_lite_araddr(araddr),
    .s_axi_lite_arprot(arprot), .s_axi_lite_arvalid(arvalid), .s_axi_lite_arready(arready),
    .s_axi_lite_rdata(rdata), .s_axi_lite_rresp(rresp), .s_axi_lite_rvalid(rvalid),
    .s_axi_lite_rready(rready),

    .m_axi_mm2s_araddr(ar_addr), .m_axi_mm2s_arlen(ar_len), .m_axi_mm2s_arsize(ar_size),
    .m_axi_mm2s_arburst(ar_burst), .m_axi_mm2s_arlock(ar_lock), .m_axi_mm2s_arcache(ar_cache),
    .m_axi_mm2s_arprot(ar_prot), .m_axi_mm2s_arqos(ar_qos), .m_axi_mm2s_arregion(ar_region),
    .m_axi_mm2s_arvalid(ar_valid), .m_axi_mm2s_arready(ar_ready),
    .m_axi_mm2s_rdata(rd_data), .m_axi_mm2s_rresp(rd_resp), .m_axi_mm2s_rlast(rd_last),
    .m_axi_mm2s_rvalid(rd_valid), .m_axi_mm2s_rready(rd_ready),

    .m_axi_s2mm_awaddr(aw_addr), .m_axi_s2mm_awlen(aw_len), .m_axi_s2mm_awsize(aw_size),
    .m_axi_s2mm_awburst(aw_burst), .m_axi_s2mm_awlock(aw_lock), .m_axi_s2mm_awcache(aw_cache),
    .m_axi_s2mm_awprot(aw_prot), .m_axi_s2mm_awqos(aw_qos), .m_axi_s2mm_awregion(aw_region),
    .m_axi_s2mm_awvalid(aw_valid), .m_axi_s2mm_awready(aw_ready),
    .m_axi_s2mm_wdata(wr_data), .m_axi_s2mm_wstrb(wr_strb), .m_axi_s2mm_wlast(wr_last),
    .m_axi_s2mm_wvalid(wr_valid), .m_axi_s2mm_wready(wr_ready),
    .m_axi_s2mm_bresp(wr_resp), .m_axi_s2mm_bvalid(wr_bvalid), .m_axi_s2mm_bready(wr_bready),

    .m_axis_mm2s_tdata(m_tdata), .m_axis_mm2s_tvalid(m_tvalid), .m_axis_mm2s_tready(m_tready),
    .m_axis_mm2s_tlast(m_tlast), .m_axis_mm2s_tkeep(m_tkeep),
    .s_axis_s2mm_tdata(s_tdata), .s_axis_s2mm_tvalid(s_tvalid), .s_axis_s2mm_tready(s_tready),
    .s_axis_s2mm_tlast(s_tlast)
  );

  // ------------------------------------------------------------------ memory and simple AXI4 slaves
  logic [63:0] mem [0:4095];
  int errors = 0, checks = 0;
  task automatic chk(input logic cond, input string msg);
    checks++;
    if (!cond) begin
      errors++;
      if (errors < 20) $display("FAIL: %s", msg);
    end
  endtask

  // read slave queue
  logic [31:0] rq_addr [0:15];
  logic [7:0]  rq_len  [0:15];
  int rq_w = 0, rq_r = 0, rq_n = 0;
  int rbeat = 0;
  int r_bursts = 0;
  assign ar_ready = (rq_n < 16);
  assign rd_valid = (rq_n > 0);
  assign rd_data  = mem[((rq_addr[rq_r] >> 3) + rbeat) & 12'hFFF];
  assign rd_last  = (rbeat == int'(rq_len[rq_r]));
  assign rd_resp  = 2'b00;
  wire ar_fire = ar_valid && ar_ready;
  wire r_fire  = rd_valid && rd_ready;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rq_w <= 0; rq_r <= 0; rq_n <= 0; rbeat <= 0; r_bursts <= 0;
    end else begin
      if (ar_fire) begin
        rq_addr[rq_w] <= ar_addr;
        rq_len[rq_w]  <= ar_len;
        rq_w <= (rq_w == 15) ? 0 : rq_w + 1;
        r_bursts <= r_bursts + 1;
        checks++;
        if (ar_size != 3'b011) begin errors++; $display("FAIL: read arsize %0d", ar_size); end
        if (ar_burst != 2'b01) begin errors++; $display("FAIL: read arburst %0d", ar_burst); end
        if ((int'(ar_addr[11:0]) + (int'(ar_len) + 1) * 8) > 4096) begin
          errors++; $display("FAIL: read burst crosses 4K addr %08x len %0d", ar_addr, ar_len);
        end
      end
      if (r_fire) begin
        if (rd_last) begin rbeat <= 0; rq_r <= (rq_r == 15) ? 0 : rq_r + 1; end
        else rbeat <= rbeat + 1;
      end
      case ({ar_fire, r_fire && rd_last})
        2'b10: rq_n <= rq_n + 1;
        2'b01: rq_n <= rq_n - 1;
        default: ;
      endcase
    end
  end

  // write slave: one burst in flight at a time, B responses may be delayed
  logic        w_active = 0;
  logic [31:0] w_addr_q = 0;
  logic [7:0]  w_len_q = 0;
  int          w_idx = 0;
  int          b_pending = 0;
  int          w_bursts = 0;
  logic        w_ready_raw;
  logic        b_valid_raw;

  // throttle to exercise backpressure: toggle ready periodically
  logic [7:0] tcnt = 8'd0;
  always_ff @(posedge clk) begin
    if (!rst_n) begin w_ready_raw <= 1'b1; b_valid_raw <= 1'b1; tcnt <= 8'd0; end
    else begin
      tcnt <= tcnt + 8'd1;
      w_ready_raw <= (tcnt[1] | tcnt[3]);
      b_valid_raw <= (tcnt[2] | tcnt[5]);
    end
  end
  assign aw_ready = !w_active;
  assign wr_ready = w_active && w_ready_raw;
  assign wr_bvalid = (b_pending > 0) && b_valid_raw;
  assign wr_resp = 2'b00;
  wire aw_fire = aw_valid && aw_ready;
  wire w_fire  = wr_valid && wr_ready;
  wire b_fire  = wr_bvalid && wr_bready;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      w_active <= 0; w_addr_q <= 0; w_len_q <= 0; w_idx <= 0; b_pending <= 0; w_bursts <= 0;
    end else begin
      if (aw_fire) begin
        w_active <= 1; w_addr_q <= aw_addr; w_len_q <= aw_len; w_idx <= 0;
        w_bursts <= w_bursts + 1;
        checks++;
        if (aw_size != 3'b011) begin errors++; $display("FAIL: write awsize %0d", aw_size); end
        if (aw_burst != 2'b01) begin errors++; $display("FAIL: write awburst %0d", aw_burst); end
        if ((int'(aw_addr[11:0]) + (int'(aw_len) + 1) * 8) > 4096) begin
          errors++; $display("FAIL: write burst crosses 4K addr %08x len %0d", aw_addr, aw_len);
        end
      end
      if (w_fire) begin
        mem[((w_addr_q >> 3) + w_idx) & 12'hFFF] <= wr_data;
        checks++;
        if (wr_strb != 8'hFF) begin errors++; $display("FAIL: wstrb %02x", wr_strb); end
        if (w_idx == int'(w_len_q)) begin
          checks++;
          if (!wr_last) begin errors++; $display("FAIL: missing wlast"); end
          w_active <= 0;
          b_pending <= b_pending + 1;
        end else begin
          if (wr_last) begin errors++; $display("FAIL: early wlast"); end
          w_idx <= w_idx + 1;
        end
      end
      if (b_fire) b_pending <= b_pending - 1;
      if (w_fire && (w_idx == int'(w_len_q)) && b_fire)
        b_pending <= b_pending; // both a burst finished and an old response retired
    end
  end

  // ------------------------------------------------------------------ AXI-Lite tasks
  task automatic axil_wr(input [11:0] a, input [31:0] d);
    @(negedge clk);
    awaddr = a; awvalid = 1; wdata = d; wvalid = 1;
    while (!(awready && wready)) @(negedge clk);
    @(negedge clk);
    awvalid = 0; wvalid = 0;
    while (!bvalid) @(negedge clk);
    @(negedge clk);
  endtask
  task automatic axil_rd(input [11:0] a, output [31:0] d);
    @(negedge clk);
    araddr = a; arvalid = 1;
    while (!arready) @(negedge clk);
    @(negedge clk);
    arvalid = 0;
    while (!rvalid) @(negedge clk);
    d = rdata;
    @(negedge clk);
  endtask

  // ------------------------------------------------------------------ stream sink/source for the two tests
  logic sink_ready_rand;
  logic [15:0] lfsr = 16'hACE1;
  always_ff @(posedge clk) begin
    lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    sink_ready_rand <= lfsr[0] | lfsr[3];
  end
  assign m_tready = sink_ready_rand;

  int rx_count = 0;
  logic rx_last_seen = 0;
  function automatic logic [63:0] rx_pattern(input int n);
    rx_pattern = 64'hA5A5_0000_0000_0000 ^ (64'(n) * 64'h0102_0304_0506_0708);
  endfunction
  always_ff @(posedge clk) begin
    if (!rst_n) begin rx_count <= 0; rx_last_seen <= 0; end
    else if (m_tvalid && m_tready) begin
      checks++;
      if (m_tdata !== rx_pattern(rx_count)) begin
        errors++;
        if (errors < 20) $display("FAIL: read beat %0d got %016x", rx_count, m_tdata);
      end
      if (m_tkeep !== 8'hFF) begin errors++; $display("FAIL: tkeep %02x", m_tkeep); end
      if (m_tlast !== (rx_count == 299)) begin
        errors++;
        if (errors < 20) $display("FAIL: read tlast at beat %0d is %0b", rx_count, m_tlast);
      end
      if (m_tlast) rx_last_seen <= 1'b1;
      rx_count <= rx_count + 1;
    end
  end

  function automatic [63:0] tx_word_next(input int n);
    tx_word_next = 64'h5A5A_FFFF_0000_0000 ^ (64'(n) * 64'h1111_2222_3333_4444);
  endfunction
  int tx_count = 0;
  always_ff @(posedge clk) begin
    if (!rst_n) begin s_tvalid <= 0; s_tdata <= 0; s_tlast <= 0; tx_count <= 0; end
    else begin
      if (s_tvalid && s_tready) begin
        tx_count <= tx_count + 1;
        if (tx_count == 299) begin
          s_tvalid <= 0; s_tlast <= 0;
        end else begin
          s_tdata <= tx_word_next(tx_count + 1);
          s_tlast <= ((tx_count + 1) == 299);
        end
      end else if (!s_tvalid && tx_count < 300 && (lfsr[1] | lfsr[4])) begin
        s_tvalid <= 1;
        s_tdata  <= tx_word_next(tx_count);
        s_tlast  <= (tx_count == 299);
      end
    end
  end

  logic [31:0] st;

  initial begin
    // memory image for read test: beats at byte 0x1080 + i*8
    for (int i = 0; i < 4096; i++) mem[i] = 64'h0;
    for (int i = 0; i < 300; i++) mem[(32'h1F80 >> 3) + i] = rx_pattern(i);

    repeat (5) @(posedge clk);
    @(negedge clk) rst_n = 1'b1;
    repeat (3) @(posedge clk);

    // ---- test 1: DDR -> stream, 300 beats crossing a 4 KB page
    axil_wr(12'h008, 32'h0000_1F80);
    axil_wr(12'h00C, 32'd300);
    axil_wr(12'h000, 32'h1);
    wait (rx_count == 300);
    repeat (10) @(negedge clk);
    chk(rx_last_seen, "read stream tlast seen");
    axil_rd(12'h004, st);
    chk(st[1] == 1'b1, "act done bit");
    chk(st[2] == 1'b0, "act err clear");
    chk(r_bursts > 1, "read split into bursts");
    chk(rq_n == 0, "all read bursts consumed");
    $display("DMA_FOLD read: beats %0d bursts %0d status %08x", rx_count, r_bursts, st);

    // ---- test 2: stream -> DDR, 300 beats crossing a 4 KB page
    axil_wr(12'h010, 32'h0000_3F80);
    axil_wr(12'h014, 32'd300);
    axil_wr(12'h000, 32'h2);
    // wait for write done
    for (int t = 0; t < 20000; t++) begin
      axil_rd(12'h004, st);
      if (st[4]) break;
      @(negedge clk);
    end
    repeat (10) @(negedge clk);
    chk(st[4] == 1'b1, "res done bit");
    chk(st[5] == 1'b0, "res err clear");
    chk(w_bursts > 1, "write split into bursts");
    for (int i = 0; i < 300; i++) begin
      checks++;
      if (mem[(32'h3F80 >> 3) + i] !== tx_word_next(i)) begin
        errors++;
        if (errors < 20) $display("FAIL: write beat %0d got %016x want %016x",
                                   i, mem[(32'h3F80 >> 3) + i], tx_word_next(i));
      end
    end
    $display("DMA_FOLD write: beats %0d bursts %0d status %08x", tx_count, w_bursts, st);

    if (errors == 0) $display(" PASS: DMA_FOLD, %0d checks, 0 failures", checks);
    else             $display("FAIL: DMA_FOLD %0d failures of %0d", errors, checks);
    $finish;
  end
endmodule
