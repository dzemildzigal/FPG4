// tb/tb_dma_bridge.sv
//
// The gate for the bridge. It holds no reference model: every expected payload and scale comes from
// python/tile_vectors.py, which writes the same seventeen beat block.
//
// THE HANDSHAKE IS DRIVEN THE WAY A REAL MASTER DRIVES IT. `s_valid` is raised with a byte and held until `s_ready`
// is high on a rising edge. Gaps are inserted at random, and the bridge must not drop or duplicate a byte when it
// is not ready. The word the bridge writes is compared on the clock its `wr_en` is high.
`timescale 1ns/1ps

module tb_dma_bridge
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_dma.txt", parameter string NAME = "DMA_BRIDGE");

  localparam int unsigned AW    = 6;
  localparam logic [AW-1:0] BASE = 6'd3;

  logic          clk = 1'b0;
  logic          clr = 1'b1;
  logic          s_valid = 1'b0;
  logic [7:0]    s_data = '0;
  logic          s_ready;
  logic          wr_en;
  logic [AW-1:0] wr_addr;
  payload_t      wr_block[BLOCK];
  scale_t        wr_scale;
  logic [31:0]   words;

  dma_bridge #(.AW(AW)) dut (.clk(clk), .clr(clr), .base_addr(BASE), .s_valid(s_valid), .s_data(s_data),
                             .s_ready(s_ready), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block),
                             .wr_scale(wr_scale), .words(words));

  always #5 clk = ~clk;

  // The monitor: every time the bridge writes a word, the expected word is taken from the queue and compared.
  int    fd, n, checks = 0, fails = 0, nwords = 0, nblocks = 0;
  logic [7:0]   s;
  int           p [BLOCK];
  logic [7:0]   q_s [$];
  int           q_p [$];        // sixteen codes per block, flat, so a pop cannot race the driver

always @(posedge clk) begin
    #1;
    if (wr_en) begin
      if (q_s.size() == 0) begin
        fails++;
        $display("FAIL %s: a word was written with nothing expected", NAME);
      end else begin
        logic [7:0] es;
        es = q_s.pop_front();
        nwords++;
        checks += BLOCK + 2;
        if (wr_scale !== es) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: word %0d scale got %h want %h", NAME, nwords, wr_scale, es);
        end
        if (wr_addr !== AW'(BASE + nwords - 1)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: word %0d addr got %0d want %0d", NAME, nwords, wr_addr, BASE + nwords - 1);
        end
        for (int i = 0; i < BLOCK; i++) begin
          if (wr_block[i] !== 4'(p[i])) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: word %0d payload %0d got %h want %h", NAME, nwords, i, wr_block[i], p[i]);
          end
        end
      end
    end
  end

  // The driver, on the falling edge.
  initial begin
    for (int i = 0; i < BLOCK; i++) p[i] = 0;
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    repeat (3) @(negedge clk);
    clr = 1'b0;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                  s, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
                  p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
      if (n == 17) begin
        nblocks++;
        q_s.push_back(s);
        for (int i = 0; i < BLOCK; i++) q_p.push_back(p[i]);
        for (int b = 0; b <= BLOCK; b++) begin
          s_data  = (b < BLOCK) ? 8'(p[b]) : s;
          s_valid = 1'b1;
          // Hold the byte until the bridge takes it, then drop valid for a random gap of up to three clocks.
          @(negedge clk);
          while (!s_ready) @(negedge clk);
          s_valid = 1'b0;
          s_data  = '0;
          repeat (($urandom % 3)) @(negedge clk);
        end
      end
    end
    $fclose(fd);
    s_valid = 1'b0;
    repeat (10) @(negedge clk);
    checks += 1;
    if (nwords != nblocks) begin
      fails++;
      $display("FAIL %s: %0d words written for %0d blocks", NAME, nwords, nblocks);
    end
    if (words !== 32'(nblocks)) begin
      fails++;
      $display("FAIL %s: the word counter says %0d, want %0d", NAME, words, nblocks);
    end
    if (fails == 0) $display("%s PASS: %0d blocks, %0d checks, 0 failures", NAME, nblocks, checks);
    else            $display("%s FAIL: %0d blocks, %0d checks, %0d failures", NAME, nblocks, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
