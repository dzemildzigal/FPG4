// tb/tb_dma_bridge.sv
//
// The gate for the bridge. It holds no reference model: every expected payload and scale comes from
// python/tile_vectors.py, which writes the same seventeen beat block.
//
// THE FILE IS READ ONCE, INTO ARRAYS, BEFORE ANYTHING IS DRIVEN. My first version read it while it drove, so a
// read that failed left the bench with nothing to drive and nothing to compare, and it reported PASS on zero
// blocks. A bench that can pass on no data is not a bench: this one prints how many blocks it read and stops if
// the answer is zero.
//
// THE HANDSHAKE IS DRIVEN THE WAY A REAL MASTER DRIVES IT. `s_valid` is raised with a byte and held until `s_ready`
// is high on a rising edge, then dropped for a random gap. The bridge must not drop or duplicate a byte.
`timescale 1ns/1ps

module tb_dma_bridge
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_dma.txt", parameter string NAME = "DMA_BRIDGE");

  localparam int unsigned AW    = 6;
  localparam int unsigned MAXW  = 256;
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
                             .wr_scale(wr_scale), .words(words), .nbytes());

  always #5 clk = ~clk;

  logic [7:0]  wsc [MAXW];
  logic [3:0]  wpl [MAXW][BLOCK];
  int          nw = 0;

  int          checks = 0, fails = 0, nwords = 0, nblocks = 0;
  logic [7:0]  q_s [$];
  int          q_p [$];

  // ------------------------------------------------------------------ the monitor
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
          int want_code;
          want_code = q_p.pop_front();
          if (wr_block[i] !== 4'(want_code)) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: word %0d payload %0d got %h want %0d", NAME, nwords, i, wr_block[i], want_code);
          end
        end
      end
    end
  end

  // ------------------------------------------------------------------ the driver
  int fd, n, m;
  int pv [BLOCK];
  logic [7:0] sv;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while (!$feof(fd) && nw < MAXW) begin
      m = $fscanf(fd, "%h %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                  sv, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
                  pv[8], pv[9], pv[10], pv[11], pv[12], pv[13], pv[14], pv[15]);
      if (m == 17) begin
        wsc[nw] = sv;
        for (int i = 0; i < BLOCK; i++) wpl[nw][i] = 4'(pv[i]);
        nw++;
      end else if (m < 0) begin
        break;
      end
    end
    $fclose(fd);
    $display("NOTE %s read %0d blocks of %0d parameters each", NAME, nw, 17);
    if (nw == 0) $fatal(1, "%s: the vector file gave no block, so this bench has nothing to prove", NAME);

    repeat (3) @(negedge clk);
    clr = 1'b0;
    for (int w = 0; w < nw; w++) begin
      nblocks++;
      q_s.push_back(wsc[w]);
      for (int i = 0; i < BLOCK; i++) q_p.push_back(int'(wpl[w][i]));
      for (int b = 0; b <= BLOCK; b++) begin
        s_data  = (b < BLOCK) ? 8'(wpl[w][b]) : wsc[w];
        s_valid = 1'b1;
        @(negedge clk);
        while (!s_ready) @(negedge clk);
        s_valid = 1'b0;
        s_data  = '0;
        repeat (($urandom % 3)) @(negedge clk);
      end
    end
    s_valid = 1'b0;
    repeat (10) @(negedge clk);
    checks += 2;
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
