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
  // the ring, disabled for the store load phase
  logic [AW-1:0] win_base = '0, win_blk = '0, win_bcnt;
  logic [4:0]    win_n = 5'd0, credits, win_w;
  logic          win_start = 1'b0;
  logic          ring_mode = 1'b0;
  logic          clr = 1'b1;
  logic          s_valid = 1'b0;
  payload_t      s_block[BLOCK];
  scale_t        s_scale = '0;
  logic          s_ready;
  logic          wr_en;
  logic [AW-1:0] wr_addr;
  payload_t      wr_block[BLOCK];
  scale_t        wr_scale;
  logic [31:0]   words;

  dma_bridge #(.AW(AW)) dut (.clk(clk), .clr(clr), .base_addr(BASE), .s_valid(s_valid), .s_block(s_block), .s_scale(s_scale),
                             .s_ready(s_ready), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block),
                             .wr_scale(wr_scale), .words(words), .nbytes(),
                             .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(win_start),
                             .credits(credits), .win_w(win_w), .win_bcnt(win_bcnt));

  always #5 clk = ~clk;

  // A WATCHDOG. Without it a bench that spins in a `while (!ready)` holds xsim forever: measured, twenty two
  // minutes of a hung simulator and no output at all. A gate must fail, and it must fail with a reason.
  initial begin
    #80000;
    $display("FAIL %s: watchdog, the bench is spinning in a wait", NAME);
    $fatal(1, "%s watchdog", NAME);
  end

  logic [7:0]  wsc [MAXW];
  logic [3:0]  wpl [MAXW][BLOCK];
  int          nw = 0;

  int          checks = 0, fails = 0, nwords = 0, nblocks = 0;
  logic [7:0]  q_s [$];
  int          q_p [$];
  logic [AW-1:0] q_a [$];        // the address each block must land on, in ring mode

  // ------------------------------------------------------------------ the monitor
  // THE WRITE IS SAMPLED ON THE CLOCK EDGE ITSELF, NOT A NANOSECOND AFTER IT. The bridge used to raise `wr_en` one clock
  // AFTER the block completed, so the address was still held in a register and a delayed sample was right. It now takes a
  // whole block per clock and writes on the same edge, so `wr_addr` is the CURRENT address at the edge and the next one
  // after it. Sampling after the edge read every address one too high: measured, `word 2 addr got 5 want 4`, eighty nine
  // failures out of one thousand five hundred and ninety seven checks, and the bridge was right.
  always @(posedge clk) begin
    if (wr_en) begin
      if (q_s.size() == 0) begin
        fails++;
        $display("FAIL %s: a word was written with nothing expected", NAME);
      end else begin
        logic [7:0] es;
        logic [AW-1:0] want_a;
        es = q_s.pop_front();
        nwords++;
        checks += BLOCK + 2;
        if (wr_scale !== es) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: word %0d scale got %h want %h", NAME, nwords, wr_scale, es);
        end
        want_a = ring_mode ? (q_a.size() > 0 ? q_a.pop_front() : 'x) : AW'(BASE + nwords - 1);
        if (wr_addr !== want_a) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: word %0d addr got %0d want %0d", NAME, nwords, wr_addr, want_a);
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

  // ------------------------------------------------------------------ the byte driver
  // WAIT FOR ROOM FIRST, THEN PRESENT THE BYTE FOR EXACTLY ONE ACCEPTING CLOCK. My first ring driver presented the
  // byte, waited a full cycle, and only then asked whether the bridge was ready. On the LAST byte of a full ring that
  // question comes after the bridge has legitimately pulled `s_ready` low, so the bench spun forever. Measured: a hung
  // simulator and no output. The bridge was right and the bench was wrong.
  // ONE WHOLE BLOCK PER CALL. The bridge takes a block per clock now, so the store file's sixteen payloads and its scale
  // go in together. The wait has to come FIRST, for the reason the comment above records.
  // THE BLOCK IS READ FROM THE MODULE SCOPE, not passed as an array argument. Passing a row of a two dimensional array
  // into a one dimensional port fails to compile with `elements must both be signed or both be unsigned`, and this is
  // the shortest way round it.
  // A BLOCK WHOSE PAYLOADS ARE 0 TO 15 AND WHOSE SCALE IS GIVEN. Three places in this bench send exactly that shape, and
  // they used to send seventeen bytes one at a time.
  task automatic send_flat(input logic [7:0] sc);
    for (int b = 0; b < BLOCK; b++) s_block[b] = payload_t'(b);
    s_scale = scale_t'(sc);
    while (!s_ready) @(negedge clk);
    s_valid = 1'b1;
    @(negedge clk);
    s_valid = 1'b0;
  endtask

  task automatic send_block(input int w);
    for (int b = 0; b < BLOCK; b++) s_block[b] = payload_t'(wpl[w][b]);
    s_scale = scale_t'(wsc[w]);
    while (!s_ready) @(negedge clk);
    s_valid = 1'b1;
    @(negedge clk);
    s_valid = 1'b0;
  endtask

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
      send_block(w);
      repeat (($urandom % 3)) @(negedge clk);
    end
    s_valid = 1'b0;
    repeat (10) @(negedge clk);

    // THE STORE PHASE TOTALS ARE CHECKED HERE, before the ring clears the bridge. They were at the end of the bench and
    // the ring's clear had already reset both counters, so they read nine against eighty and failed on a correct bridge.
    checks += 2;
    if (nwords != nblocks) begin
      fails++;
      $display("FAIL %s: %0d words written for %0d blocks", NAME, nwords, nblocks);
    end
    if (words !== 32'(nblocks)) begin
      fails++;
      $display("FAIL %s: the word counter says %0d, want %0d", NAME, words, nblocks);
    end

    // ---------------------------------------------------------------- the ring
    // FOUR WINDOWS OF TWO BLOCKS from address eight. The bridge must place the blocks 8 9 10 11 12 13 14 15, report
    // four windows waiting, then REFUSE the next byte, because all four windows are full and nobody has taken one.
    // One take returns one window of space, and the ninth block must land back on eight.
    ring_mode = 1'b1;
    win_base  = AW'(8);
    win_blk   = AW'(2);
    win_n     = 3'd4;
    clr = 1'b1;
    @(negedge clk);
    clr = 1'b0;
    @(negedge clk);

    for (int w = 0; w < 8; w++) begin
      q_s.push_back(8'(w));
      for (int i = 0; i < BLOCK; i++) q_p.push_back(i);
      q_a.push_back(AW'(8 + w));
      send_flat(8'(w));
      repeat (($urandom % 2)) @(negedge clk);
    end
    repeat (4) @(negedge clk);
    checks += 3;
    if (credits !== 3'd4) begin
      fails++;
      $display("FAIL %s: after four windows credits is %0d, want 4", NAME, credits);
    end
    if (win_w !== 3'd0) begin
      fails++;
      $display("FAIL %s: the ring is filling window %0d, want 0 after the wrap", NAME, win_w);
    end
    if (win_bcnt !== 16'(0)) begin
      fails++;
      $display("FAIL %s: the block counter says %0d, want 0 after four complete windows", NAME, win_bcnt);
    end
    // THE FLOW CONTROL. With every window full the bridge must not take a byte.
    @(negedge clk);
    checks += 1;
    if (s_ready !== 1'b0) begin
      fails++;
      $display("FAIL %s: a full ring still accepts bytes, the stream would overwrite a window", NAME);
    end
    // one take returns one window
    win_start = 1'b1;
    @(negedge clk);
    win_start = 1'b0;
    @(negedge clk);
    checks += 2;
    if (credits !== 3'd3) begin
      fails++;
      $display("FAIL %s: after one take credits is %0d, want 3", NAME, credits);
    end
    if (s_ready !== 1'b1) begin
      fails++;
      $display("FAIL %s: after one take the bridge still refuses bytes", NAME);
    end
    // THE NINTH BLOCK WRAPS TO THE BASE OF THE RING and it is only the FIRST block of window zero, because a window
    // holds two blocks. The bridge must place it on address eight and must NOT report a new credit yet.
    q_s.push_back(8'h9);
    for (int i = 0; i < BLOCK; i++) q_p.push_back(i);
    q_a.push_back(AW'(8));
    send_flat(8'h9);
    repeat (4) @(negedge clk);
    checks += 2;
    if (credits !== 3'd3 || win_w !== 3'd0) begin
      fails++;
      $display("FAIL %s: after one block of the wrapped window credits is %0d and window %0d, want 3 and 0",
               NAME, credits, win_w);
    end
    if (win_bcnt !== 16'd1) begin
      fails++;
      $display("FAIL %s: the wrapped window holds %0d blocks, want 1", NAME, win_bcnt);
    end
    // the tenth block completes window zero again, on address nine
    q_s.push_back(8'hA);
    for (int i = 0; i < BLOCK; i++) q_p.push_back(i);
    q_a.push_back(AW'(9));
    send_flat(8'hA);
    repeat (4) @(negedge clk);
    checks += 2;
    if (credits !== 3'd4 || win_w !== 3'd1) begin
      fails++;
      $display("FAIL %s: after the wrap credits is %0d and window %0d, want 4 and 1", NAME, credits, win_w);
    end
    if (win_bcnt !== 16'd0) begin
      fails++;
      $display("FAIL %s: the wrapped window holds %0d blocks, want 0 after it completed", NAME, win_bcnt);
    end

    // the ring must have counted its own words from its own clear
    checks += 1;
    if (words !== 32'd10) begin
      fails++;
      $display("FAIL %s: the ring phase wrote %0d words, want 10", NAME, words);
    end
    if (fails == 0) $display("%s PASS: %0d blocks, %0d checks, 0 failures", NAME, nblocks, checks);
    else            $display("%s FAIL: %0d blocks, %0d checks, %0d failures", NAME, nblocks, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
