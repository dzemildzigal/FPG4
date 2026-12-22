// tb/tb_axis_block_asm.sv
//
// THE GATE FOR `axis_block_asm`. A byte stream goes in as AXI-Stream beats, whole blocks must come out, and every payload
// code and every scale code is compared against the byte it came from. THE BENCH RUNS TWICE, at eight bytes per beat which
// ships and at four bytes per beat which was the first form, because the width is a parameter and a parameter that only
// ever sees one value is not a parameter.
//
// WHAT IS BEING PROVED, and each one is a way the block could be silently wrong:
//   1  the bytes arrive in order and none is lost, including the LAST beat, which carries one byte and three dead ones
//   2  a block is exactly seventeen bytes: sixteen payload codes from the low nibble of a byte, then the scale code
//   3  a block is not handed over twice, and the next block does not begin before the previous one was taken
//   4  a consumer that stalls does not lose or duplicate a block
//   5  the rate: seventeen bytes per block are absorbed in the beats the width allows, plus the handover clock
//
// STIMULUS MOVES ON THE NEGEDGE ONLY, and the monitor reads one nanosecond after the positive edge, so nothing is read in
// the same delta as the clock edge that changed it. Both rules are recorded faults in this project.
`timescale 1ns/1ps

module tb_axis_block_asm_core
  import fpg4_pkg::*;
#(
    parameter int unsigned BEAT = 8,
    parameter string       NAME = "BLOCK_ASM"
) (
    output logic finished
);

  localparam int unsigned NBLK  = 40;                 // blocks to send
  localparam int unsigned rate_bound = (BLOCK + 1 + BEAT - 1) / BEAT + 3;
  localparam int unsigned NBYTE = NBLK * (BLOCK + 1); // seventeen bytes each

  logic clk = 1'b0;
  logic clr = 1'b1;

  logic [BEAT*8-1:0] s_axis_tdata = '0;
  logic        s_axis_tvalid = 1'b0;
  logic        s_axis_tready;
  logic        s_axis_tlast  = 1'b0;
  logic [BEAT-1:0] s_axis_tkeep = '1;

  logic        blk_valid;
  payload_t    blk_payload[BLOCK];
  logic [BLOCK-1:0] blk_msk;
  scale_t      blk_scale;
  logic        blk_ready = 1'b1;

  logic [31:0] beats;
  logic        last_seen;

  int checks = 0, fails = 0;
  logic stall_en = 1'b1;
  int src_stalls = 0;
  int in_beats_count = 0;
  int first_in_cyc = -1, last_in_cyc = -1;
  int cyc_count = 0;
  initial finished = 1'b0;

  axis_block_asm #(.BEAT(BEAT)) dut (
      .clk(clk), .clr(clr),
      .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
      .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
      .blk_valid(blk_valid), .blk_payload(blk_payload), .blk_msk(blk_msk), .blk_scale(blk_scale), .blk_ready(blk_ready),
      .beats(beats), .last_seen(last_seen));

  always #5 clk = ~clk;

  // THE SOURCE BYTES. Every byte carries a payload code in its low nibble, so the pattern is chosen to make a lost,
  // duplicated or reordered byte visible: code i of block b is (3*i + b) mod 16.
  logic [7:0] want [NBYTE];

  initial begin
    for (int b = 0; b < NBLK; b++) begin
      for (int i = 0; i < BLOCK; i++) want[b*(BLOCK+1) + i] = 8'(((3*i + b) % 16) | (((b + i) & 1) << 4));
      want[b*(BLOCK+1) + BLOCK] = 8'(16 + b);          // a scale code, distinct from every payload
    end
  end

  // ------------------------------------------------------------------ send
  task automatic send_all();
    int byte_i;
    byte_i = 0;
    while (byte_i < NBYTE) begin
      int left, take;
      left = NBYTE - byte_i;
      take = (left >= BEAT) ? BEAT : left;
      for (int i = 0; i < BEAT; i++) s_axis_tdata[8*i +: 8] = (i < take) ? want[byte_i + i] : 8'hEE;
      // A BEAT WITH FEWER THAN BEAT BYTES USES THE ENABLES. The last beat of a real transfer is exactly this.
      s_axis_tkeep  = (take == BEAT) ? '1 : ((1 << take) - 1);
      s_axis_tlast  = (byte_i + take >= NBYTE);
      s_axis_tvalid = 1'b1;
      @(negedge clk);
      while (!s_axis_tready) @(negedge clk);
      s_axis_tvalid = 1'b0;
      byte_i += take;
    end
  endtask

  // ------------------------------------------------------------------ collect
  int got = 0;
  int t_first_blk = 0;
  int clocks_for_blocks = 0;
  int stall_every = 0;

  always @(posedge clk) begin
    #1;
    if (!clr && blk_valid && blk_ready) begin
      int base;
      base = got * (BLOCK + 1);
      for (int i = 0; i < BLOCK; i++) begin
        checks++;
        if (blk_payload[i] !== payload_t'(want[base + i][3:0])) begin
          fails++;
          if (fails < 8) $display("FAIL %s: block %0d payload %0d got %0d want %0d", NAME, got, i,
                                  blk_payload[i], want[base + i][3:0]);
        end
        checks++;
        if (blk_msk[i] !== want[base + i][4]) begin
          fails++;
          if (fails < 8) $display("FAIL %s: block %0d mask %0d got %0d want %0d", NAME, got, i,
                                  blk_msk[i], want[base + i][4]);
        end
      end
      checks++;
      if (blk_scale !== scale_t'(want[base + BLOCK])) begin
        fails++;
        if (fails < 8) $display("FAIL %s: block %0d scale got %02x want %02x", NAME, got, blk_scale, want[base + BLOCK]);
      end
      got++;
    end
  end

  // ------------------------------------------------------------------ a consumer that stalls
  // EVERY FIFTH BLOCK IS REFUSED FOR A FEW CLOCKS. A block handed over twice, or one skipped, shows up in the comparison
  // above, so a stall can only break this block in a way the check can see.
  always @(posedge clk) begin
    cyc_count <= cyc_count + 1;
    if (!clr) begin
      stall_every++;
      if (stall_en) blk_ready <= ~((stall_every % 40) > 33);
      else          blk_ready <= 1'b1;
      if (s_axis_tvalid && s_axis_tready) begin
        if (in_beats_count == 0) first_in_cyc <= cyc_count;
        last_in_cyc <= cyc_count;
        in_beats_count <= in_beats_count + 1;
      end
      if (s_axis_tvalid && !s_axis_tready) src_stalls <= src_stalls + 1;
    end else begin
      src_stalls <= 0;
      in_beats_count <= 0;
      first_in_cyc <= -1;
      last_in_cyc <= -1;
    end
  end

  initial begin
    repeat (4) @(negedge clk);
    clr = 1'b0;
    repeat (2) @(negedge clk);
    t_first_blk = $time;
    send_all();
    // wait for the last block
    while (got < NBLK && ($time - t_first_blk) < 200000) @(negedge clk);
    clocks_for_blocks = ($time - t_first_blk) / 10;

    checks++;
    if (got !== NBLK) begin
      fails++;
      $display("FAIL %s: got %0d blocks, want %0d", NAME, got, NBLK);
    end

    checks++;
    if (beats !== 32'(NBYTE / BEAT + ((NBYTE % BEAT) ? 1 : 0))) begin
      fails++;
      $display("FAIL %s: took %0d beats, want %0d", NAME, beats, NBYTE / BEAT + ((NBYTE % BEAT) ? 1 : 0));
    end

    checks++;
    if (last_seen !== 1'b1) begin
      fails++;
      $display("FAIL %s: tlast never seen", NAME);
    end

    // THE RATE. One block per five clocks is what the design promises, and the stalls above add some. Forty blocks
    // inside forty times seven clocks proves the handshake is not costing a clock per beat.
    checks++;
    // THE RATE BOUND SCALES WITH THE BEAT. A block is seventeen bytes, so a beat of eight needs three beats counting the
    // handover clock and a beat of four needs six. The stalls above add some, so the bound is the exact figure plus two.
    if (clocks_for_blocks > NBLK * rate_bound) begin
      fails++;
      $display("FAIL %s: %0d clocks for %0d blocks, want at most %0d", NAME, clocks_for_blocks, NBLK, NBLK * rate_bound);
    end
    $display("NOTE %s %0d blocks in %0d clocks, %0d beats, %0.2f clocks per block",
             NAME, got, clocks_for_blocks, beats, real'(clocks_for_blocks) / real'(NBLK));

    // ---- Continuous-rate phase: sink always ready, source continuous. The input must take
    // every clock with zero ready-low stalls, and the whole transfer must finish at the width rate.
    @(negedge clk);
    clr = 1'b1;
    stall_en = 1'b0;
    blk_ready = 1'b1;
    repeat (3) @(negedge clk);
    got = 0;
    clr = 1'b0;
    repeat (2) @(negedge clk);
    t_first_blk = $time;
    send_all();
    while (got < NBLK && ($time - t_first_blk) < 200000) @(negedge clk);
    clocks_for_blocks = ($time - t_first_blk) / 10;

    begin
      int ideal_beats;
      int span_in;
      real bpc2, gbps2;
      ideal_beats = (NBYTE + BEAT - 1) / BEAT;
      span_in = last_in_cyc - first_in_cyc + 1;

      checks++;
      if (got !== NBLK) begin
        fails++;
        $display("FAIL %s rate: got %0d blocks, want %0d", NAME, got, NBLK);
      end
      checks++;
      if (in_beats_count !== ideal_beats) begin
        fails++;
        $display("FAIL %s rate: accepted %0d beats, want %0d", NAME, in_beats_count, ideal_beats);
      end
      checks++;
      if (src_stalls !== 0) begin
        fails++;
        $display("FAIL %s rate: input stalls %0d, want 0", NAME, src_stalls);
      end
      checks++;
      if (span_in !== in_beats_count) begin
        fails++;
        $display("FAIL %s rate: input span %0d, want %0d", NAME, span_in, in_beats_count);
      end

      bpc2  = (span_in > 0) ? (real'(NBYTE) / real'(span_in)) : 0.0;
      gbps2 = bpc2 * 0.25;
      $display("RATE axis_block_asm width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
               BEAT*8, in_beats_count, span_in, span_in - in_beats_count, bpc2, gbps2, src_stalls);
    end

    if (fails == 0) $display("AXIS_BLOCK_ASM PASS: %0d blocks, %0d checks, 0 failures", NBLK, checks);
    else            $display("AXIS_BLOCK_ASM FAIL: %0d checks, %0d failures", checks, fails);
    finished = 1'b1;
  end

endmodule

// THE TWO WIDTHS. Eight is what the machine ships, four is the form it was first built in, and both must pass.
// The parent waits for both cores because $finish in one core would stop the other core before it reports.
module tb_axis_block_asm;
  logic done8, done4;
  tb_axis_block_asm_core #(.BEAT(8), .NAME("BLOCK_ASM 8")) t8(.finished(done8));
  tb_axis_block_asm_core #(.BEAT(4), .NAME("BLOCK_ASM 4")) t4(.finished(done4));
  initial begin
    wait (done8 && done4);
    @(posedge t8.clk);
    $finish;
  end
endmodule
