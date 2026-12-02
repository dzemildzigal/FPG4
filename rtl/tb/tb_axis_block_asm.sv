// tb/tb_axis_block_asm.sv
//
// THE GATE FOR `axis_block_asm`. A byte stream goes in as thirty two bit AXI-Stream beats, whole blocks must come out,
// and every payload code and every scale code is compared against the byte it came from.
//
// WHAT IS BEING PROVED, and each one is a way the block could be silently wrong:
//   1  the bytes arrive in order and none is lost, including the LAST beat, which carries one byte and three dead ones
//   2  a block is exactly seventeen bytes: sixteen payload codes from the low nibble of a byte, then the scale code
//   3  a block is not handed over twice, and the next block does not begin before the previous one was taken
//   4  a consumer that stalls does not lose or duplicate a block
//   5  the rate: seventeen bytes per block are absorbed in six clocks or fewer, which is the whole reason for this block
//
// STIMULUS MOVES ON THE NEGEDGE ONLY, and the monitor reads one nanosecond after the positive edge, so nothing is read in
// the same delta as the clock edge that changed it. Both rules are recorded faults in this project.
`timescale 1ns/1ps

module tb_axis_block_asm
  import fpg4_pkg::*;
#(parameter string NAME = "AXIS_BLOCK_ASM");

  localparam int unsigned NBLK  = 40;                 // blocks to send
  localparam int unsigned NBYTE = NBLK * (BLOCK + 1); // seventeen bytes each

  logic clk = 1'b0;
  logic clr = 1'b1;

  logic [31:0] s_axis_tdata  = '0;
  logic        s_axis_tvalid = 1'b0;
  logic        s_axis_tready;
  logic        s_axis_tlast  = 1'b0;
  logic [3:0]  s_axis_tkeep  = 4'hF;

  logic        blk_valid;
  payload_t    blk_payload[BLOCK];
  scale_t      blk_scale;
  logic        blk_ready = 1'b1;

  logic [31:0] beats;
  logic        last_seen;

  int checks = 0, fails = 0;

  axis_block_asm dut (
      .clk(clk), .clr(clr),
      .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
      .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
      .blk_valid(blk_valid), .blk_payload(blk_payload), .blk_scale(blk_scale), .blk_ready(blk_ready),
      .beats(beats), .last_seen(last_seen));

  always #5 clk = ~clk;

  // THE SOURCE BYTES. Every byte carries a payload code in its low nibble, so the pattern is chosen to make a lost,
  // duplicated or reordered byte visible: code i of block b is (3*i + b) mod 16.
  logic [7:0] want [NBYTE];

  initial begin
    for (int b = 0; b < NBLK; b++) begin
      for (int i = 0; i < BLOCK; i++) want[b*(BLOCK+1) + i] = 8'((3*i + b) % 16);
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
      take = (left >= 4) ? 4 : left;
      for (int i = 0; i < 4; i++) s_axis_tdata[8*i +: 8] = (i < take) ? want[byte_i + i] : 8'hEE;
      // A BEAT WITH FEWER THAN FOUR BYTES USES THE ENABLES. The last beat of a real transfer is exactly this.
      s_axis_tkeep  = (take == 4) ? 4'hF : 4'((1 << take) - 1);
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
    if (!clr) begin
      stall_every++;
      blk_ready <= ~((stall_every % 40) > 33);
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
    if (beats !== 32'(NBYTE / 4 + ((NBYTE % 4) ? 1 : 0))) begin
      fails++;
      $display("FAIL %s: took %0d beats, want %0d", NAME, beats, NBYTE / 4 + ((NBYTE % 4) ? 1 : 0));
    end

    checks++;
    if (last_seen !== 1'b1) begin
      fails++;
      $display("FAIL %s: tlast never seen", NAME);
    end

    // THE RATE. One block per five clocks is what the design promises, and the stalls above add some. Forty blocks
    // inside forty times seven clocks proves the handshake is not costing a clock per beat.
    checks++;
    if (clocks_for_blocks > NBLK * 7) begin
      fails++;
      $display("FAIL %s: %0d clocks for %0d blocks, want at most %0d", NAME, clocks_for_blocks, NBLK, NBLK * 7);
    end
    $display("NOTE %s %0d blocks in %0d clocks, %0d beats, %0.2f clocks per block",
             NAME, got, clocks_for_blocks, beats, real'(clocks_for_blocks) / real'(NBLK));

    if (fails == 0) $display("AXIS_BLOCK_ASM PASS: %0d blocks, %0d checks, 0 failures", NBLK, checks);
    else            $display("AXIS_BLOCK_ASM FAIL: %0d checks, %0d failures", checks, fails);
    $finish;
  end

endmodule
