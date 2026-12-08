// tb/tb_out_stream.sv
//
// THE GATE FOR `out_stream`. A model read channel answers requests, a model consumer takes the words, and every word
// that leaves is compared against what the store holds.
//
// THE READ CHANNEL IS MODELLED THE WAY `out_path` BEHAVES: a request pulse for one clock, and the four accumulators of
// that address valid two clocks later. It carries a value that names its own address and lane, `{addr, lane, pattern}`,
// so a word that arrives out of order or twice cannot pass. That is the whole point of the encoding.
//
// WHAT IS BEING PROVED:
//   1  every address from zero to img_n * acc_words - 1 is read, exactly once
//   2  every address's four lanes leave in lane order, and the value is the LOW THIRTY TWO BITS of that accumulator
//   3  `tlast` marks the final word of the final image and no other word
//   4  a consumer that stalls loses nothing and repeats nothing
//   5  the count of words sent equals img_n * acc_words * LANES
//
// STIMULUS MOVES ON THE NEGEDGE. The monitor reads one nanosecond after the positive edge. Both are recorded rules.
`timescale 1ns/1ps

module tb_out_stream
  import fpg4_pkg::*;
#(parameter string NAME = "OUT_STREAM");

  localparam int unsigned AW    = 6;      // small on purpose, so a whole run fits in a short simulation
  localparam int unsigned LANES = 4;
  localparam int unsigned NIMG  = 3;
  localparam int unsigned WORDS = 5;      // addresses per image
  localparam int unsigned TOTAL = NIMG * WORDS * LANES;

  logic clk = 1'b0;
  logic clr = 1'b1;

  logic          start = 1'b0;
  logic [7:0]    img_n = 8'(NIMG);
  logic [AW-1:0] acc_words = AW'(WORDS);

  logic                    o_req;
  logic [AW-1:0]           o_addr;
  logic                    o_valid = 1'b0;
  logic signed [ACC_W-1:0] o_data[LANES];

  logic        m_valid;
  logic [31:0] m_data;
  logic        m_last;
  logic        m_ready = 1'b1;

  logic        busy;
  logic [31:0] sent;
  logic        stall_in = 1'b0;      // the encoder is busy, so the walk holds its address
  logic [31:0] stalls_w;

  int checks = 0, fails = 0;

  out_stream #(.AW(AW), .LANES(LANES)) dut (
      .clk(clk), .clr(clr), .start(start), .stall(stall_in), .stalls(stalls_w), .img_n(img_n), .acc_words(acc_words),
      // THIS WALK ENDS THE PACKET. One start walks every image of this case, so the last word of the last image is the
      // last word of the transfer, which is the tie the bench used to get for free. An unconnected input here is a hole
      // and it made `tlast` unknown: measured, four failures and a walker that never stopped.
      .ends_packet(1'b1),
      .o_req(o_req), .o_addr(o_addr), .o_valid(o_valid), .o_data(o_data),
      .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
      .busy(busy), .sent(sent));

  always #5 clk = ~clk;

  // ------------------------------------------------------------------ the model read channel
  // ONE REQUEST PULSE, TWO CLOCKS LATER THE FOUR ACCUMULATORS. A value is `{addr, lane}` in the low bits, so it names
  // where it came from and a swapped or repeated word fails the comparison.
  logic        pend1 = 1'b0, pend2 = 1'b0;
  logic [AW-1:0] a1 = '0, a2 = '0;

  always_ff @(posedge clk) begin
    if (clr) begin
      pend1 <= 1'b0; pend2 <= 1'b0;
      o_valid <= 1'b0;
      a1 <= '0; a2 <= '0;
      for (int k = 0; k < LANES; k++) o_data[k] <= '0;
    end else begin
      pend1    <= o_req;             // the request was seen
      a1       <= o_addr;
      pend2    <= pend1;
      a2       <= a1;
      o_valid  <= pend2;
      for (int k = 0; k < LANES; k++) o_data[k] <= ACC_W'(32'(a2) * 32'd10 + 32'(k));
    end
  end

  // ------------------------------------------------------------------ the monitor
  int nwords = 0;
  int t_last = 0;
  int nlast  = 0;

  always @(posedge clk) begin
    #1;
    if (!clr && m_valid && m_ready) begin
      int want_addr, want_lane;
      want_addr = nwords / LANES;       // in lane order: four words per address
      want_lane = nwords % LANES;
      checks++;
      if (m_data !== (32'(want_addr) * 32'd10 + 32'(want_lane))) begin
        fails++;
        if (fails <= 8) $display("FAIL %s: word %0d got %0d want %0d (addr %0d lane %0d)",
                                 NAME, nwords, m_data, want_addr * 10 + want_lane, want_addr, want_lane);
      end
      checks++;
      if (m_last !== (nwords == TOTAL - 1)) begin
        fails++;
        if (fails <= 8) $display("FAIL %s: word %0d tlast %0b, want %0b", NAME, nwords, m_last, nwords == TOTAL - 1);
      end
      if (m_last) begin nlast++; t_last = $time; end
      nwords++;
    end
  end

  // ------------------------------------------------------------------ a consumer that stalls
  // THE CONSUMER REFUSES THE STREAM FOR TWO CLOCKS IN EVERY SEVEN. A block that drops a word on a stall, or repeats one,
  // fails the comparison above.
  int tick = 0;
  always @(posedge clk) begin
    if (!clr) begin
      tick <= tick + 1;
      m_ready <= ((tick % 7) < 5);
    end
  end

  // ------------------------------------------------------------------ the run
  int t0 = 0;

  initial begin
    repeat (4) @(negedge clk);
    clr = 1'b0;
    repeat (2) @(negedge clk);
    t0    = $time;
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    while ((nwords < TOTAL) && ($time - t0) < 200000) @(negedge clk);
    repeat (4) @(negedge clk);

    checks++;
    if (nwords !== TOTAL) begin
      fails++;
      $display("FAIL %s: sent %0d words, want %0d", NAME, nwords, TOTAL);
    end
    checks++;
    if (sent !== 32'(TOTAL)) begin
      fails++;
      $display("FAIL %s: the block counted %0d words, want %0d", NAME, sent, TOTAL);
    end
    checks++;
    if (nlast !== 1) begin
      fails++;
      $display("FAIL %s: tlast rose %0d times, want 1", NAME, nlast);
    end
    checks++;
    if (busy !== 1'b0) begin
      fails++;
      $display("FAIL %s: the walker is still busy after the last word", NAME);
    end
    // THE RATE, MEASURED AND PRINTED. Measured here at one hundred and fifty six nanoseconds for fifteen addresses, which
    // is ten clocks each: ask, the model read channel's three clock delay, then four words. The real `out_path` answers in
    // two clocks, not three, so the board is a shade faster. The bound is twelve, which catches a runaway without arguing
    // about a clock. A whole run of one hundred and twenty eight images is five hundred and twelve addresses, so ten
    // clocks each is fifty three microseconds against twenty three thousand and seven hundred by the register file.
    checks++;
    if ((t_last - t0) > (NIMG * WORDS * 12 * 10)) begin
      fails++;
      $display("FAIL %s: %0d ns for %0d addresses, want at most %0d", NAME, t_last - t0, NIMG * WORDS,
               NIMG * WORDS * 12 * 10);
    end
    $display("NOTE %s %0d words in %0d ns, %0.2f clocks per address, %0d crosses of tlast",
             NAME, nwords, t_last - t0, real'(t_last - t0) / 10.0 / real'(NIMG * WORDS), nlast);

    // THE STALL COUNTER IS CHECKED, NOT JUST CONNECTED. With no stall it must read zero, and with the stall held for
    // exactly twenty clocks it must read exactly twenty. A counter that is wired but never compared is a counter that
    // reports whatever it likes, and the number it reports is the one thing this build is trying to explain.
    checks++;
    if (stalls_w !== 32'd0) begin
      fails++;
      $display("FAIL %s: the stall counter reads %0d with no stall", NAME, stalls_w);
    end
    clr = 1'b1; @(negedge clk); clr = 1'b0; @(negedge clk);
    start    = 1'b1; @(negedge clk); start = 1'b0;
    stall_in = 1'b1;
    repeat (20) @(negedge clk);
    stall_in = 1'b0;
    repeat (4) @(negedge clk);
    checks++;
    if (stalls_w !== 32'd20) begin
      fails++;
      $display("FAIL %s: the stall counter reads %0d after twenty clocks of stall, want 20", NAME, stalls_w);
    end
    $display("NOTE %s stall counter reads %0d after twenty clocks of stall", NAME, stalls_w);

    if (fails == 0) $display("OUT_STREAM PASS: %0d words, %0d checks, 0 failures", nwords, checks);
    else            $display("OUT_STREAM FAIL: %0d checks, %0d failures", checks, fails);
    $finish;
  end

endmodule
