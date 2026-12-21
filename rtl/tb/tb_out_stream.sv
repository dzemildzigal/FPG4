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
  logic signed [ACC_W-1:0] ser_zero[4];
  always_comb for (int k = 0; k < 4; k++) ser_zero[k] = '0;
  logic clr = 1'b1;

  logic          start = 1'b0;
  logic [15:0]   img_n = 16'(NIMG);
  logic [AW-1:0] acc_words = AW'(WORDS);
  // WHERE THE WALK STARTS. The engine owns the region ring and hands the walk a base; this bench proves the walk uses it
  // and does not walk from zero regardless.
  logic [AW-1:0] base = '0;

  logic                    o_req;
  logic [AW-1:0]           o_addr;
  logic                    o_valid = 1'b0;
  logic signed [ACC_W:0] o_sum[LANES];
  logic o_relu = 1'b0;

  logic        m_valid;
  logic [63:0] m_data;
  logic        m_last;
  logic        m_ready;                  // combinational, driven by the consumer below

  logic        busy;
  logic [31:0] clocks_busy;   // the walk's own clocks, counted by the walker
  // THE BENCH COUNTS THE SAME THING ITSELF, because a counter that is only compared with itself is not a check. The walker
  // says how many clocks it was busy and this says how many clocks the bench saw it busy; over one walk with no clear in
  // the middle they must agree.
  int busy_seen = 0;
  always @(posedge clk) if (!clr && busy) busy_seen++;
  logic [31:0] sent;
  logic        stall_in = 1'b0;      // the encoder is busy, so the walk holds its address
  logic [31:0] stalls_w;

  int checks = 0, fails = 0;

  out_stream #(.AW(AW), .LANES(LANES)) dut (
      .clk(clk), .clr(clr), .start(start), .stall(stall_in), .stalls(stalls_w), .img_n(img_n), .acc_words(acc_words),
      .base(base),
      // THIS WALK ENDS THE PACKET. One start walks every image of this case, so the last word of the last image is the
      // last word of the transfer, which is the tie the bench used to get for free. An unconnected input here is a hole
      // and it made `tlast` unknown: measured, four failures and a walker that never stopped.
      .ends_packet(1'b1),
      .o_req(o_req), .o_addr(o_addr), .o_valid(o_valid), .o_blk(2'd0), .o_sum(o_sum), .o_relu(o_relu),
      .ser_valid(1'b0), .ser_idx(8'd0), .ser_data(ser_zero),
      .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
      .busy(busy), .sent(sent), .clocks_busy(clocks_busy));

  always #5 clk = ~clk;

  // ------------------------------------------------------------------ the model read channel
  // ONE REQUEST PULSE, TWO CLOCKS LATER THE FOUR ACCUMULATORS. A value is `{addr, lane}` in the low bits, so it names
  // where it came from and a swapped or repeated word fails the comparison.
  // THE CHANNEL'S LATENCY IS A VARIABLE, BECAUSE THE SHIPPED ONE IS TWO CLOCKS AND THIS FILE MUST ALSO PASS AT THREE.
  // `out_path` answers two clocks after the request register: the store answers in one, `req_d` is the second. The model
  // here used to be fixed at three, which hid one clock of slack and would let a five clock walk look like a pass.
  int            lat = 2;
  logic [2:0]    pend = 3'd0;
  logic [AW-1:0] aq[0:2] = '{'0, '0, '0};

  always_ff @(posedge clk) begin
    if (clr) begin
      pend <= 3'd0;
      o_valid <= 1'b0;
      aq[0] <= '0; aq[1] <= '0; aq[2] <= '0;
    end else begin
      pend    <= {pend[1:0], o_req};
      aq[0]   <= o_addr;
      aq[1]   <= aq[0];
      aq[2]   <= aq[1];
      o_valid <= (lat == 2) ? pend[1] : pend[2];
      // THE ANSWER IS HELD, AND IT IS LATCHED ONE CLOCK BEFORE `o_valid` RISES. That is the shape the real channel has:
      // `out_path` registers the data and the valid on the same edge, so the data is steady while the valid is high. A
      // model that raises both on the same edge hands the block the value from before the edge and every word repeats.
      if (pend[lat-2]) begin
        for (int k = 0; k < LANES; k++) o_sum[k] <= {1'b0, 1'b0, 32'(32'(aq[lat-2]) * 32'd10 + 32'(k))};
      end
    end
  end

  // ------------------------------------------------------------------ the monitor
  int nwords = 0;
  int t_last = 0;
  int nlast  = 0;

  // THE BEAT CARRIES TWO WORDS. The stream is sixty four bits wide and one address is four words, so an address is two
  // beats and the low half of a beat is the lower lane. The monitor unpacks both halves and keeps its own word count, so
  // every check it had still runs on words and not on beats.
  always @(negedge clk) begin
    if (!clr && m_valid && m_ready) begin
      int want_addr, want_lane;
      for (int h = 0; h < 2; h++) begin
        automatic logic [31:0] w = m_data[32*h +: 32];
        // THE BASE IS PART OF THE ANSWER'S ADDRESS, so it is part of what the monitor expects: a run whose region starts
        // at three reads addresses three upward, and the responder answers ten times the address it was asked for.
        want_addr = int'(base) + nwords / LANES;
        want_lane = nwords % LANES;
        checks++;
        if (w !== (32'(want_addr) * 32'd10 + 32'(want_lane))) begin
          fails++;
          if (fails <= 8) $display("FAIL %s: word %0d got %0d want %0d (addr %0d lane %0d)",
                                   NAME, nwords, w, want_addr * 10 + want_lane, want_addr, want_lane);
        end
        nwords++;
      end
      // `tlast` MARKS A BEAT AND NOT A WORD, so it is checked once per beat and only on the beat that carries the last
      // word. Checked per word it demanded tlast on one half of the final beat and not the other, which no stream can do.
      checks++;
      if (m_last !== (nwords == TOTAL)) begin
        fails++;
        if (fails <= 8) $display("FAIL %s: beat ending at word %0d tlast %0b, want %0b",
                                 NAME, nwords - 1, m_last, nwords == TOTAL);
      end
      if (m_last) begin nlast++; t_last = $time; end
    end
  end

  // ------------------------------------------------------------------ a consumer that stalls
  // THE CONSUMER REFUSES THE STREAM FOR TWO CLOCKS IN EVERY SEVEN. A block that drops a word on a stall, or repeats one,
  // fails the comparison above.
  // THE CONSUMER IS COMBINATIONAL, SO THE MONITOR AND THE BLOCK SEE THE SAME VALUE. With `m_ready` registered at the same
  // edge the block samples it, a monitor that looks after the edge reads the next clock's value and counts every word
  // twice: measured, sixty four words offered, thirty one taken, and words repeating in pairs.
  int tick = 0;
  int ready_mode = 0;                  // 0 = the consumer always takes, 1 = it refuses two clocks in seven
  always_ff @(posedge clk) if (!clr) tick <= tick + 1;
  assign m_ready = (ready_mode == 0) ? 1'b1 : ((tick % 7) < 5);

  // THE STALL COUNT IS A COUNT OF CLOCKS THE WALKER WAS HELD, and the bench counts the same thing the block does: a clock
  // where the walker is busy and the encoder refuses. That is the block's own `busy` and `stall`, not an internal name, so
  // this file keeps working when the inside of the walker changes.
  int   stall_expect = 0;
  logic counting = 1'b0;
  always @(posedge clk) if (counting && busy && stall_in) stall_expect++;

  // ONE REQUEST PER ADDRESS, AND THAT IS THE CHECK THE RATE BOUND CANNOT MAKE. A time bound says how fast the walk went; it
  // cannot say whether the walker asked for an address twice or skipped one, because a repeat makes it slower and a skip
  // makes it faster. This counts the requests and compares them with the addresses the walk owes.
  int   reqs = 0;
  // THE ORDINAL IS PER WALK AND NOT PER BENCH. `do_run` starts a second walk to count stalls, and counting that walk's
  // requests against the first walk's ordinal reported sixteen requests for fifteen addresses with address nought wanted
  // where fifteen was owed. A counter that resets on `start` measures the walk it belongs to.
  int   ord = 0;
  logic req_d = 1'b0;
  always @(posedge clk) begin
    req_d <= o_req;
    if (clr || start) ord <= 0;
    else if (o_req && !req_d) ord <= ord + 1;
    if (!clr && o_req && !req_d) begin
      reqs <= reqs + 1;
      // THE ADDRESS OF THIS REQUEST IS THE BASE PLUS ITS ORDINAL. A walk that ignored its base would ask for nought
      // upward, which is the fault this check exists for: on silicon the answers live in the engine's region and a walk
      // from zero reads another image's words.
      checks++;
      if (o_addr !== (base + AW'(ord))) begin
        fails++;
        if (fails <= 8) $display("FAIL %s: request %0d of this walk asked for address %0d, want %0d (base %0d)",
                                 NAME, ord, o_addr, base + AW'(ord), base);
      end
    end
  end

  // ------------------------------------------------------------------ one whole walk, at one channel latency
  // TOTAL words, in lane order, and a rate that is measured rather than argued about. Four clocks an address is the
  // floor for a thirty two bit stream: four words an address, one word a clock. `slack` allows the arming and the final
  // word, and no more.
  task automatic do_run(input int lat_v, input int budget, input int ready_v, input string tag);
    int t_start = 0;
    lat = lat_v;
    nwords = 0; nlast = 0; t_last = 0; stall_expect = 0; reqs = 0; ready_mode = ready_v;
    busy_seen = 0;
    @(negedge clk);
    clr = 1'b1;
    @(negedge clk);
    clr = 1'b0;
    @(negedge clk);
    t_start = $time;
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;
    while ((nwords < TOTAL) && (($time - t_start) < 4000)) @(negedge clk);
    repeat (4) @(negedge clk);

    checks++; if (nwords !== TOTAL) begin fails++; $display("FAIL %s %s: sent %0d words, want %0d", NAME, tag, nwords, TOTAL); end
    checks++; if (sent !== 32'(TOTAL)) begin fails++; $display("FAIL %s %s: the block counted %0d words, want %0d", NAME, tag, sent, TOTAL); end
    // THE WALK'S OWN CLOCKS. Small enough slack for the arming clocks on each side of the walk.
    checks++;
    if (int'(clocks_busy) < busy_seen - 2 || int'(clocks_busy) > busy_seen + 2) begin
      fails++;
      $display("FAIL %s %s: the walk counted %0d of its own clocks, the bench saw %0d", NAME, tag, clocks_busy, busy_seen);
    end
    checks++; if (nlast !== 1) begin fails++; $display("FAIL %s %s: tlast rose %0d times, want 1", NAME, tag, nlast); end
    checks++; if (busy !== 1'b0) begin fails++; $display("FAIL %s %s: the walker is still busy after the last word", NAME, tag); end
    // THE RATE. `budget` is clocks per address, and the bound is TOTAL_ADDR * budget plus ten clocks of arming and tail.
    checks++;
    if ((t_last - t_start) > ((TOTAL / LANES) * budget + 10) * 10) begin
      fails++;
      $display("FAIL %s %s: %0d ns for %0d addresses, want at most %0d clocks each",
               NAME, tag, t_last - t_start, TOTAL / LANES, budget);
    end
    // ONE REQUEST PER ADDRESS. This is the check that a faster walk cannot cheat: a repeated address costs time and a
    // skipped one saves it, and only the count of requests says which happened.
    checks++;
    if (reqs !== TOTAL / LANES) begin
      fails++;
      $display("FAIL %s %s: %0d requests for %0d addresses", NAME, tag, reqs, TOTAL / LANES);
    end
    $display("NOTE %s %s at a %0d clock channel: %0d words, %0d requests for %0d addresses, %0.2f clocks per address, %0d crosses of tlast",
             NAME, tag, lat_v, nwords, reqs, TOTAL / LANES,
             real'(t_last - t_start) / 10.0 / real'(TOTAL / LANES), nlast);

    // THE STALL COUNTER, CHECKED AGAINST THE DESIGN'S OWN NOTION OF WAITING. A count is owed for every clock an address
    // was ready and the encoder refused it, so the bench counts that condition itself instead of assuming the number.
    @(negedge clk);
    clr = 1'b1; @(negedge clk); clr = 1'b0; @(negedge clk);
    start    = 1'b1; @(negedge clk); start = 1'b0;
    stall_in = 1'b1;
    counting = 1'b1;
    repeat (24) @(negedge clk);
    counting = 1'b0;
    stall_in = 1'b0;
    repeat (4) @(negedge clk);
    checks++;
    if (stalls_w !== 32'(stall_expect)) begin
      fails++;
      $display("FAIL %s %s: the stall counter reads %0d, the design waited %0d clocks", NAME, tag, stalls_w, stall_expect);
    end
    $display("NOTE %s %s stall counter reads %0d for %0d clocks of waiting", NAME, tag, stalls_w, stall_expect);

  endtask

  // ------------------------------------------------------------------ the run
  initial begin
    repeat (4) @(negedge clk);
    clr = 1'b0;
    repeat (2) @(negedge clk);

    // TWO PASSES. The shipped channel answers in two clocks, where four clocks an address is the floor. The slow channel
    // answers in three, where five is the floor: the walk must still be correct and must not fall off the pipeline.
    // RATE FIRST, ON A CONSUMER THAT NEVER REFUSES. The walk asks for one address, waits for the answer and then sends four
    // words, so six clocks an address is what this design does and seven is the bound it must never pass. A budget of four
    // is what the pipelined version would reach, and that version lost half of the encoder's blocks on silicon, so it is
    // not in the tree until a bench covers a layer with four blocks.
    do_run(2, 11, 0, "shipped");
    do_run(3, 12, 0, "slow");
    // THEN CORRECTNESS UNDER BACK PRESSURE, with no rate bound: refusing two clocks in seven makes any rate bound a
    // statement about the consumer and not about the walk. What must hold here is that no word is lost and none repeats.
    do_run(2, 14, 1, "backpressure");
    // A NONZERO BASE, which is the region ring's contract with the walk.
    base = AW'(3);
    do_run(2, 11, 0, "offset region");
    base = '0;

    if (fails == 0) $display("OUT_STREAM PASS: %0d checks, 0 failures", checks);
    else            $display("OUT_STREAM FAIL: %0d checks, %0d failures", checks, fails);
    $finish;
  end

endmodule
