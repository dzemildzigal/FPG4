// tb/tb_ro_join.sv
//
// THE JOIN BENCH: the engine and the read out stream, wired the way `fwd_top` wires them.
//
// WHY THIS FILE EXISTS. In model mode the read out is not only the way the answers leave the chip: it is how the NEXT
// LAYER GETS ITS INPUT. The walk reads the accumulator store, `out_path` adds the bias and the activation, and the
// collector and the encoder turn four answers into one block that lands in the tile memory, which is what the next layer
// reads. So a walk that does not run after every layer leaves every layer above zero reading stale memory.
//
// `tb_fwd_model` cannot see that fault, because the bench plays the read out itself: it asks for the addresses it wants,
// when it wants them. Every bench in this directory passed while the shipped design had no walk between layers, and the
// three layer model produced the bias alone on silicon. That is the third time a contract between two blocks was proved
// at the wrong level, so the contract gets its own bench.
//
// WHAT IS JOINED HERE, AND IT IS THE SHIPPED TEXT: `fwd_engine`, `out_stream`, the read port mux, `ro_start`, the
// `tlast` rule and `quiet`'s `ro_flush`. Nothing in this file re-implements the way out.
//
// THE TWO THINGS IT PROVES:
//   1  a walk runs after EVERY layer, so the encoder gets one block per layer and the top layer's answers match Python
//   2  `tlast` is raised exactly once, on the last word of the last layer of the last image, so one armed transfer
//      covers the whole batch
//
// THE EXPECTED NUMBERS COME FROM `python/model3_vectors.py` AND NOWHERE ELSE.

`timescale 1ns/1ps

module tb_ro_join
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_model.txt", parameter string STO = "tb/vec_model_store.txt",
  parameter string NAME = "RO_JOIN", parameter int NLAY = 2);

  localparam int unsigned AW    = 11;      // the store the vectors need: 849 blocks
  localparam int unsigned DEPTH = 1024;
  localparam int unsigned LANES = 4;

  logic clk = 1'b0;
  logic signed [ACC_W-1:0] ser_zero[4];
  always_comb for (int k = 0; k < 4; k++) ser_zero[k] = '0;
  always #5 clk = ~clk;

  logic clr = 1'b1;

  // ------------------------------------------------------------------ the store stream
  logic         s_valid = 1'b0;
  payload_t     s_block[BLOCK];
  scale_t       s_scale = '0;
  logic         s_ready;
  logic [31:0]  words_loaded;
  logic [AW-1:0] base_addr = '0;

  // ------------------------------------------------------------------ the descriptor write port
  logic         desc_we = 1'b0;
  logic [3:0]   desc_layer = '0;
  logic [1:0]   desc_word = '0;
  logic [31:0]  desc_data = '0;
  desc_t        desc_q;

  // ------------------------------------------------------------------ the run values, selected by the shipped mux
  logic model_en = 1'b1;
  logic [7:0]       e_kb, e_n, e_m;
  logic [AW-1:0]    e_ac, e_wc, e_bias, e_acc_words;
  logic signed [8:0] e_p_exp;
  logic             e_relu, e_enc, e_up, e_last;

  // ------------------------------------------------------------------ the engine
  logic         start = 1'b0;
  logic         busy, done;
  logic         run_done, img_done, batch_last_img;
  logic [3:0]   mlayer;
  logic [7:0]   layer_stall;
  // HOW MANY IMAGES ONE START RUNS. One here, because this case file is one image. The batch rule that matters to this
  // join - one last beat per batch - is `batch_last_img`, and it is checked by build 83's silicon run reaching exactly one
  // hundred and forty four words for twelve images.
  localparam int IMG_N_TB = 1;      // images in this bench's run
  logic [15:0]  img_n_tb   = 16'd1;
  logic         quiet;

  logic         bw_en = 1'b0;
  logic [AW-1:0] bw_addr = '0;
  logic signed [ACC_W-1:0] bw_data[LANES];

  logic                     enc_en, enc_up;
  logic [AW-1:0]            enc_base_w;
  logic [31:0]              enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
  logic                     enc_pend_w, enc_hold_w;

  // THE READ PORT, OWNED BY THE STREAM. `o_req`, `o_addr` and `o_addr_in` at the engine are driven by `out_stream`
  // through the same one-line mux `fwd_top` uses. The bench drives none of them, which is the whole point of the file.
  logic                     ro_req, ro_busy;
  logic [AW-1:0]            ro_addr, ro_addr_in;
  logic [31:0]              ro_sent, ro_stalls;
  logic                     ro_start, ro_tlast;
  logic [1:0]               ro_flush = 2'd0;
  logic                     o_req;
  logic [AW-1:0]            o_addr;
  logic [AW-1:0]            o_addr_in;
  logic                     o_valid;
  // the stream out, taken at every clock it offers a word
  logic                     m_valid, m_last, m_ready = 1'b1;
  logic [63:0]              m_data;
  logic [AW-1:0]            o_addr_out;
  logic signed [ACC_W-1:0]  o_data[LANES];
  logic signed [ACC_W:0]    o_sum_raw[LANES];
  logic                     o_relu_raw;
  always_comb for (int k = 0; k < LANES; k++) o_sum_raw[k] = {o_data[k][ACC_W-1], o_data[k]};
  assign o_relu_raw = 1'b0;

  logic [7:0]               fires;
  logic [2:0]               phase_dbg;
  logic [31:0]              fires32, busy_cycles, wr_pulses, bridge_bytes;
  logic [31:0]              acc_stats_dbg;

  // THE TWO PROBES. `dbg_word` is one whole store word, scale and sixteen payloads, read straight out of the tile
  // memory. `raw_acc` is one lane's accumulator before the bias, so a wrong answer names itself as arithmetic or as
  // the stage after it.
  // BOTH PROBES MUST START AT ZERO. A `logic` that nothing drives is X in this simulator, and an X on `dbg_req`
  // makes the engine's read enable X and its read address X for every clock until the first debug read, which is after
  // the first run. Measured: layer zero's accumulator came back nought and the read out was the bias alone.
  logic [AW-1:0]           dbg_addr = '0;
  logic                    dbg_req  = 1'b0;
  logic [71:0]             dbg_word;
  logic signed [ACC_W-1:0] raw_acc;
  logic                     acc_we_seen;

  logic signed [8:0] desc_p_next;
  desc_ram #(.ENTRIES(DESC_ENTRIES)) u_desc (
    .clk(clk), .we(desc_we), .wr_layer(desc_layer), .wr_word(desc_word), .wr_data(desc_data),
    .rd_layer(mlayer), .q(desc_q),
    .rd_layer_n(desc_q.last ? mlayer : (mlayer + 4'd1)), .p_next(desc_p_next));

  // THE SINGLE LAYER REGISTERS ARE TIED OFF, because `model_en` is one for the whole file. Tying them off rather than
  // leaving them floating is what makes the mux's model side the only possible source of a run value.
  run_sel #(.AW(AW)) u_sel (
    .model_en(model_en), .desc(desc_q),
    .r_kb(8'd0), .r_n(8'd0), .r_m(8'd0), .r_ac({AW{1'b0}}), .r_wc({AW{1'b0}}),
    .r_acc_words({AW{1'b0}}), .r_p_exp(9'sd0), .r_relu(1'b0), .r_enc(1'b0), .r_up(1'b0),
    .e_kb(e_kb), .e_n(e_n), .e_m(e_m), .e_ac(e_ac), .e_wc(e_wc), .e_bias(e_bias),
    .e_acc_words(e_acc_words), .e_p_exp(e_p_exp), .e_relu(e_relu), .e_enc(e_enc), .e_up(e_up), .e_last(e_last), .e_wstream());

  assign enc_base_w = desc_q.enc_base;
  assign enc_en     = e_enc;
  assign enc_up     = e_up;

  logic [31:0]   ro_clocks_busy;  // the walk's own clocks
  // THE IDLE'S OWN SPLIT, all of it measured by the design and none of it by a build. `rtl-plan` 5.71: the walk is 44 of
  // 261 idle clocks an image, so something else owns 217 and it has never been named.
  logic [31:0]   wait_cycles_w, idle_cycles_w, noreq_cycles_w;
  int            walk_no_tb = 0;  // walks asked for, for the walk clock report
  logic [AW-1:0] acc_base_w;   // where the engine says this image's answers are
  logic          acc_over_w;

  fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) dut (
    .clk(clk), .clr(clr),
    .s_valid(s_valid), .s_block(s_block), .s_scale(s_scale), .s_ready(s_ready), .base_addr(base_addr),
    .words_loaded(words_loaded),
    .d_kb(e_kb), .d_n(e_n), .d_m(e_m), .d_ac_base(e_ac), .d_wc_base(e_wc), .d_p_exp(e_p_exp),
    .d_p_next(desc_p_next),
    .d_img_n(img_n_tb), .d_acc_words(e_acc_words),
    .acc_base_o(acc_base_w), .acc_over(acc_over_w),
    .model_en(model_en), .desc_last(e_last), .d_bias_base(e_bias), .quiet(quiet),
    .run_done(run_done), .img_done(img_done), .batch_last_img(batch_last_img), .mlayer(mlayer), .stall(layer_stall),
    .relu_en(e_relu), .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base_w),
    .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops), .enc_groups(enc_groups),
    .enc_lost(enc_lost), .enc_hold(enc_hold_w), .enc_pend(enc_pend_w),
    .start(start), .busy(busy), .done(done),
    .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
    .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in), .o_valid(o_valid), .o_addr_out(o_addr_out),
    .o_data(o_data),
    .dbg_addr(dbg_addr), .dbg_req(dbg_req), .dbg_word(dbg_word), .raw_acc(raw_acc), .fires32(fires32),
    .acc_stats(acc_stats_dbg), .busy_cycles(busy_cycles), .wr_pulses(wr_pulses), .first_fire(),
    .bridge_bytes(bridge_bytes), .tick_eng(),
    .win_base({AW{1'b0}}), .win_blk({AW{1'b0}}), .win_n(5'd0), .win_start(img_done),
    .win_credits(), .win_w(), .win_bcnt(), .ac_base_dbg(), .wait_cycles(wait_cycles_w), .idle_cycles(idle_cycles_w),
    .noreq_cycles(noreq_cycles_w), .tick32(), .last_run_at(), .done_at(),
    .fires(fires), .phase(phase_dbg), .acc_we_seen(acc_we_seen));

  // EVERY WRITE THE ENCODER MAKES, WITH ITS ADDRESS. A block that lands at the wrong address is invisible in the answer
  // until the next layer reads a stale one, so the address is printed at the moment it lands.
  always @(posedge clk) begin
    if (dut.u_shell.enc_we)
      $display("NOTE %s ENC WRITE addr %0d latched %0d enc_base %0d idx %0d mlayer %0d desc_enc %0d scale %0d p0 %0d p15 %0d",
               NAME, dut.u_shell.tile_addr, dut.u_shell.enc_addr_q, dut.u_shell.enc_base, dut.u_shell.enc_idx, mlayer, desc_q.enc_base,
               dut.u_shell.tile_scale, dut.u_shell.tile_block[0], dut.u_shell.tile_block[15]);
  end

  // ------------------------------------------------------------------ what the way out produced, in order
  // EVERY WORD THE STREAM OFFERS IS RECORDED, WITH ITS `tlast`, because the two questions here are the order of the words
  // and the count of the last beats. One image, so sixteen words are expected on the last layer and none before it.
  // ONLY THE LAST LAYER REACHES THE STREAM. This is `fwd_top`'s `out_ok`, and without it the bench would compare layer
  // zero's answers with layer one's, which is a wrong expectation and not a wrong design. It is declared here because
  // this flow is one pass: a name used before its declaration fails to compile.
  logic out_ok;
  assign out_ok = e_last;

  logic signed [31:0] cap[0:255];
  int cap_cnt;
  int tlast_cnt;
  int tlast_at;
  logic cap_clr = 1'b0;
  always_ff @(posedge clk) begin
    if (clr || cap_clr) begin
      cap_cnt   <= 0;
      tlast_cnt <= 0;
      tlast_at  <= -1;
    end else if (m_valid && m_ready && out_ok) begin
      cap[cap_cnt]     <= m_data[31:0];
      cap[cap_cnt + 1] <= m_data[63:32];
      cap_cnt          <= cap_cnt + 2;
      if (m_last) begin
        tlast_cnt <= tlast_cnt + 1;
        // THE BEAT CARRIES TWO WORDS, so the last word of the beat is at index plus one, and that is the word
        // `tlast` marks. Recorded as `cap_cnt` it named the first half of the final beat and read one word early.
        tlast_at  <= cap_cnt + 1;
      end
    end
  end

  // THE BOUNDARY IS QUIET WHEN THE READ OUT HAS DRAINED AND THE ENCODER HOLDS NOTHING. Byte for byte the rule `fwd_top`
  // applies, including `ro_flush`, so the wait this bench exercises is the wait that ships.
  always_ff @(posedge clk) begin
    if (clr)                 ro_flush <= 2'd0;
    else if (ro_start)       ro_flush <= 2'd1;
    else if (ro_flush == 2'd1) ro_flush <= 2'd2;
    else if (ro_flush == 2'd2 && !ro_busy) ro_flush <= 2'd0;
  end
  assign quiet = (ro_flush == 2'd0) && !enc_pend_w && !enc_hold_w;

  // THE START AND THE LAST BEAT, exactly as `fwd_top` computes them in model mode.
  assign ro_start = run_done;
  assign ro_tlast = e_last && batch_last_img;

  // AND THE ONE-LINE MUX. The register poke path is not in this bench, so the engine reads nothing unless the stream owns
  // the port, which is the state the design is in for the whole of a model run.
  assign o_req    = ro_busy ? ro_req : 1'b0;
  assign o_addr   = ro_busy ? ro_addr : {AW{1'b0}};
  assign o_addr_in = ro_addr_in;

  out_stream #(.AW(AW), .LANES(LANES)) u_out (
    .clk(clk), .clr(clr),
    .start(ro_start), .img_n(16'd1), .acc_words(e_acc_words), .ends_packet(ro_tlast),
    // THE WALK READS THE REGION THE ENGINE WROTE. A dead connection here is an unknown address and nought on the stream.
    .base(acc_base_w),
    .stall(enc_hold_w), .stalls(ro_stalls),
    .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid),
    .o_blk(2'd0),
    .o_sum(o_sum_raw), .o_relu(o_relu_raw),
    .ser_valid(1'b0), .ser_idx(8'd0), .ser_data(ser_zero),
    .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
    .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));
  always @(posedge clk) if (!clr && ro_start) walk_no_tb <= walk_no_tb + 1;

  // ------------------------------------------------------------------ the reference, read from the case file
  int images;
  int kb[4], n_out[4], m_row[4], ac_b[4], wc_b[4], enc_b[4], bias_b[4], stride[4], pe_l[4];
  int rl[4], ce[4], cu[4], lst[4];
  logic [31:0] dword[4][3];
  // EVERY LAYER'S OWN ANSWER, because a layer with sixty four outputs has sixty four of them and the width of the case is
  // the whole reason this file grew a second case.
  logic signed [ACC_W-1:0] want[4][0:127];
  // WHAT THE ENCODER OWES, counted from the case file and not from a constant: one group per address walked on a layer
  // that has its encoder raised, and four groups to a block.
  int grp_want, blk_want, nbias;
  // HOW MANY BLOCKS THE STORE HAS, taken from the last line of the case file so no constant has to be kept in step.
  int store_blocks_read = 0;
  int store_gaps = 0;
  int store_lines = 0;

  int checks = 0, fails = 0;

  task automatic fail(input string what);
    fails++;
    if (fails <= 12) $display("FAIL %s: %s", NAME, what);
  endtask

  task automatic chk(input string what, input int got, input int want_v);
    checks++;
    if (got !== want_v) begin
      fails++;
      if (fails <= 12) $display("FAIL %s: %s got %0d want %0d", NAME, what, got, want_v);
    end
  endtask

  // WRITE ONE FULL ENTRY, THREE WORDS, through the same two step port the register file drives.
  task automatic write_entry(input int layer, input logic [31:0] w0, input logic [31:0] w1, input logic [31:0] w2);
    for (int w = 0; w < 3; w++) begin
      @(negedge clk);
      desc_layer = 4'(layer);
      desc_word  = 2'(w);
      desc_data  = (w == 0) ? w0 : (w == 1) ? w1 : w2;
      desc_we    = 1'b1;
      @(negedge clk);
      desc_we    = 1'b0;
    end
  endtask

  // ONE READ OUT WORD. `out_path` answers three clocks after the request, and the capture block above records it.
  // A DIRECT LOOK INTO THE TILE MEMORY. `dbg_req` borrows the tile read port, which no run owns between two walks, so
  // this answers what a block REALLY holds instead of what the model hoped it holds. The word is the memory's own
  // packing: the scale in the low eight bits and sixteen payload codes above it.
  task automatic dbg_read(input int a, input string why);
    @(negedge clk);
    dbg_addr = AW'(a);
    dbg_req  = 1'b1;
    @(negedge clk);
    dbg_req  = 1'b0;
    @(negedge clk);
    $display("NOTE %s dbg %s block %0d raw %018h scale %0d", NAME, why, a, dbg_word, dbg_word[7:0]);
  endtask

  // WAIT FOR `run_done` WITHOUT A POLL THAT LOOKS BEFORE IT WAITS. The guard bounds the wait, so a hang is a failure
  // with a number and not a silent stop.
  task automatic wait_run_done(input int which);
    int guard = 0;
    while (!run_done) begin
      @(posedge clk);
      guard++;
      if (guard > 200000) begin
        fail($sformatf("run %0d never finished", which));
        $fatal(1, "%s: run_done never arrived", NAME);
      end
    end
    // THE LANE'S OWN ACCUMULATOR, before the bias and before the way out. A four hundred against an eighteen thousand
    // here says the arithmetic lost the answer, and the same number on both sides says the loss is downstream of it.
    $display("NOTE %s run %0d closed with raw_acc %0d", NAME, which, raw_acc);
  endtask

  int fd, nrc, guard;
  int m_i, n_i;

  initial begin
    for (int k = 0; k < LANES; k++) bw_data[k] = '0;
    repeat (3) @(negedge clk);
    clr = 1'b0;

    // ------------------------------------------------------------------ 1 the store
    fd = $fopen(STO, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s", NAME, STO);
    begin : load_store
      int a, sc, pv [BLOCK];
      int nblocks = 0, last_a = -1;
      while (!$feof(fd)) begin
        if (nblocks > 2000) $fatal(1, "%s: the store file ran away", NAME);
        nrc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                      a, sc, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7],
                      pv[8], pv[9], pv[10], pv[11], pv[12], pv[13], pv[14], pv[15]);
        if (nrc == 18) begin
          nblocks++;
          // STRICTLY RISING, AND A GAP IS ALLOWED. Block 833 is the encoder's and the store file skips it, so the file
          // is one address short of the total at exactly the place the model hands its own answer over.
          if (nblocks > 1 && a <= last_a) begin
            fail($sformatf("the store file is not in address order at block %0d", nblocks));
          end
          // THE BRIDGE WRITES SEQUENTIALLY, so it cannot skip. Block 833 belongs to the encoder and the file leaves it
          // out, so one empty block is written in its place. The encoder overwrites it before layer one reads it, which
          // is exactly what a real download leaves behind.
          while (last_a + 1 < a) begin
            for (int b = 0; b < BLOCK; b++) s_block[b] = '0;
            s_scale = '0;
            s_valid = 1'b1;
            @(negedge clk);
            while (!s_ready) @(negedge clk);
            s_valid = 1'b0;
            repeat (2) @(negedge clk);
            last_a = last_a + 1;
            store_gaps++;
            $display("NOTE %s wrote an empty block at %0d, the encoder owns it", NAME, last_a);
          end
          last_a = a;
          for (int b = 0; b < BLOCK; b++) s_block[b] = payload_t'(pv[b]);
          s_scale = scale_t'(sc);
          s_valid = 1'b1;
          @(negedge clk);
          while (!s_ready) @(negedge clk);
          s_valid = 1'b0;
          repeat (2) @(negedge clk);
        end else if (nrc < 0) begin
          break;
        end
      end
      store_lines = nblocks;
      $display("NOTE %s loaded %0d blocks, the bridge counted %0d", NAME, nblocks, words_loaded);
    end
    $fclose(fd);
    repeat (4) @(negedge clk);

    // ------------------------------------------------------------------ 2 the case and the two entries
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s", NAME, VEC);
    nrc = $fscanf(fd, "%d\n", images);
    if (nrc != 1) $fatal(1, "%s: the image count did not parse", NAME);
    for (int L = 0; L < NLAY; L++) begin
      nrc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                    kb[L], n_out[L], m_row[L], ac_b[L], wc_b[L], enc_b[L], bias_b[L], stride[L],
                    pe_l[L], rl[L], ce[L], cu[L], lst[L]);
      if (nrc != 13) $fatal(1, "%s: layer %0d's fields did not parse", NAME, L);
      $display("NOTE %s layer %0d: kb %0d n %0d m %0d ac %0d wc %0d enc %0d bias %0d stride %0d point %0d relu %0d enc_en %0d enc_up %0d last %0d",
               NAME, L, kb[L], n_out[L], m_row[L], ac_b[L], wc_b[L], enc_b[L], bias_b[L], stride[L],
               pe_l[L], rl[L], ce[L], cu[L], lst[L]);
    end
    for (int L = 0; L < NLAY; L++) begin
      nrc = $fscanf(fd, "%h %h %h\n", dword[L][0], dword[L][1], dword[L][2]);
      if (nrc != 3) $fatal(1, "%s: layer %0d's words did not parse", NAME, L);
      $display("NOTE %s layer %0d words %08h %08h %08h", NAME, L, dword[L][0], dword[L][1], dword[L][2]);
    end
    // the bias of every layer, each at its own base. One word holds four outputs, so the number of words a layer owes is
    // its stride, and the total is what the file carries.
    nbias = 0;
    for (int L = 0; L < NLAY; L++) nbias += stride[L];
    for (int w = 0; w < nbias; w++) begin
      int ba, bv [LANES];
      nrc = $fscanf(fd, "%d %d %d %d %d\n", ba, bv[0], bv[1], bv[2], bv[3]);
      if (nrc != 5) $fatal(1, "%s: a bias line did not parse", NAME);
      bw_addr = AW'(ba);
      bw_en   = 1'b1;
      for (int k = 0; k < LANES; k++) bw_data[k] = ACC_W'(bv[k]);
      @(negedge clk);
    end
    bw_en = 1'b0;
    // the expected answer of every layer, in layer order
    for (int L = 0; L < NLAY; L++) begin
      for (int i = 0; i < n_out[L]; i++) begin
        nrc = $fscanf(fd, "%d", m_i);
        if (nrc != 1) $fatal(1, "%s: layer %0d's expected line is short at %0d", NAME, L, i);
        want[L][i] = ACC_W'(m_i);
      end
    end
    // THE SIZE OF THE STORE, which the case file prints so this bench can check what it loaded instead of trusting a
    // number written here by hand.
    nrc = $fscanf(fd, "%d\n", store_blocks_read);
    if (nrc != 1) $fatal(1, "%s: the store size did not parse", NAME);
    $fclose(fd);

    // A GROUP IS ONE ADDRESS WALKED, AND FOUR GROUPS ARE ONE BLOCK, so what the encoder owes follows from the case file.
    grp_want = 0;
    blk_want = 0;
    for (int L = 0; L < NLAY; L++) begin
      if (ce[L] == 1) begin
        grp_want += stride[L];
        blk_want += stride[L] / 4;
      end
    end
    $display("NOTE %s owes the encoder %0d groups and %0d blocks", NAME, grp_want, blk_want);
    repeat (3) @(negedge clk);

    // ------------------------------------------------------------------ 3 the descriptor, written the way the PS does
    for (int L = 0; L < NLAY; L++) write_entry(L, dword[L][0], dword[L][1], dword[L][2]);
    repeat (2) @(negedge clk);

    // ------------------------------------------------------------------ 4 one start, the whole model
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    // ------------------------------------------------------------------ 5 the engine runs, the stream walks
    // THE BENCH NO LONGER ASKS FOR ANY ADDRESS. It waits for the engine to say the model is done and then reads what the
    // stream produced. That is the whole difference between this file and `tb_fwd_model`, and it is the difference that
    // would have caught the design that shipped without a walk between layers.
    guard = 0;
    while (!done) begin
      @(posedge clk);
      guard++;
      if (guard > 200000) begin
        $display("FAIL %s: done never arrived, layer %0d, busy %b, quiet %b, ro_busy %b, ro_sent %0d, blocks %0d",
                 NAME, mlayer, busy, quiet, ro_busy, ro_sent, enc_blocks);
        $fatal(1, "%s: done never arrived", NAME);
      end
    end

    // 1  A WALK AFTER EVERY LAYER, SO ONE BLOCK PER LAYER REACHES THE ENCODER. This is the number the silicon run printed
    // as zero, and the number build 80 printed as four for a full three layer image. Sixteen answers are four groups of
    // four lanes, and four groups make one block.
    chk("encoder blocks", int'(enc_blocks), blk_want);
    chk("encoder groups", int'(enc_groups), grp_want);
    chk("encoder drops", int'(enc_drops), 0);
    chk("encoder lost blocks", int'(enc_lost), 0);
    // THE CLIP COUNT IS PRINTED AND NOT CHECKED. One value of the sixteen output case saturates the payload grid and the
    // model's own encoder saturates it the same way, so the answer is still right; the case file carries no expected count
    // and a bound invented here would be a guess.

    // 2  ONLY THE TOP LAYER REACHES THE STREAM, AND EXACTLY ONE LAST BEAT ON ITS LAST WORD.
    chk("words on the result stream", cap_cnt, n_out[NLAY-1]);
    chk("last beats", tlast_cnt, 1);
    chk("last beat placed on the final word", tlast_at, n_out[NLAY-1] - 1);
    // AND THE STORE REALLY HOLDS WHAT THE CASE FILE SAYS: the lines it carried plus one empty block for every address the
    // file leaves out, which are the blocks the encoder owns.
    chk("store blocks", store_lines + store_gaps, store_blocks_read);

    // 3  AND THE WORDS ARE PYTHON'S. Layer one's answers are checked through the encoder block below, because in model mode
    // they never reach the stream: `out_ok` gates every layer but the last.
    for (int i = 0; i < n_out[NLAY-1]; i++) begin
      checks++;
      if (cap[i] !== 32'(want[NLAY-1][i])) begin
        fails++;
        $display("FAIL %s: element %0d got %0d want %0d", NAME, i, cap[i], want[NLAY-1][i]);
      end
    end

    // 4  EVERY BLOCK THE ENCODER OWES IS IN THE MEMORY AND IS NOT EMPTY. This is the check the silicon fault of build 91
    // needed: each layer wrote half of its blocks, the counters said nothing was lost, and the next layer read a block of
    // zeros. A block that never landed still holds what the store put there, so a block of zeros is the symptom.
    for (int L = 0; L < NLAY; L++) begin
      if (ce[L] == 1) begin
        for (int j = 0; j < stride[L] / 4; j++) begin
          dbg_read(enc_b[L] + j, $sformatf("layer %0d block %0d", L, j));
          checks++;
          if (dbg_word == 72'd0) begin
            fails++;
            $display("FAIL %s: layer %0d's encoder block %0d at address %0d is empty", NAME, L, j, enc_b[L] + j);
          end
        end
      end
    end
    repeat (2) @(negedge clk);

    // ------------------------------------------------------------------ 6 what the run cost, on the record
    $display("NOTE %s done. encoder blocks %0d, clips %0d, drops %0d, groups %0d, lost %0d, layer stall %0d",
             NAME, enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost, layer_stall);
    $display("NOTE %s store writes %0d, bridge bytes %0d, busy clocks %0d", NAME, wr_pulses, bridge_bytes, busy_cycles);

    $display("");
    // THE WALK'S OWN CLOCKS, PRINTED WHERE THE WALK LIVES. THIS FIXTURE IS NOT THE BOARD'S MODEL, and a first reading of
    // this line said it was (`rtl-plan` 5.71 outcome, fault 45). It walks `words 4` per layer, which is eleven addresses
    // an image, while the board's model walks 16, 16 and 3: thirty five addresses and 199 clocks, measured on
    // `tb_board_path`. The clocks printed here are the clocks of THIS fixture and no other.
    $display("NOTE %s idle split over %0d images: idle %0d, of which the walk %0d, the ring %0d, no request %0d, encoder refusal %0d, unexplained %0d",
             NAME, IMG_N_TB, int'(idle_cycles_w), int'(ro_clocks_busy), int'(wait_cycles_w), int'(noreq_cycles_w),
             int'(ro_stalls), int'(idle_cycles_w) - int'(ro_clocks_busy) - int'(wait_cycles_w));
    $display("NOTE %s walk spent %0d clocks over %0d walks, %0d words the last one, %0.1f clocks per image",
             NAME, int'(ro_clocks_busy), walk_no_tb, int'(e_acc_words),
             real'(ro_clocks_busy) / real'(IMG_N_TB));
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

  // EVERY WALK IS ANNOUNCED, because the question this file answers is whether a walk happened at all.
  always @(posedge clk) begin
    if (ro_start) $display("NOTE %s walk asked for, layer %0d, last %b, words %0d, tlast %b",
                           NAME, mlayer, e_last, e_acc_words, ro_tlast);
    if (m_last)   $display("NOTE %s last beat after %0d words, ro_sent %0d", NAME, cap_cnt, ro_sent);
  end

  // A HANG PRINTS ITS OWN NAME. A bench that stops with no line wastes a whole run.
  initial begin
    #2000000;
    $display("FAIL %s: the bench ran past 200 microseconds, last layer %0d, busy %b, done %b, quiet %b, stall %0d",
             NAME, mlayer, busy, done, quiet, layer_stall);
    $display("FAIL %s: ro_busy %b ro_flush %0d ro_sent %0d ro_addr %0d enc_pend %b enc_hold %b words %0d",
             NAME, ro_busy, ro_flush, ro_sent, ro_addr, enc_pend_w, enc_hold_w, e_acc_words);
    $display("%s FAIL: watchdog", NAME);
    $fatal(1, "%s: watchdog", NAME);
  end


endmodule
