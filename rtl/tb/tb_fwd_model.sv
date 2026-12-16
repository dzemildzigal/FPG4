// tb/tb_fwd_model.sv
//
// The gate for the two layer model: the descriptor table, the layer loop, the encoder writing one block back into the
// tile memory, and layer two reading that block. This is the bench that answers "does the engine hand its own answer to
// the next layer", which one layer can never answer.
//
// WHAT IS INSTANTIATED AND WHY IT IS THESE THREE.
//   `desc_ram`   the per layer entries, written through the same three word port the register file drives
//   `run_sel`    THE SHIPPED MUX, not a copy of it, so the values the engine runs on are the values the design selects
//   `fwd_engine` the machine under test
// `fwd_top` is not instantiated because it would need an AXI4-Lite master in the bench. The three blocks above are the
// whole model path; what `fwd_top` adds is the register decode and the way out.
//
// THE BENCH PLAYS THE WAY OUT. In the design `out_stream` walks the accumulator store after every walk and `quiet` says
// it has drained. Here the bench does that walk itself, which is also how it reads layer one's answers before they are
// encoded. So `quiet` is the bench's own statement that it is done, and the layer loop waits on it exactly as it does
// on the board.
//
// THE EXPECTED NUMBERS COME FROM `python/model3_vectors.py` AND NOWHERE ELSE. Two lines: layer one's sixteen answers
// after the bias and the activation, and layer two's sixteen logits. No arithmetic happens in this file.
//
// THE ORDER OF THE RUN:
//   1  the store arrives as a block per clock, the weights of both layers and the activations of layer one
//   2  the bias of both layers goes into the bias store, each at its own base
//   3  the two descriptor entries are written, three words each
//   4  `start` is pulsed once
//   5  every finished walk raises `run_done`, the bench reads that layer's answers and then releases the boundary
//   6  `done` says the model is finished
`timescale 1ns/1ps

module tb_fwd_model
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_model.txt", parameter string STO = "tb/vec_model_store.txt",
  parameter string NAME = "FWD_MODEL");

  localparam int unsigned AW    = 11;      // the store the vectors need: 849 blocks
  localparam int unsigned DEPTH = 1024;
  localparam int unsigned LANES = 4;

  logic clk = 1'b0;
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
  logic         run_done, img_done;
  logic [3:0]   mlayer;
  logic [7:0]   layer_stall;
  logic         ro_drained = 1'b1;
  // HOW MANY IMAGES ONE START RUNS. One, because this file proves one image and `tb_fwd_top` is where a batch belongs.
  logic [15:0]  img_n_tb   = 16'd1;
  // SIXTEEN OUTPUTS IN EVERY LAYER OF THIS CASE, four lanes to an address, so four addresses and four bias words.
  localparam int N_OUT_TB = 16;
  logic         quiet;

  logic         bw_en = 1'b0;
  logic [AW-1:0] bw_addr = '0;
  logic signed [ACC_W-1:0] bw_data[LANES];

  logic                     enc_en, enc_up;
  logic [AW-1:0]            enc_base_w;
  logic [31:0]              enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
  logic                     enc_pend_w, enc_hold_w;

  logic                     o_req = 1'b0;
  logic [AW-1:0]            o_addr = '0;
  logic [AW-1:0]            o_addr_in = '0;
  logic                     o_valid;
  logic [AW-1:0]            o_addr_out;
  logic signed [ACC_W-1:0]  o_data[LANES];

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

  fwd_engine #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) dut (
    .clk(clk), .clr(clr),
    .s_valid(s_valid), .s_block(s_block), .s_scale(s_scale), .s_ready(s_ready), .base_addr(base_addr),
    .words_loaded(words_loaded),
    .d_kb(e_kb), .d_n(e_n), .d_m(e_m), .d_ac_base(e_ac), .d_wc_base(e_wc), .d_p_exp(e_p_exp),
    .d_p_next(desc_p_next),
    .d_img_n(img_n_tb), .d_acc_words(e_acc_words),
    .model_en(model_en), .desc_last(e_last), .d_bias_base(e_bias), .quiet(quiet),
    .run_done(run_done), .img_done(img_done), .mlayer(mlayer), .stall(layer_stall),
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
    .win_credits(), .win_w(), .win_bcnt(), .ac_base_dbg(), .wait_cycles(), .idle_cycles(),
    .noreq_cycles(), .tick32(), .last_run_at(), .done_at(),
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
  // ONE BANK OF SIXTEEN VALUES IS ENOUGH: four store words of four lanes, which is the sixteen outputs of one layer.
  logic signed [ACC_W-1:0] cap[0:15];
  int cap_cnt;
  logic cap_clr = 1'b0;
  always_ff @(posedge clk) begin
    if (clr || cap_clr) cap_cnt <= 0;
    else if (o_valid) begin
      for (int k = 0; k < LANES; k++) cap[cap_cnt * LANES + k] <= o_data[k];
      cap_cnt <= cap_cnt + 1;
    end
  end

  // THE BOUNDARY IS QUIET WHEN THE READ OUT HAS DRAINED AND THE ENCODER HOLDS NOTHING. That is byte for byte the rule
  // `fwd_top` applies with `ro_flush`, `enc_pend` and `enc_hold`, so the wait this bench exercises is the wait that ships.
  assign quiet = ro_drained && !enc_pend_w && !enc_hold_w;

  // ------------------------------------------------------------------ the reference, read from the case file
  int images;
  int kb[2], n_out[2], m_row[2], ac_b[2], wc_b[2], enc_b[2], bias_b[2], stride[2], pe_l[2];
  int rl[2], ce[2], cu[2], lst[2];
  logic [31:0] dword[2][3];
  logic signed [ACC_W-1:0] want1[0:15];
  logic signed [ACC_W-1:0] want2[0:15];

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

  // ONE READ OUT ADDRESS. `w` is the flat address the read out walks and `w_in` is the same address with the image
  // boundary taken out, which is what the bias is addressed by. One image here, so the two agree, and the port is driven
  // rather than left open because an unconnected input is a hole and not a default.
  task automatic read_word(input int w, input int w_in);
    @(negedge clk);
    o_req     = 1'b1;
    o_addr    = AW'(w);
    o_addr_in = AW'(w_in);
    @(negedge clk);
    o_req     = 1'b0;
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
      $display("NOTE %s loaded %0d blocks, the bridge counted %0d", NAME, nblocks, words_loaded);
      if (nblocks != 849) fail($sformatf("the store has %0d blocks and the vectors say 849", nblocks));
    end
    $fclose(fd);
    repeat (4) @(negedge clk);

    // ------------------------------------------------------------------ 2 the case and the two entries
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s", NAME, VEC);
    nrc = $fscanf(fd, "%d\n", images);
    if (nrc != 1) $fatal(1, "%s: the image count did not parse", NAME);
    for (int L = 0; L < 2; L++) begin
      nrc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                    kb[L], n_out[L], m_row[L], ac_b[L], wc_b[L], enc_b[L], bias_b[L], stride[L],
                    pe_l[L], rl[L], ce[L], cu[L], lst[L]);
      if (nrc != 13) $fatal(1, "%s: layer %0d's fields did not parse", NAME, L);
      $display("NOTE %s layer %0d: kb %0d n %0d m %0d ac %0d wc %0d enc %0d bias %0d stride %0d point %0d relu %0d enc_en %0d enc_up %0d last %0d",
               NAME, L, kb[L], n_out[L], m_row[L], ac_b[L], wc_b[L], enc_b[L], bias_b[L], stride[L],
               pe_l[L], rl[L], ce[L], cu[L], lst[L]);
    end
    for (int L = 0; L < 2; L++) begin
      nrc = $fscanf(fd, "%h %h %h\n", dword[L][0], dword[L][1], dword[L][2]);
      if (nrc != 3) $fatal(1, "%s: layer %0d's words did not parse", NAME, L);
      $display("NOTE %s layer %0d words %08h %08h %08h", NAME, L, dword[L][0], dword[L][1], dword[L][2]);
    end
    // the bias of both layers, each at its own base
    for (int w = 0; w < 8; w++) begin
      int ba, bv [LANES];
      nrc = $fscanf(fd, "%d %d %d %d %d\n", ba, bv[0], bv[1], bv[2], bv[3]);
      if (nrc != 5) $fatal(1, "%s: a bias line did not parse", NAME);
      bw_addr = AW'(ba);
      bw_en   = 1'b1;
      for (int k = 0; k < LANES; k++) bw_data[k] = ACC_W'(bv[k]);
      @(negedge clk);
    end
    bw_en = 1'b0;
    // the two expected lines
    for (int i = 0; i < 16; i++) begin
      nrc = $fscanf(fd, "%d", m_i);
      if (nrc != 1) $fatal(1, "%s: layer one's expected line is short at %0d", NAME, i);
      want1[i] = ACC_W'(m_i);
    end
    for (int i = 0; i < 16; i++) begin
      nrc = $fscanf(fd, "%d", m_i);
      if (nrc != 1) $fatal(1, "%s: layer two's expected line is short at %0d", NAME, i);
      want2[i] = ACC_W'(m_i);
    end
    $fclose(fd);
    repeat (3) @(negedge clk);

    // ------------------------------------------------------------------ 3 the descriptor, written the way the PS does
    write_entry(0, dword[0][0], dword[0][1], dword[0][2]);
    write_entry(1, dword[1][0], dword[1][1], dword[1][2]);
    repeat (2) @(negedge clk);

    // ------------------------------------------------------------------ 4 one start, the whole model
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    // ------------------------------------------------------------------ 5 two walks, two read outs
    for (int L = 0; L < 2; L++) begin
      wait_run_done(L);
      // THE BOUNDARY MUST NOT RELEASE UNTIL THE READ OUT IS DONE. This is the fault `quiet` exists to prevent, and
      // holding it low here is the same statement `fwd_top` makes with `ro_flush`.
      ro_drained = 1'b0;
      chk($sformatf("layer %0d reported by the engine", L), int'(mlayer), L);
      @(negedge clk);
      cap_clr = 1'b1;
      @(negedge clk);
      cap_clr = 1'b0;
      // FOUR ADDRESSES PER IMAGE, NOT `stride * 4`. The read out counts addresses and carries four answers in each;
      // the case file's `stride` counts sixteen-answer words, and multiplying it by four asked for sixteen addresses.
      for (int w = 0; w < N_OUT_TB / 4; w++) read_word(w, w);
      guard = 0;
      while (cap_cnt < N_OUT_TB / 4) begin
        @(posedge clk);
        guard++;
        if (guard > 500) begin
          fail($sformatf("layer %0d produced %0d read out addresses, expected %0d", L, cap_cnt, N_OUT_TB / 4));
          guard = 0;
          break;
        end
      end
      $display("NOTE %s layer %0d read out %0d words", NAME, L, cap_cnt);
      // THE COMPARISON, ELEMENT BY ELEMENT
      for (int i = 0; i < 16; i++) begin
        checks++;
        if (cap[i] !== ((L == 0) ? want1[i] : want2[i])) begin
          fails++;
          // EVERY FAILURE IS PRINTED. The first version capped this at twelve and a sixteen element layer hid its last
          // four answers, so the log showed a partial vector and the shape of the fault was lost.
          $display("FAIL %s: layer %0d element %0d got %0d want %0d", NAME, L, i, cap[i],
                   (L == 0) ? want1[i] : want2[i]);
        end
      end
      if (L == 0) begin
        dbg_read(833, "the encoder's block, which layer one reads");
        dbg_read(832, "the last weight block of layer zero");
        dbg_read(834, "the first weight block of layer one");
      end
      if (L == 1) dbg_read(833, "the encoder's block, after layer one has read it");
      ro_drained = 1'b1;
    end

    guard = 0;
    while (!done) begin
      @(posedge clk);
      guard++;
      if (guard > 20000) $fatal(1, "%s: done never arrived after the second walk", NAME);
    end
    repeat (4) @(negedge clk);

    // ------------------------------------------------------------------ 6 what the run cost, on the record
    $display("NOTE %s done. encoder blocks %0d, clips %0d, drops %0d, groups %0d, lost %0d, layer stall %0d",
             NAME, enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost, layer_stall);
    $display("NOTE %s store writes %0d, bridge bytes %0d, busy clocks %0d", NAME, wr_pulses, bridge_bytes, busy_cycles);

    // THE ENCODER MUST HAVE WRITTEN EXACTLY ONE BLOCK, because layer one has sixteen outputs and one image.
    chk("encoder blocks", int'(enc_blocks), 1);
    chk("encoder drops", int'(enc_drops), 0);
    chk("encoder lost blocks", int'(enc_lost), 0);

    $display("");
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

  // A HANG PRINTS ITS OWN NAME. A bench that stops with no line wastes a whole run.
  initial begin
    #2000000;
    $display("FAIL %s: the bench ran past 200 microseconds, last layer %0d, busy %b, done %b, quiet %b, stall %0d",
             NAME, mlayer, busy, done, quiet, layer_stall);
    $display("%s FAIL: watchdog", NAME);
    $fatal(1, "%s: watchdog", NAME);
  end

endmodule
