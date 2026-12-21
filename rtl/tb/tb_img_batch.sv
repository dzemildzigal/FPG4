// tb/tb_img_batch.sv
//
// THE IMAGE COUNT CROSSES TWO HUNDRED AND FIFTY FIVE, AND ONE PACKET STILL ENDS ONCE.
//
// WHY THIS FILE EXISTS. On 2026-12-08 the image count was eight bits wide, so the largest batch a single transfer could
// carry was two hundred and fifty five images. One activation image is 833 bytes of stream, so the MNIST test set needed
// forty one transfers and forty one batch setups in the processing system, which cost 0.038 s of a 0.157 s run. The count
// is sixteen bits in the text this bench ships with. NOTHING IN THE TREE COULD SEE THE DIFFERENCE: every bench before this
// one ran one image, and `tb_ro_join` says so in its own header.
//
// WHAT IS JOINED. `fwd_engine`, `out_stream`, `run_sel` and `desc_ram`, wired the way `fwd_top` wires them: the read out
// starts on `run_done`, it walks one image per layer, only the last layer of the last image raises the last beat, and the
// layer loop waits for the read out to drain before the next image. Every one of those rules is text from the shipped
// design and not a copy made here.
//
// WHY TWO HUNDRED AND SIXTY IMAGES AND NOT TEN THOUSAND. Two hundred and sixty crosses the boundary that exists, and it
// costs about thirty clocks an image. Ten thousand would take five minutes of simulation to prove nothing more: the
// counter is sixteen bits, so the next boundary is sixty five thousand five hundred and thirty six, and no run of this
// board reaches it (ten thousand images are already four hundred and eighty thousand result words).
//
// WHAT EACH IMAGE MUST ANSWER. Each image reads its own activation block, and block m carries scale code 40 + (m mod 4),
// so the answers rise in a repeating group of four and any image that is skipped, repeated or read from the wrong block
// changes the pattern. The block sum of sixteen elements with payload code 4 on both sides is 16 * 4 * 4 = 256, the term is
// the sum times a scale mantissa and the weight mantissa, 256 * N_a * 4, and the alignment shift is nought because the layer
// point is 20 and the two exponents are ten each. So the four answers are 4096, 5120, 6144 and 7168.
//
// THE FALSIFIER. On the eight bit design this file runs four images, sends sixteen words and never reaches this bench's
// count check. That is what makes it a case and not a demonstration.
`timescale 1ns/1ps

module tb_img_batch;
  import fpg4_pkg::*;

  localparam int unsigned AW    = 11;
  localparam int unsigned DEPTH = 1024;
  localparam int unsigned LANES = 4;
  localparam int unsigned IMGS  = 260;     // one past two hundred and fifty five, and eight is not a factor of it
  localparam int unsigned KB    = 1;       // one block along the reduction axis
  localparam int unsigned NOUT  = 4;       // one output group, so one address per image
  localparam int unsigned WC    = IMGS;    // the weights start after the last activation block
  localparam int unsigned POINT = 20;      // scale code 40 is exponent ten, and ten plus ten is the point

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

  logic         model_en = 1'b1;
  logic [31:0]   ro_clocks_busy;  // the walk's own clocks
  logic [31:0]   wait_w, idle_w, noreq_w;
  logic [AW-1:0] acc_base_w;   // where the engine says this image's answers are
  logic          acc_over_w;   // sticky: the batch does not fit the accumulator store
  logic [7:0]   e_kb, e_n, e_m;
  logic [AW-1:0] e_ac, e_wc, e_bias, e_acc_words;
  logic signed [8:0] e_p_exp;
  logic         e_relu, e_enc, e_up, e_last;

  // ------------------------------------------------------------------ the engine
  logic         start = 1'b0;
  logic         busy, done;
  logic         run_done, img_done, batch_last_img;
  logic [3:0]   mlayer;
  logic [7:0]   layer_stall;
  logic [15:0]  img_n_tb = 16'(IMGS);
  logic         quiet;

  logic         bw_en = 1'b0;
  logic [AW-1:0] bw_addr = '0;
  logic signed [ACC_W-1:0] bw_data[LANES];

  logic                     enc_en, enc_up;
  logic [AW-1:0]            enc_base_w;
  logic [31:0]              enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
  logic                     enc_pend_w, enc_hold_w;

  logic                     ro_req, ro_busy;
  logic [AW-1:0]            ro_addr, ro_addr_in;
  logic [31:0]              ro_sent, ro_stalls;
  logic                     ro_start, ro_tlast;
  logic [1:0]               ro_flush = 2'd0;
  logic                     o_req;
  logic [AW-1:0]            o_addr, o_addr_in;
  logic                     o_valid;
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

  // THE SINGLE LAYER REGISTERS ARE TIED OFF, so the descriptor is the only possible source of a run value.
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
    // THE RING IS OFF, so the engine never waits for a window, and `win_blk` of one makes the activation base step one
    // block per image: image m reads block m, which is what gives every image its own answer.
    .win_base({AW{1'b0}}), .win_blk(AW'(1)), .win_n(5'd0), .win_start(img_done),
    .win_credits(), .win_w(), .win_bcnt(), .ac_base_dbg(), .wait_cycles(wait_w), .idle_cycles(idle_w),
    .noreq_cycles(noreq_w), .tick32(), .last_run_at(), .done_at(),
    .fires(fires), .phase(phase_dbg), .acc_we_seen(acc_we_seen));

  // ------------------------------------------------------------------ the way out, wired as `fwd_top` wires it
  logic out_ok;
  assign out_ok = e_last;

  logic signed [31:0] cap[0:2047];
  int cap_cnt;
  int tlast_cnt;
  int tlast_at;
  always_ff @(posedge clk) begin
    if (clr) begin
      cap_cnt   <= 0;
      tlast_cnt <= 0;
      tlast_at  <= -1;
    end else if (m_valid && m_ready && out_ok) begin
      // TWO WORDS A BEAT: the low half is the lower lane, and the capture keeps words so every later check is unchanged.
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

  always_ff @(posedge clk) begin
    if (clr)                 ro_flush <= 2'd0;
    else if (ro_start)       ro_flush <= 2'd1;
    else if (ro_flush == 2'd1) ro_flush <= 2'd2;
    else if (ro_flush == 2'd2 && !ro_busy) ro_flush <= 2'd0;
  end
  assign quiet = (ro_flush == 2'd0) && !enc_pend_w && !enc_hold_w;

  assign ro_start = run_done;

  assign ro_tlast = e_last && batch_last_img;

  assign o_req     = ro_busy ? ro_req : 1'b0;
  assign o_addr    = ro_busy ? ro_addr : {AW{1'b0}};
  assign o_addr_in = ro_addr_in;

  out_stream #(.AW(AW), .LANES(LANES)) u_out (
    .clk(clk), .clr(clr),
    .start(ro_start), .img_n(16'd1), .acc_words(e_acc_words), .ends_packet(ro_tlast),
    // THE WALK READS THE REGION THE ENGINE WROTE, and this file is a MODEL MODE join, so the base moves with the image:
    // it cycles over four regions as `(image mod 4) * 16`. It was tied to zero before the region ring existed, and tied
    // to zero it now reads image nought's words for every image.
    //
    // THE STRIDE IS SIXTEEN AND NOT `acc_words`, and that is S1 (`rtl-plan` 5.68, precondition one). Every layer of an
    // image writes from the image's own base, and the widest layer here writes sixteen words, while `acc_words` is what
    // the LAST layer walks. A region of three hands the next image the addresses this one is still writing.
    .base(acc_base_w),
    .stall(enc_hold_w), .stalls(ro_stalls),
    .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid),
    .o_blk(2'd0),
    .o_sum(o_sum_raw), .o_relu(o_relu_raw),
    .ser_valid(1'b0), .ser_idx(8'd0), .ser_data(ser_zero),
    .m_valid(m_valid), .m_data(m_data), .m_last(m_last), .m_ready(m_ready),
    .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));

  // ------------------------------------------------------------------ the checks
  int checks = 0, fails = 0;
  int walk_no = 0;   // which walk this is, for the region check
  int base_bad = 0;

  // THE REGION THE ENGINE HANDS THE WALK, CHECKED WALK BY WALK. Four regions of sixteen, in order, wrapping: a base
  // that stopped stepping puts every image on image nought's words, and a base that stepped past four writes outside the
  // store. Both look like wrong answers later and like nothing at all here unless it is counted.
  always @(posedge clk) begin
    if (!clr && ro_start) begin
      checks++;
      if (int'(acc_base_w) !== ((walk_no % 4) * 16)) begin
        base_bad++;
        if (base_bad <= 4) $display("FAIL IMG_BATCH: walk %0d started at base %0d, want %0d",
                                    walk_no, int'(acc_base_w), (walk_no % 4) * 16);
      end
      walk_no <= walk_no + 1;
    end
  end

  task automatic chk(input string what, input int got, input int want_v);
    checks++;
    if (got !== want_v) begin
      fails++;
      if (fails <= 12) $display("FAIL IMG_BATCH: %s got %0d want %0d", what, got, want_v);
    end
  endtask

  task automatic write_entry(input logic [31:0] w0, input logic [31:0] w1, input logic [31:0] w2);
    for (int w = 0; w < 3; w++) begin
      @(negedge clk);
      desc_layer = 4'd0;
      desc_word  = 2'(w);
      desc_data  = (w == 0) ? w0 : (w == 1) ? w1 : w2;
      desc_we    = 1'b1;
      @(negedge clk);
      desc_we    = 1'b0;
    end
  endtask

  // ONE BLOCK INTO THE STORE, through the handshake the bridge uses.
  // THE BRIDGE WRITES BY ITS OWN COUNT, so the blocks must be handed over in address order and `base_addr` is the first
  // one. That is what a download does, and it is why this task takes no address.
  task automatic put_block(input int scale, input int code);
    for (int b = 0; b < BLOCK; b++) s_block[b] = payload_t'(code);
    s_scale = scale_t'(scale);
    s_valid = 1'b1;
    @(negedge clk);
    while (!s_ready) @(negedge clk);
    s_valid = 1'b0;
    repeat (1) @(negedge clk);
  endtask

  int guard;
  int n_words;
  int first_wrong;

  initial begin
    repeat (3) @(negedge clk);
    clr = 1'b0;

    // ------------------------------------------------------------------ 1 the store: one activation block per image, then the weights
    base_addr = {AW{1'b0}};
    for (int m = 0; m < IMGS; m++) begin
      put_block(40 + (m % 4), 4);
    end
    for (int n = 0; n < NOUT; n++) begin
      put_block(40, 4);
    end
    $display("NOTE IMG_BATCH loaded %0d blocks, the bridge counted %0d", IMGS + NOUT, words_loaded);
    repeat (4) @(negedge clk);

    // THE BIAS STORE MUST BE WRITTEN, EVEN WITH ZEROS. `acc_store` has no reset on its banks, which is right for a block
    // RAM, so an unwritten word is X in simulation and every answer becomes X. The first version of this file left it
    // unwritten and reported every word as wrong.
    bw_addr = {AW{1'b0}};
    for (int k = 0; k < LANES; k++) bw_data[k] = '0;
    bw_en = 1'b1;
    @(negedge clk);
    bw_en = 1'b0;
    repeat (2) @(negedge clk);

    // ------------------------------------------------------------------ 2 the descriptor: one layer, and it is the last
    // w0 = last, m, n, kb. w1 = point, weight base, activation base. w2 = stride, bias base, encoder base.
    write_entry(32'((1 << 27) | (1 << 16) | (NOUT << 8) | KB),
                32'((POINT << 22) | (WC << 11) | 0),
                32'((1 << 22) | (0 << 11) | 0));
    repeat (2) @(negedge clk);

    // ------------------------------------------------------------------ 3 one start for the whole batch
    start = 1'b1;
    @(negedge clk);
    start = 1'b0;

    // ------------------------------------------------------------------ 4 wait for the engine, then look at what the stream sent
    guard = 0;
    while (!done) begin
      @(posedge clk);
      guard++;
      if (guard > 4000000) begin
        $display("FAIL IMG_BATCH: done never arrived, img_cnt %0d, ro_sent %0d, mlayer %0d, busy %0b",
                 dut.u_shell.img_cnt, ro_sent, mlayer, busy);
        // ONE VALUE PER ARGUMENT AND NO UNPACKED ARRAY: `%0d` on an array is fault 56's shape and prints nothing useful.
        $display("FAIL IMG_BATCH: loop state %0d and %0d n_img %0d img %0d want %0b img_adv %0b",
                 dut.u_shell.u_layers.st[0], dut.u_shell.u_layers.st[1], dut.u_shell.u_layers.n_img, dut.u_shell.u_layers.img, dut.u_shell.u_layers.want,
                 dut.u_shell.u_layers.img_adv);
        $display("FAIL IMG_BATCH: quiet %0b ro_flush %0d enc_pend %0b enc_hold %0b run_done %0b last %0b",
                 quiet, ro_flush, enc_pend_w, enc_hold_w, run_done, e_last);
        $fatal(1, "IMG_BATCH: the run never finished");
      end
    end
    repeat (40) @(posedge clk);

    // WHAT THE RUN THINKS IT WAS, before anything is compared. A wrong answer is a wrong answer; these say whether it
    // came from the descriptor, the point, or the memory.
    $display("NOTE IMG_BATCH layer %0d, kb %0d n %0d m %0d ac %0d wc %0d stride %0d point %0d, win_blk %0d",
             mlayer, e_kb, e_n, e_m, e_ac, e_wc, e_acc_words, e_p_exp, 1);
    $display("NOTE IMG_BATCH raw_acc %0d, fires32 %0d, ro_sent %0d, img_cnt %0d, layer_img %0d",
             raw_acc, fires32, ro_sent, dut.u_shell.img_cnt, dut.u_shell.u_layers.img);
    for (int w = 0; w < 6; w++) $display("NOTE IMG_BATCH word %0d is %0d", w, int'(cap[w]));
    // AND WHAT THE MEMORY REALLY HOLDS, for the activation block of image zero and for a weight block.
    @(negedge clk);
    dbg_addr = AW'(0);
    dbg_req  = 1'b1;
    @(negedge clk);
    dbg_req  = 1'b0;
    @(negedge clk);
    $display("NOTE IMG_BATCH block 0 raw %018h scale %0d", dbg_word, dbg_word[7:0]);
    @(negedge clk);
    dbg_addr = AW'(WC);
    dbg_req  = 1'b1;
    @(negedge clk);
    dbg_req  = 1'b0;
    @(negedge clk);
    $display("NOTE IMG_BATCH block %0d raw %018h scale %0d", WC, dbg_word, dbg_word[7:0]);

    // THE COUNT OF IMAGES THE ENGINE ACTUALLY RAN. Two hundred and fifty nine is the last index of two hundred and sixty,
    // and an eight bit counter cannot hold it.
    // `img_cnt` COUNTS FINISHED IMAGES, so after the last one it holds the count and not the index. `img` in the layer
    // loop is the index of the image being run, and it stops one short of the count.
    // THE IDLE PER IMAGE, MEASURED HERE SO IT DOES NOT NEED A BUILD. The board reads 253 idle clocks an image and 248 of
    // them are "nothing in the air". This bench runs the whole pipeline at the consumer's size, so if it reproduces that
    // number then the 248 can be taken apart in simulation, for free, instead of with counters that cost a bitstream.
    $display("NOTE IMG_BATCH idle %0.1f clocks per image: of it no request %0.1f, ring wait %0.1f, walk %0.1f, arithmetic %0.1f",
             real'(idle_w) / real'(IMGS), real'(noreq_w) / real'(IMGS), real'(wait_w) / real'(IMGS),
             real'(ro_clocks_busy) / real'(IMGS), real'(fires32) / real'(IMGS));
    chk("the engine's image counter", int'(dut.u_shell.img_cnt), IMGS);
    chk("words the stream sent", int'(ro_sent), int'(IMGS * NOUT));
    chk("images the layer loop ran", int'(dut.u_shell.u_layers.img), IMGS - 1);
    chk("fires, one per block pair per image", int'(fires32), int'(IMGS * KB));

    n_words = cap_cnt;
    chk("words captured", n_words, int'(IMGS * NOUT));
    chk("last beats raised", tlast_cnt, 1);
    chk("the last beat was on the last word", tlast_at, int'(IMGS * NOUT) - 1);

    // EVERY WORD, IN ORDER. Word w belongs to image w / NOUT and to output w % NOUT, and every output of an image answers
    // the same value because the four weight blocks are equal. The value is 4096, 5120, 6144 or 7168 by the image's block
    // scale: 16 * 4 * 4 = 256 for the block sum, times a scale mantissa of 4 plus the weight mantissa of 4.
    first_wrong = -1;
    for (int w = 0; w < n_words; w++) begin
      int m;
      int want_v;
      m = w / int'(NOUT);
      want_v = 4096 + 1024 * (m % 4);
      if (int'(cap[w]) !== want_v && first_wrong < 0) begin
        first_wrong = w;
        $display("FAIL IMG_BATCH: word %0d of image %0d is %0d and the model says %0d", w, m, int'(cap[w]), want_v);
      end
      checks++;
      if (int'(cap[w]) !== want_v) fails++;
    end
    chk("the first wrong word", first_wrong, -1);
    // AND THE FOUR VALUES REALLY ARE FOUR, so a run that answered one constant every image cannot pass this file.
    // THE FIRST FOUR IMAGES, NOT THE FIRST FOUR WORDS: four words are the four OUTPUTS of one image, which are equal by
    // construction. The first version of this check compared those and demanded three differences out of them.
    chk("distinct answers in the first four images",
        int'((int'(cap[0]) != int'(cap[NOUT])) + (int'(cap[NOUT]) != int'(cap[2 * NOUT]))
             + (int'(cap[2 * NOUT]) != int'(cap[3 * NOUT]))), 3);

    if (fails == 0)
      $display(" PASS: IMG_BATCH %0d images in one run, %0d words, one last beat, %0d checks", IMGS, n_words, checks);
    else
      $display("FAIL IMG_BATCH: %0d checks, %0d failures", checks, fails);
    $finish;
  end

endmodule
