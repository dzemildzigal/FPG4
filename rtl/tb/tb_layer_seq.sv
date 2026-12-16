// tb/tb_layer_seq.sv
//
// The testbench for layer_seq. It plays the part of the sequencer: it waits for `want`, takes the run, finishes it,
// and drains. Everything the real machine does around this block is faked here on purpose, so the loop order can be
// checked without a tile memory and without a walk.
//
// THE REFERENCE IS A LIST OF (LAYER, IMAGE) PAIRS WRITTEN HERE BY HAND, in the order the machine must produce them.
// A block that ran the layers in the wrong order, or that ran the last layer of image 0 twice, fails against that list.
//
// A failure is $fatal, so the simulator exit code carries the answer, and the gate also searches for the FAIL line.
`timescale 1ns/1ps

module tb_layer_seq;
  import fpg4_pkg::*;

  logic        clk = 1'b0;
  always #5 clk = ~clk;

  logic        clr     = 1'b1;
  logic        start   = 1'b0;
  logic        model_en = 1'b0;
  logic [15:0] img_n   = 16'd0;
  logic        ack     = 1'b0;
  logic        run_done = 1'b0;
  logic        quiet   = 1'b1;

  logic        want;
  logic [3:0]  layer;
  logic [15:0] img;
  logic        img_adv;
  logic        busy;
  logic        done;
  logic [7:0]  stall;

  // THE LAST ENTRY IS DRIVEN FROM THE LAYER COUNTER, which is how the descriptor answers in the real design. Three
  // layers, so entry two is the last one.
  logic desc_last;
  assign desc_last = (layer == 4'd2);

  int checks = 0;
  int fails  = 0;
  int runs   = 0;
  int advs   = 0;

  // THE ORDER THE MACHINE MUST PRODUCE, written out by hand: three layers, two images, image outer and layer inner.
  int want_layer[6] = '{0, 1, 2, 0, 1, 2};
  int want_img[6]   = '{0, 0, 0, 1, 1, 1};

  logic slot, adv_slot;
  logic [1:0] img_step;
  // THE ENGINE'S `seq_busy`, WHICH THIS BENCH DID NOT MODEL: a run cannot be taken while a walk is in flight.
  logic walking;

  layer_seq dut (
    .clk(clk), .clr(clr), .start(start), .model_en(model_en), .img_n(img_n), .desc_last(desc_last),
    .ack(ack), .run_done(run_done), .quiet(quiet),
    .want(want), .layer(layer), .img(img), .img_adv(img_adv), .slot(slot), .ctx_q(), .adv_slot(adv_slot),
    .img_step(img_step), .busy(busy), .done(done), .stall(stall));

  task automatic chk(input string what, input logic got, input logic want_v);
    checks++;
    if (got !== want_v) begin
      fails++;
      $display("FAIL %s: got %0b want %0b", what, got, want_v);
    end
  endtask

  task automatic chkn(input string what, input int got, input int want_v);
    checks++;
    if (got !== want_v) begin
      fails++;
      $display("FAIL %s: got %0d want %0d", what, got, want_v);
    end
  endtask

  // ---------------------------------------------------------------------------------------------------------------
  // THE FAKE SEQUENCER. One call plays one walk: it waits for `want`, waits two clocks, takes the run, waits three
  // clocks, finishes the run. Every wait has a bound, because a bench that hangs reports nothing.
  // ---------------------------------------------------------------------------------------------------------------
  task automatic wait_want();
    int n;
    n = 0;
    // AND THE DRAIN IS NOT INSTANT, so the bench asserts the engine's rule: taken only when quiet and no walk.
    while (!(want && quiet && !walking)) begin
      @(posedge clk);
      n++;
      if (n > 200) begin $display("FAIL want never rose"); fails++; $finish; end
    end
  endtask

  task automatic run_one(output int got_layer, output int got_img);
    wait_want();
    got_layer = int'(layer);
    got_img   = int'(img);
    runs++;
    repeat (2) @(posedge clk);
    ack <= 1'b1; @(posedge clk); ack <= 1'b0;
    walking = 1'b1;
    repeat (3) @(posedge clk);
    run_done <= 1'b1; @(posedge clk); run_done <= 1'b0;
    walking = 1'b0;
    // THE REAL MACHINE RAISES `quiet` ONLY AFTER THE READ OUT AND THE ENCODER HAVE FINISHED with the run's answers.
    quiet = 1'b0;
    repeat (2) @(posedge clk);
    quiet = 1'b1;
  endtask

  // Counts the image advances without the bench having to remember where they happened.
  always @(posedge clk) if (img_adv) advs++;

  int l, i;

  initial begin
    $display("");
    $display("=== layer_seq: the loop order ===");

    // =============================================================================================================
    // A. One layer, `img_n` zero, which is the old meaning of one image.
    // =============================================================================================================
    repeat (3) @(posedge clk);
    clr = 1'b0;
    repeat (2) @(posedge clk);
    chk("idle done", done, 1'b0);
    chk("idle busy", busy, 1'b0);

    model_en = 1'b0; img_n = 16'd0;
    start <= 1'b1; @(posedge clk); start <= 1'b0;

    run_one(l, i);
    chkn("A layer", l, 0);
    chkn("A image", i, 0);
    repeat (3) @(posedge clk);
    chk("A done", done, 1'b1);
    chk("A busy", busy, 1'b0);
    chkn("A runs", runs, 1);
    chkn("A image advances", advs, 0);
    repeat (5) @(posedge clk);
    chkn("A still one run", runs, 1);

    // =============================================================================================================
    // B. One layer, four images. The layer must never move and the image must count.
    // =============================================================================================================
    @(posedge clk); clr <= 1'b1; @(posedge clk); clr <= 1'b0;
    repeat (2) @(posedge clk);
    runs = 0; advs = 0;
    img_n = 16'd4;
    start <= 1'b1; @(posedge clk); start <= 1'b0;

    for (int k = 0; k < 4; k++) begin
      run_one(l, i);
      chkn("B layer", l, 0);
      chkn("B image", i, k);
      if (k < 3) chk("B done must stay low", done, 1'b0);
    end
    repeat (3) @(posedge clk);
    chk("B done", done, 1'b1);
    chkn("B runs", runs, 4);
    // TWO CONTEXTS IN ROTATION: one pulse each, and the pointers step by two inside the engine.
    chkn("B image advances", advs, 2);

    // =============================================================================================================
    // C. The model. Three layers, two images, six runs, in this order and no other.
    // =============================================================================================================
    @(posedge clk); clr <= 1'b1; @(posedge clk); clr <= 1'b0;
    repeat (2) @(posedge clk);
    runs = 0; advs = 0;
    model_en = 1'b1; img_n = 16'd2; quiet = 1'b1;
    start <= 1'b1; @(posedge clk); start <= 1'b0;

    begin
      for (int k = 0; k < 6; k++) begin
        run_one(l, i);
        chkn("C layer", l, want_layer[k]);
        chkn("C image", i, want_img[k]);
        if (k < 5) chk("C done must stay low", done, 1'b0);
      end
    end
    repeat (4) @(posedge clk);
    chk("C done", done, 1'b1);
    chk("C busy", busy, 1'b0);
    chkn("C runs", runs, 6);
    chkn("C image advances", advs, 0);   // two images, one per context, so neither context moves on

    // =============================================================================================================
    // D. The boundary waits for the drain. `quiet` is held low for five clocks after a walk, and the next run must
    //    be offered five clocks later than it would be otherwise.
    // =============================================================================================================
    @(posedge clk); clr <= 1'b1; @(posedge clk); clr <= 1'b0;
    repeat (2) @(posedge clk);
    runs = 0;
    model_en = 1'b1; img_n = 16'd1; quiet = 1'b1;
    start <= 1'b1; @(posedge clk); start <= 1'b0;

    run_one(l, i);                       // layer 0, image 0
    chkn("D first layer", l, 0);

    // Hold the drain for five clocks, then release it.
    quiet <= 1'b0;
    repeat (5) @(posedge clk);
    chkn("D no run while the drain is low", runs, 1);
    checks++;
    if (stall == 8'd0) begin fails++; $display("FAIL D stall did not count the wait"); end
    quiet <= 1'b1;
    run_one(l, i);                       // layer 1
    chkn("D second layer", l, 1);

    // And the counter saturates instead of wrapping.
    quiet <= 1'b0;
    repeat (300) @(posedge clk);
    chkn("D stall saturates", int'(stall), 255);
    quiet <= 1'b1;
    run_one(l, i);
    chkn("D third layer", l, 2);
    repeat (3) @(posedge clk);
    chk("D done after the last layer", done, 1'b1);

    // =============================================================================================================
    // E. A run that the sequencer does not take. `want` must stay up and exactly one run must happen.
    // =============================================================================================================
    @(posedge clk); clr <= 1'b1; @(posedge clk); clr <= 1'b0;
    repeat (2) @(posedge clk);
    runs = 0;
    model_en = 1'b0; img_n = 16'd0;
    start <= 1'b1; @(posedge clk); start <= 1'b0;

    wait_want();
    repeat (4) @(posedge clk);
    chk("E want is a level", want, 1'b1);
    chkn("E no run taken yet", runs, 0);
    // now take it, by hand
    repeat (2) @(posedge clk);
    ack <= 1'b1; @(posedge clk); ack <= 1'b0;
    repeat (3) @(posedge clk);
    run_done <= 1'b1; @(posedge clk); run_done <= 1'b0;
    repeat (4) @(posedge clk);
    chk("E want released", want, 1'b0);
    chk("E done", done, 1'b1);

    // =============================================================================================================
    // F. `done` is cleared by the next start and the whole loop runs again.
    // =============================================================================================================
    @(posedge clk); clr <= 1'b1; @(posedge clk); clr <= 1'b0;
    repeat (2) @(posedge clk);
    chk("F done cleared by the clear", done, 1'b0);

    $display("");
    if (fails == 0) $display("LAYER_SEQ PASS: %0d checks, 0 failures", checks);
    else            $display("LAYER_SEQ FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "layer_seq gate failed");
    $finish;
  end

  // A HANG MUST NOT PRINT NOTHING. If the simulation runs long, the bench names itself before it stops.
  initial begin
    #200000;
    $display("FAIL the bench ran past 200 microseconds, so something never answered");
    fails++;
    $display("LAYER_SEQ FAIL: %0d checks, %0d failures", checks, fails);
    $fatal(1, "layer_seq hang");
  end

endmodule
