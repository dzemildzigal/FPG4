// tb/tb_desc_ram.sv
//
// The testbench for desc_ram. It writes the table through the same three word port the register file drives, then
// reads every entry back and compares each field against a NUMBER THAT IS WRITTEN HERE BY HAND.
//
// THE NUMBERS ARE THE POINT. If the bench computed its expectations from `desc_t` with the same shifts the module
// uses, a swapped field would pass. Every expected value below was worked out from the three literal words and the
// field table in `docs/rtl-plan.md` section 5.62, so a field that moves fails here and nowhere else.
//
// A failure is $fatal, so the simulator exit code carries the answer, and the gate also searches for the FAIL line.
`timescale 1ns/1ps

module tb_desc_ram;
  import fpg4_pkg::*;

  logic       we;
  logic [3:0] wr_layer;
  logic [1:0] wr_word;
  logic [31:0] wr_data;
  logic [3:0] rd_layer;
  logic [3:0] rd_layer_n = 4'd0;
  desc_t      q;

  int checks = 0;
  int fails  = 0;

  // THE CLOCK IS DRIVEN HERE, and the write task waits for its own edges, so a write and a settle are one call.
  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic signed [8:0] p_next;
  desc_ram dut (.clk(clk), .we(we), .wr_layer(wr_layer), .wr_word(wr_word), .wr_data(wr_data),
                .rd_layer(rd_layer), .q(q), .rd_layer_n(rd_layer_n), .p_next(p_next));

  task automatic chk(input string what, input logic got, input logic want);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL %s: got %0b want %0b", what, got, want);
    end
  endtask

  task automatic chk32(input string what, input logic [31:0] got, input logic [31:0] want);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL %s: got 0x%08h want 0x%08h", what, got, want);
    end
  endtask

  task automatic chk_s(input string what, input logic signed [8:0] got, input int want);
    checks++;
    if ($signed(got) !== want) begin
      fails++;
      $display("FAIL %s: got %0d want %0d", what, $signed(got), want);
    end
  endtask

  // One write of one word, then settle. The write happens on the rising edge, so the task waits for the edge.
  task automatic wr(input int layer, input int word, input logic [31:0] data);
    @(negedge clk);
    we = 1'b1; wr_layer = 4'(layer); wr_word = 2'(word); wr_data = data;
    @(negedge clk);
    we = 1'b0;
  endtask

  initial begin
    $display("");
    $display("=== desc_ram: eight entries of one hundred twenty eight bits ===");

    we = 1'b0; wr_layer = '0; wr_word = '0; wr_data = '0; rd_layer = '0;

    // ---------------------------------------------------------------------------------------------
    // 1. The width. A field added without a width taken from somewhere else would change this.
    // ---------------------------------------------------------------------------------------------
    checks++;
    if ($bits(desc_t) != 128) begin fails++; $display("FAIL desc_t is %0d bits, not 128", $bits(desc_t)); end

    // ---------------------------------------------------------------------------------------------
    // 2. Entry zero, every field, against numbers worked out by hand.
    //    word 0 = 0xA55A1122  word 1 = 0x6DB55AD5  word 2 = 0xC3962D35
    // ---------------------------------------------------------------------------------------------
    wr(0, 0, 32'hA55A_1122);
    wr(0, 1, 32'h6DB5_5AD5);
    wr(0, 2, 32'hC396_2D35);
    wr(0, 3, 32'hA1B2_C3D4);
    rd_layer = 4'd0;
    #1;

    $display(" entry 0: kb %0d  n %0d  m %0d  relu %0b enc %0b last %0b | ac %0d wc %0d p %0d | enc %0d bias %0d stride %0d",
             q.d_kb, q.d_n, q.d_m, q.relu_en, q.enc_en, q.last, q.ac_base, q.wc_base, $signed(q.p_exp),
             q.enc_base, q.bias_base, q.ac_stride);

    chk32("word0.d_kb",    {24'd0, q.d_kb}, 32'd34);          // 0x22
    chk32("word0.d_n",     {24'd0, q.d_n},  32'd17);          // 0x11
    chk32("word0.d_m",     {24'd0, q.d_m},  32'd90);          // 0x5A
    chk("word0.relu_en",   q.relu_en, 1'b1);                  // bit 24 of 0xA5
    chk("word0.enc_en",    q.enc_en,  1'b0);                  // bit 25
    chk("word0.enc_up",    q.enc_up,  1'b1);                  // bit 26
    chk("word0.last",      q.last,    1'b0);                  // bit 27
    chk("word0.wsrc",      q.wsrc,    1'b0);                  // bit 28, RESERVED
    chk32("word0.ofmt",    {30'd0, q.ofmt}, 32'd1);           // bits 30:29, RESERVED
    chk("word0.order",     q.order,   1'b1);                  // bit 31, RESERVED
    chk32("word1.ac_base", {21'd0, q.ac_base}, 32'd725);      // 0x2D5
    chk32("word1.wc_base", {21'd0, q.wc_base}, 32'd1707);     // 0x6AB
    chk_s ("word1.p_exp",  q.p_exp, -74);                     // 0x1B6 as nine bits
    chk("word1.spare1",    q.spare1,  1'b0);
    chk32("word2.enc_base",   {21'd0, q.enc_base},  32'd1333); // 0x535
    chk32("word2.bias_base",  {21'd0, q.bias_base}, 32'd709);  // 0x2C5
    chk32("word2.ac_stride",  {22'd0, q.ac_stride}, 32'd782);  // 0x30E
    chk32("word3.w_base",     q.w_base, 32'hA1B2_C3D4);

    // ---------------------------------------------------------------------------------------------
    // 3. Every entry holds its own data, and a write to one entry cannot be seen in another.
    // ---------------------------------------------------------------------------------------------
    for (int e = 1; e < 8; e++) begin
      wr(e, 0, 32'h1000_0000 + 32'(e));
      wr(e, 1, 32'h2000_0000 + 32'(e));
      wr(e, 2, 32'h3000_0000 + 32'(e));
      wr(e, 3, 32'h4000_0000 + 32'(e));
    end
    for (int e = 0; e < 8; e++) begin
      rd_layer = 4'(e);
      #1;
      if (e == 0) begin
        chk32("entry0 survives", {24'd0, q.d_kb}, 32'd34);
      end else begin
        chk32("entry word0", {24'd0, q.d_kb}, 32'h0000_0000 + 32'(e));
        chk32("entry ac_base", {21'd0, q.ac_base}, 32'h0000_0000 + 32'(e));
        chk32("entry enc_base", {21'd0, q.enc_base}, 32'h0000_0000 + 32'(e));
        chk32("entry w_base", q.w_base, 32'h4000_0000 + 32'(e));
      end
    end
    // THE NEXT-LAYER POINT PORT answers the entry `rd_layer_n` names, and only the point field: entry zero's point is
    // -74, and every entry from one to seven holds word1 = 0x2000_0000 + e whose point field [30:22] is 0x80, which as a
    // nine bit signed value is +128 and not -128.
    rd_layer_n = 4'd0;
    #1;
    chk_s("p_next entry 0", p_next, -74);
    for (int e = 1; e < 8; e++) begin
      rd_layer_n = 4'(e);
      #1;
      chk_s("p_next entry", p_next, 128);
    end

    // ---------------------------------------------------------------------------------------------
    // 4. A write to a DIFFERENT entry while one is being read must not move the read.
    // ---------------------------------------------------------------------------------------------
    rd_layer = 4'd3;
    #1;
    checks++;
    if (q.d_kb !== 8'd3) begin fails++; $display("FAIL read of entry 3 before the write: %0d", q.d_kb); end
    wr(4, 0, 32'hDEAD_BEEF);
    #1;
    checks++;
    if (q.d_kb !== 8'd3) begin fails++; $display("FAIL a write to entry 4 moved the read of entry 3"); end

    // ---------------------------------------------------------------------------------------------
    // 5. Word three is the DDR weight base. A write there lands in w_base only and leaves the other words alone.
    // ---------------------------------------------------------------------------------------------
    wr(3, 3, 32'hFFFF_FFFF);
    rd_layer = 4'd3;
    #1;
    chk32("word 3 is w_base", q.w_base, 32'hFFFF_FFFF);
    chk32("word 3 leaves word 0", {24'd0, q.d_kb}, 32'd3);

    // ---------------------------------------------------------------------------------------------
    // 6. The later write wins.
    // ---------------------------------------------------------------------------------------------
    wr(5, 0, 32'h0000_00AA);
    wr(5, 0, 32'h0000_0055);
    rd_layer = 4'd5;
    #1;
    chk32("later write wins", {24'd0, q.d_kb}, 32'h55);

    // ---------------------------------------------------------------------------------------------
    // 7. The configuration is updated in place, which is what the processing system does when it rewrites one layer.
    // ---------------------------------------------------------------------------------------------
    wr(6, 2, 32'h0000_0100);
    rd_layer = 4'd6;
    #1;
    chk32("in place, before", {21'd0, q.enc_base}, 32'h100);
    wr(6, 2, 32'h0000_0200);
    #1;
    chk32("in place, after", {21'd0, q.enc_base}, 32'h200);

    // ---------------------------------------------------------------------------------------------
    // 8. A write with `we` low changes nothing. Entry 7 was written in step 3 and must still read 7.
    // ---------------------------------------------------------------------------------------------
    rd_layer = 4'd7;
    @(negedge clk);
    we = 1'b0; wr_layer = 4'd7; wr_word = 2'd0; wr_data = 32'h1234_5678;
    @(negedge clk);
    chk32("we low is ignored", {24'd0, q.d_kb}, 32'd7);
    chk32("we low left word 1 alone", {21'd0, q.ac_base}, 32'd7);

    $display("");
    if (fails == 0) $display("DESC_RAM PASS: %0d checks, 0 failures", checks);
    else            $display("DESC_RAM FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "desc_ram gate failed");
    $finish;
  end

endmodule
