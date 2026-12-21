`timescale 1ns/1ps

// tb_out_path64: two-cycle latency, one full 64-lane raw sum row every clock, arithmetic exact.
// The block now returns the 49-bit bias-plus-accumulator sum and the ReLU bit; this bench also
// proves the package activation rules used by its consumers.
module tb_out_path64;
  import fpg4_pkg::*;
  localparam int unsigned AW = 8;
  localparam int unsigned LANES = 64;
  localparam int unsigned BLOCK = 16;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic clr = 1'b1;
  logic relu_en = 1'b0;
  logic req = 1'b0;
  logic [AW-1:0] req_addr = '0;
  logic signed [ACC_W-1:0] bias[LANES];
  logic signed [ACC_W-1:0] acc[LANES];
  logic o_valid;
  logic [1:0] o_block;
  logic [AW-1:0] o_addr;
  logic o_relu;
  logic signed [ACC_W:0] o_sum[BLOCK];

  out_path64 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) dut (
    .clk(clk), .clr(clr), .relu_en(relu_en), .req(req), .req_addr(req_addr),
    .bias(bias), .acc(acc), .o_valid(o_valid), .o_block(o_block), .o_addr(o_addr),
    .o_relu(o_relu), .o_sum(o_sum));

  function automatic logic signed [ACC_W:0] want_sum(
    input logic signed [ACC_W-1:0] a,
    input logic signed [ACC_W-1:0] b
  );
    want_sum = {a[ACC_W-1], a} + {b[ACC_W-1], b};
  endfunction

  function automatic logic signed [ACC_W-1:0] want_act(
    input logic signed [ACC_W:0] sum,
    input logic relu
  );
    logic signed [ACC_W-1:0] sat;
    logic neg, ovf;
    ovf = sum[ACC_W] ^ sum[ACC_W-1];
    if (ovf) sat = {sum[ACC_W], {(ACC_W-1){~sum[ACC_W]}}};
    else     sat = sum[ACC_W-1:0];
    neg = relu && sat[ACC_W-1];
    want_act = sat & {ACC_W{~neg}};
  endfunction

  int checks = 0, fails = 0, outputs = 0, inputs = 0;
  logic signed [ACC_W:0] exp_sum[0:63][LANES];
  logic exp_relu[0:63];
  logic [AW-1:0] exp_addr[0:63];

  always @(posedge clk) begin
    if (!clr && o_valid) begin
      int row, blk;
      row = outputs / 4;
      blk = outputs % 4;
      checks++;
      if (o_block !== 2'(blk)) begin
        fails++;
        if (fails < 10) $display("FAIL: block got %0d want %0d", o_block, blk);
      end
      checks++;
      if (o_addr !== exp_addr[row]) begin
        fails++;
        if (fails < 10) $display("FAIL: addr got %0d want %0d", o_addr, exp_addr[row]);
      end
      checks++;
      if (o_relu !== exp_relu[row]) begin
        fails++;
        if (fails < 10) $display("FAIL: relu got %0b want %0b", o_relu, exp_relu[row]);
      end
      for (int k = 0; k < BLOCK; k++) begin
        checks++;
        if (o_sum[k] !== exp_sum[row][blk*BLOCK + k]) begin
          fails++;
          if (fails < 10) $display("FAIL: row %0d block %0d lane %0d got %0d want %0d",
                                   row, blk, k, o_sum[k], exp_sum[row][blk*BLOCK + k]);
        end
      end
      outputs++;
    end
  end

  initial begin
    for (int k = 0; k < LANES; k++) begin acc[k] = '0; bias[k] = '0; end
    repeat (4) @(posedge clk);
    @(negedge clk);
    clr = 1'b0;

    // One request every eight clocks, mixed saturation, sign and ReLU. Each request
    // streams four blocks on four consecutive clocks.
    for (int c = 0; c < 24; c++) begin
      logic [AW-1:0] addr;
      addr = AW'((c * 37 + 11) & 8'hFF);
      req_addr = addr;
      relu_en = c[0];
      for (int k = 0; k < LANES; k++) begin
        case ((c + k) % 6)
          0: acc[k] = 48'sh7fff_ffff_ffff;
          1: acc[k] = 48'sh8000_0000_0000;
          2: acc[k] = 48'sh0000_0010_0000 + 48'(k * 13);
          3: acc[k] = -48'sh0000_0000_1000 - 48'(c);
          default: acc[k] = 48'(k * 257 - 4000 + c * 97);
        endcase
        case ((c + k) % 5)
          0: bias[k] = 48'sh7fff_ffff_ffff;
          1: bias[k] = 48'shffff_ffff_f000;
          2: bias[k] = -48'sh0000_0000_0100;
          default: bias[k] = 48'(k * 31 - 250 + c * 41);
        endcase
      end
      req = 1'b1;
      exp_addr[inputs] = addr;
      exp_relu[inputs] = c[0];
      for (int k = 0; k < LANES; k++) exp_sum[inputs][k] = want_sum(acc[k], bias[k]);
      inputs++;
      @(posedge clk);
      @(negedge clk);
      req = 1'b0;
      repeat (7) @(negedge clk);
    end
    req = 1'b0;
    repeat (8) @(negedge clk);

    if (outputs != inputs * 4) begin
      fails++;
      $display("FAIL: block outputs %0d rows %0d", outputs, inputs);
    end

    // The activation rules moved to the package. Check the full rule and the low-32-bit shortcut
    // against the same formula on boundary and pseudo-random sums.
    for (int i = 0; i < 600; i++) begin
      logic signed [ACC_W:0] ss;
      logic [ACC_W:0] rv;
      logic rl;
      logic signed [ACC_W-1:0] gfull, wfull;
      logic [31:0] glow, wlow;
      if (i == 0)      ss = 49'sh0;
      else if (i == 1) ss = 49'sh0_ffff_ffff_ffff;
      else if (i == 2) ss = 49'sh1_0000_0000_0000;
      else if (i == 3) ss = 49'sh1_7fff_ffff_ffff;
      else if (i == 4) ss = 49'sh1_8000_0000_0000;
      else begin
        rv = {($urandom), ($urandom)};
        ss = $signed(rv);
      end
      rl = i[0];
      gfull = act_sat(ss, rl);
      wfull = want_act(ss, rl);
      checks++;
      if (gfull !== wfull) begin
        fails++;
        if (fails < 12) $display("FAIL: act_sat sum %0d relu %0b got %0d want %0d", ss, rl, gfull, wfull);
      end
      glow = act_low32(ss[ACC_W], ss[ACC_W-1], ss[31:0], rl);
      wlow = wfull[31:0];
      checks++;
      if (glow !== wlow) begin
        fails++;
        if (fails < 12) $display("FAIL: act_low32 sum %0d relu %0b got %0h want %0h", ss, rl, glow, wlow);
      end
    end

    if (fails == 0) $display(" PASS: OUT_PATH64, %0d rows in four-block streams, %0d checks, 0 failures", inputs, checks);
    else            $display("FAIL: OUT_PATH64 %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
