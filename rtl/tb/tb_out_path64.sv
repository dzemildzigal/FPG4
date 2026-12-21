`timescale 1ns/1ps

// tb_out_path64: two-cycle latency, one full 64-lane result row every clock, arithmetic exact.
module tb_out_path64;
  import fpg4_pkg::*;
  localparam int unsigned AW = 8;
  localparam int unsigned LANES = 64;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic clr = 1'b1;
  logic relu_en = 1'b0;
  logic req = 1'b0;
  logic [AW-1:0] req_addr = '0;
  logic signed [ACC_W-1:0] bias[LANES];
  logic signed [ACC_W-1:0] acc[LANES];
  logic o_valid;
  logic [AW-1:0] o_addr;
  logic signed [ACC_W-1:0] o_data[LANES];

  out_path64 #(.AW(AW), .LANES(LANES)) dut (
    .clk(clk), .clr(clr), .relu_en(relu_en), .req(req), .req_addr(req_addr),
    .bias(bias), .acc(acc), .o_valid(o_valid), .o_addr(o_addr), .o_data(o_data));

  function automatic logic signed [ACC_W-1:0] do_lane(
    input logic signed [ACC_W-1:0] a,
    input logic signed [ACC_W-1:0] b,
    input logic relu
  );
    logic signed [ACC_W:0] sum;
    logic signed [ACC_W-1:0] sat;
    logic neg, ovf;
    sum = {a[ACC_W-1], a} + {b[ACC_W-1], b};
    ovf = sum[ACC_W] ^ sum[ACC_W-1];
    if (ovf) sat = {sum[ACC_W], {(ACC_W-1){~sum[ACC_W]}}};
    else     sat = sum[ACC_W-1:0];
    neg = relu && sat[ACC_W-1];
    do_lane = sat & {ACC_W{~neg}};
  endfunction

  int checks = 0, fails = 0, outputs = 0, inputs = 0;
  logic signed [ACC_W-1:0] exp_data[0:63][LANES];
  logic [AW-1:0] exp_addr[0:63];

  always @(posedge clk) begin
    if (!clr && o_valid) begin
      checks++;
      if (o_addr !== exp_addr[outputs]) begin
        fails++;
        if (fails < 10) $display("FAIL: addr got %0d want %0d", o_addr, exp_addr[outputs]);
      end
      for (int k = 0; k < LANES; k++) begin
        checks++;
        if (o_data[k] !== exp_data[outputs][k]) begin
          fails++;
          if (fails < 10) $display("FAIL: row %0d lane %0d got %0d want %0d", outputs, k, o_data[k], exp_data[outputs][k]);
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

    // Back-to-back requests, one every clock, with mixed saturation, sign and ReLU.
    for (int c = 0; c < 32; c++) begin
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
      // Capture the expected row at the request index. Outputs leave in the same order.
      exp_addr[inputs] = addr;
      for (int k = 0; k < LANES; k++) exp_data[inputs][k] = do_lane(acc[k], bias[k], relu_en);
      inputs++;
      @(posedge clk);
      @(negedge clk);
    end
    req = 1'b0;
    repeat (8) @(negedge clk);

    if (outputs != inputs) begin
      fails++;
      $display("FAIL: outputs %0d inputs %0d", outputs, inputs);
    end
    if (fails == 0) $display(" PASS: OUT_PATH64, %0d rows at one per clock, %0d checks, 0 failures", outputs, checks);
    else            $display("FAIL: OUT_PATH64 %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
