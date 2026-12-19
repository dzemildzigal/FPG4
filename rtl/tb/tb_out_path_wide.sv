// tb/tb_out_path_wide.sv
//
// Proves the wide (LANES=64) `out_path`: the accumulator snapshot shift register, the four lanes per clock
// read-out, the bias group stream timing, saturation, ReLU and the serial group stream.
`timescale 1ns/1ps

module tb_out_path_wide;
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
  logic signed [ACC_W-1:0] bias_grp[4];
  logic signed [ACC_W-1:0] acc[LANES];
  logic o_valid;
  logic [AW-1:0] o_addr;
  logic signed [ACC_W-1:0] o_data[LANES];
  logic ser_valid;
  logic [7:0] ser_idx;
  logic signed [ACC_W-1:0] ser_data[4];

  out_path #(.AW(AW), .LANES(LANES)) dut (
    .clk(clk), .clr(clr), .relu_en(relu_en), .req(req), .req_addr(req_addr),
    .bias(bias), .bias_grp(bias_grp), .acc(acc),
    .o_valid(o_valid), .o_addr(o_addr), .o_data(o_data),
    .ser_valid(ser_valid), .ser_idx(ser_idx), .ser_data(ser_data));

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

  logic signed [ACC_W-1:0] want_bias[LANES];
  logic signed [ACC_W-1:0] want_acc[LANES];
  int ser_seen, fails, checks;
  logic in_req;

  always @(posedge clk) begin
    if (!clr && ser_valid) begin
      if (int'(ser_idx) != ser_seen * 4) begin
        fails++;
        $display("FAIL: serial group order: idx %0d, group %0d", ser_idx, ser_seen);
      end
      for (int k = 0; k < 4; k++) begin
        checks++;
        if (ser_data[k] !== do_lane(want_acc[ser_seen*4+k], want_bias[ser_seen*4+k], relu_en)) begin
          fails++;
          $display("FAIL: serial group %0d lane %0d got %0d want %0d", ser_seen, k, ser_data[k],
                   do_lane(want_acc[ser_seen*4+k], want_bias[ser_seen*4+k], relu_en));
        end
      end
      ser_seen++;
    end
  end

  task automatic run_case(input int case_id, input logic rl);
    logic [AW-1:0] addr;
    begin
      @(negedge clk);
      rl_drive: begin relu_en = rl; end
      addr = AW'((case_id * 37 + 11) & 8'hFF);
      req_addr = addr;
      for (int k = 0; k < LANES; k++) begin
        // Mix negatives, saturation edges and ordinary values.
        case ((case_id + k) % 5)
          0: acc[k] = 48'sh7fff_ffff_ffff;
          1: acc[k] = 48'sh8000_0000_0000;
          2: acc[k] = 48'sh0000_0010_0000 + 48'(k * 13);
          default: acc[k] = 48'(k * 257 - 4000 + case_id * 97);
        endcase
        case ((case_id + k) % 4)
          0: bias[k] = 48'sh7fff_ffff_ffff;
          1: bias[k] = 48'shffff_ffff_f000;
          default: bias[k] = 48'(k * 31 - 250 + case_id * 41);
        endcase
        want_acc[k] = acc[k];
        want_bias[k] = bias[k];
      end
      for (int k = 0; k < 4; k++) bias_grp[k] = bias[k];
      req = 1'b1;
      ser_seen = 0;
      @(posedge clk);
      @(negedge clk);
      req = 1'b0;
      for (int g = 1; g < 16; g++) begin
        for (int k = 0; k < 4; k++) bias_grp[k] = bias[g*4 + k];
        @(posedge clk);
        @(negedge clk);
      end
      @(posedge clk);
      @(negedge clk);
      checks++;
      if (o_valid !== 1'b1) begin
        fails++;
        $display("FAIL case %0d: o_valid did not rise after the last group", case_id);
      end
      checks++;
      if (o_addr !== addr) begin
        fails++;
        $display("FAIL case %0d: o_addr got %0d want %0d", case_id, o_addr, addr);
      end
      checks++;
      if (ser_seen !== 16) begin
        fails++;
        $display("FAIL case %0d: %0d serial groups, want 16", case_id, ser_seen);
      end
      for (int k = 0; k < LANES; k++) begin
        checks++;
        if (o_data[k] !== do_lane(acc[k], bias[k], rl)) begin
          fails++;
          $display("FAIL case %0d lane %0d got %0d want %0d", case_id, k, o_data[k],
                   do_lane(acc[k], bias[k], rl));
        end
      end
      @(posedge clk);
      @(negedge clk);
    end
  endtask

  initial begin
    for (int k = 0; k < LANES; k++) begin
      acc[k] = '0; bias[k] = '0; want_acc[k] = '0; want_bias[k] = '0;
    end
    for (int k = 0; k < 4; k++) bias_grp[k] = '0;
    fails = 0; checks = 0; ser_seen = 0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    clr = 1'b0;
    for (int c = 0; c < 8; c++) run_case(c, c[0]);
    if (fails == 0) $display("OUT_PATH_WIDE PASS: %0d checks, 0 failures", checks);
    else            $display("FAIL: OUT_PATH_WIDE %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
