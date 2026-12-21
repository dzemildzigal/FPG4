`timescale 1ns/1ps

// tb_bias_read64: write two layers of 64 biases, switch bases, prove the parallel output reads all 64 at once.
module tb_bias_read64;
  import fpg4_pkg::*;
  localparam int LANES = 64;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic clr = 1'b1;
  logic wr_en = 1'b0;
  logic [10:0] wr_addr = '0;
  logic [6:0] wr_idx = '0;
  logic signed [ACC_W-1:0] wr_data = '0;
  logic [10:0] read_base = '0;
  logic signed [ACC_W-1:0] bias[LANES];
  logic ready, loading;

  bias_read64 #(.LANES(LANES)) dut (
    .clk(clk), .clr(clr), .wr_en(wr_en), .wr_addr(wr_addr), .wr_idx(wr_idx), .wr_data(wr_data),
    .read_base(read_base), .bias(bias), .ready(ready), .loading(loading));

  int checks = 0, fails = 0;

  task automatic write_layer(input int base, input int tag);
    for (int k = 0; k < LANES; k++) begin
      @(negedge clk);
      wr_en = 1'b1; wr_addr = 11'(base); wr_idx = 7'(k);
      wr_data = 48'(tag * 1000 + k * 17 - 300);
      @(negedge clk);
      wr_en = 1'b0;
    end
  endtask

  task automatic check_layer(input int tag);
    int t;
    begin
      // Wait one clock so the combinational ready flag sees the new base / finished write.
      @(negedge clk);
      t = 0;
      while (!ready && t < 100) begin @(negedge clk); t++; end
      if (!ready) begin fails++; $display("FAIL: not ready after 100 clocks"); end
      for (int k = 0; k < LANES; k++) begin
        checks++;
        if (bias[k] !== 48'(tag * 1000 + k * 17 - 300)) begin
          fails++;
          if (fails < 10) $display("FAIL tag %0d lane %0d got %0d want %0d", tag, k, bias[k], tag*1000+k*17-300);
        end
      end
    end
  endtask

  initial begin
    repeat (4) @(posedge clk);
    @(negedge clk); clr = 1'b0;
    // Layer 0 at base 0
    read_base = 11'd0;
    write_layer(0, 1);
    check_layer(1);
    // Layer 1 at base 1
    read_base = 11'd1;
    write_layer(1, 2);
    check_layer(2);
    // Switch back to base 0 without rewriting: cache must reload from storage
    read_base = 11'd0;
    check_layer(1);
    if (fails == 0) $display(" PASS: BIAS_READ64, %0d checks, 0 failures", checks);
    else            $display("FAIL: BIAS_READ64 %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
