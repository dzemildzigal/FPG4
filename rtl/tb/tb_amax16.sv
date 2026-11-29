// tb/tb_amax16.sv
//
// The gate for the block maximum. It holds no reference model: every expected maximum comes from Python's own
// integers in python/small_blocks_vectors.py.
//
// The stimulus moves on the falling edge only, so the clock edge never samples a signal that is changing in the
// same time step. The caller pulses `clr` between blocks, which is the contract of the block.
`timescale 1ns/1ps

module tb_amax16
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_amax16.txt", parameter string NAME = "AMAX16");

  logic                    clk = 1'b0;
  logic                    clr = 1'b1, in_valid = 1'b0, last = 1'b0;
  logic signed [ACC_W-1:0] v = '0;
  logic        [ACC_W-1:0] amax;
  logic                    done;

  amax16 dut (.clk(clk), .clr(clr), .in_valid(in_valid), .last(last), .v(v), .amax(amax), .done(done));

  always #5 clk = ~clk;

  int          fd, n, k, checks = 0, fails = 0;
  logic [47:0] blk [16];
  logic [47:0] want;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    @(negedge clk);
    clr = 1'b0;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                  blk[0],  blk[1],  blk[2],  blk[3],  blk[4],  blk[5],  blk[6],  blk[7],
                  blk[8],  blk[9],  blk[10], blk[11], blk[12], blk[13], blk[14], blk[15], want);
      if (n == 17) begin
        @(negedge clk);
        clr = 1'b1;
        @(negedge clk);
        clr = 1'b0;
        for (k = 0; k < 16; k++) begin
          @(negedge clk);
          v        = signed'(blk[k]);
          in_valid = 1'b1;
          last     = (k == 15);
        end
        @(negedge clk);
        in_valid = 1'b0;
        last     = 1'b0;
        checks += 2;
        if (done !== 1'b1) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: done got %b want 1", NAME, done);
        end
        if (amax !== want) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: amax got %h want %h", NAME, amax, want);
        end
      end
    end
    $fclose(fd);
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
