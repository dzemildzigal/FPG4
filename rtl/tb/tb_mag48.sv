// tb/tb_mag48.sv
//
// The gate for the magnitude block. It holds no reference: every expected magnitude comes from Python's own
// integers in python/small_blocks_vectors.py.
`timescale 1ns/1ps

module tb_mag48
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_mag48.txt", parameter string NAME = "MAG48");

  logic signed [ACC_W-1:0] v = '0;
  logic        [ACC_W-1:0] mag;

  mag48 dut (.v(v), .mag(mag));

  int          fd, n, checks = 0, fails = 0;
  logic [47:0] vv, vmag;
  string       line;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while ($fgets(line, fd)) begin
      n = $sscanf(line, "%h %h", vv, vmag);
      if (n == 2) begin
        v = signed'(vv);
        #1;
        checks++;
        if (mag !== vmag) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: v=%h mag got %h want %h", NAME, vv, mag, vmag);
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
