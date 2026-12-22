// tb/tb_norm_window.sv
//
// The gate for the shared normaliser. It holds no reference model: every expected window, sticky bit and
// overflow bit comes from Python's own shift and mask in python/small_blocks_vectors.py, which does not share
// the converging barrel under test.
`timescale 1ns/1ps

module tb_norm_window
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_norm_window.txt", parameter string NAME = "NORM_WINDOW");

  logic        [ACC_W-1:0] x = '0;
  logic signed [6:0]       sft = '0;
  logic        [10:0]      win;
  logic                    sticky, high;

  norm_window dut (.clk(1'b0), .x(x), .sft(sft), .pre_left(1'b0), .pre_d(6'd0), .pre_dl(6'd0), .pre_big(1'b0),
                   .win(win), .sticky(sticky), .high(high));

  int          fd, n, vsft, vsticky, vhigh, checks = 0, fails = 0;
  logic [47:0] vx, vwin;
  string       line;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    while (!$feof(fd)) begin
      line = "";
      if ($fgets(line, fd) == 0) break;
      if (line.len() >= 2 && line[0] == "/" && line[1] == "/") continue;
      n = $sscanf(line, "%h %d %h %d %d\n", vx, vsft, vwin, vsticky, vhigh);
      if (n == 5) begin
        x   = vx;
        sft = signed'(7'(vsft));
        #1;
        checks += 3;
        if (win !== 11'(vwin)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: x=%h sft=%0d win got %h want %h", NAME, vx, vsft, win, vwin);
        end
        if (sticky !== (vsticky != 0)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: x=%h sft=%0d sticky got %b want %b", NAME, vx, vsft, sticky, vsticky);
        end
        if (high !== (vhigh != 0)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: x=%h sft=%0d high got %b want %b", NAME, vx, vsft, high, vhigh);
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
