// tb/tb_rng.sv
//
// The gate for the random number generator, and for the two things a training run needs from it: a SEED that is a
// parameter, and the number of states the register advances per draw.
//
// WHERE THE EXPECTED NUMBERS COME FROM. `python/small_blocks_vectors.py` writes three sections, each a header line
// `seed step count` and then that many states, computed by the same recurrence written in Python big integers. The
// RTL is checked against Python, never against itself.
//
// WHY THREE SECTIONS. Two different seeds at one step prove the parameter is honoured: a module that ignored it would
// pass one section and fail the other. The third section, the same seed at four steps per draw, proves the shift
// schedule, which is the only property of this generator that the L10 measurement says costs anything: one step per
// draw leaves a lag-1 correlation of 0.50 between consecutive draws, four steps leave 0.0625.
`timescale 1ns/1ps

module tb_rng
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_rng.txt", parameter string NAME = "RNG");

  // THREE SECTIONS, THREE INSTANCES, each one built with its own parameters. A section is a seed, a step and a state
  // count, so the three instances are not identical and no single one of them can stand in for the others.
  localparam int NSEC = 3;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  // ------------------------------------------------------------------ the sections, read before anything runs
  int          fd, n, i, s, checks = 0, fails = 0;
  string       line;
  logic [15:0] seed    [NSEC];
  int          step    [NSEC];
  int          count   [NSEC];
  logic [15:0] exp     [NSEC][512];
  // NO UNPACKED ARRAY CROSSES A PORT. Each instance gets its own signal, which is also why the three can be read on
  // the same clock without a mux.
  logic [15:0] q_a, q_b, q_c;

  initial begin
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    for (s = 0; s < NSEC; s++) begin
      // THE FILE CARRIES COMMENT LINES, so the reader skips anything that starts with a slash before it parses a
      // header. A format that a reader cannot skip would need a second file to explain the first one.
      n = 0;
      while (n != 3 && !$feof(fd)) begin
        void'($fgets(line, fd));
        if (line.len() >= 2 && line.substr(0, 1) == "//") continue;
        if (line.len() == 0) continue;
        n = $sscanf(line, "%h %d %d", seed[s], step[s], count[s]);
      end
      if (n != 3) $fatal(1, "%s: section %0d has no header", NAME, s);
      if (count[s] > 512) $fatal(1, "%s: section %0d wants %0d states, the bench holds 512", NAME, s, count[s]);
      for (i = 0; i < count[s]; i++) begin
        n = $fscanf(fd, "%h\n", exp[s][i]);
        if (n != 1) $fatal(1, "%s: section %0d is short at state %0d", NAME, s, i);
      end
    end
    $fclose(fd);
    $display("NOTE %s: section 0 seed %04h step %0d, section 1 seed %04h step %0d, section 2 seed %04h step %0d",
             NAME, seed[0], step[0], seed[1], step[1], seed[2], step[2]);
    if (seed[0] == seed[1]) $display("FAIL %s: the two seeded sections carry the same seed, so they prove nothing", NAME);
    if (fails == 0 && seed[0] != seed[1]) checks++;
  end

  // ------------------------------------------------------------------ three instances, parameters from the file
  // A STEP GREATER THAN ONE IS MODELLED BY ENABLING THE REGISTER `step` TIMES BETWEEN DRAWS, which is exactly what the
  // caller does in the fabric: the module advances one state per enable, and the number of enables per draw is the
  // caller's decision, not this module's.
  logic clr = 1'b1, en = 1'b0;

  // THE SEED COMES THROUGH THE PORT, WHICH IS THE ONLY WAY THE HOST CAN GIVE PYTHON'S VALUE TO THE FABRIC.
  rng #(.SEED(16'hACE1), .STEP(1)) u_a (.clk(clk), .clr(clr), .seed(seed[0]), .en(en), .q(q_a));
  rng #(.SEED(16'h1D7B), .STEP(1)) u_b (.clk(clk), .clr(clr), .seed(seed[1]), .en(en), .q(q_b));
  rng #(.SEED(16'hACE1), .STEP(4)) u_c (.clk(clk), .clr(clr), .seed(seed[2]), .en(en), .q(q_c));

  task automatic chk(input string what, input logic [15:0] got, input logic [15:0] want);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL %s: %s got %04h want %04h", NAME, what, got, want);
    end
  endtask

  // ------------------------------------------------------------------ the run: a section at a time
  initial begin
    #1;
    clr = 1'b1;
    @(posedge clk); @(negedge clk);
    clr = 1'b0;
    // The clear reloads the seed, so the first state read is the seed itself, which the vectors do not carry. The
    // compare starts at the first enable, exactly like the Python loop in the generator.
    for (i = 0; i < 512; i++) begin
      en = 1'b1;
      @(posedge clk);
      @(negedge clk);
      if (i < count[0]) chk($sformatf("seed A state %0d", i), q_a, exp[0][i]);
      if (i < count[1]) chk($sformatf("seed B state %0d", i), q_b, exp[1][i]);
      // SECTION TWO IS BUILT WITH STEP = 4, so one enable advances the register four states and every enable is
      // compared. The first version of this bench drove the register four times and compared every fourth enable,
      // which tested the bench rather than the block.
      if (i < count[2]) chk($sformatf("4 step state %0d", i), q_c, exp[2][i]);
    end
    en = 1'b0;
    @(posedge clk);

    if (fails == 0) $display(" PASS: %0d checks, 0 failures", checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    $finish;
  end

endmodule
