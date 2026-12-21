// tb/tb_lane.sv
//
// The gate for the whole lane. It holds NO reference model. Every expected number comes from the Python
// integer model (python/intmodel.py) through a vector file (python/lane_vectors.py), so the RTL is checked
// against code that this file does not share.
//
// HOW THE TWO PROCESSES WORK TOGETHER
//   The DRIVER reads one block per line and puts it on the input at a falling clock edge. It also pushes the
//   expected answer of that block into a queue.
//   The MONITOR looks at the outputs one nanosecond after every rising edge. When `acc_valid` is high it
//   pops the queue and compares. When it is low the register must still hold what it held before.
//   The ninth field of a line is the sticky NaN flag. A block whose scale code is FF raises it, adds nothing
//   to the accumulator, and the flag holds until the element is cleared.
//   The driver changes signals only on the falling edge and the monitor reads only just after the rising edge,
//   so the two never touch the same signal in the same instant. My first version of this bench lost to exactly
//   that race.
//
// ONE FILE, TWO FORMATS. `tb_lane` takes the format and the file as parameters. The two small modules at the
// bottom are the tops that xelab builds.
`timescale 1ns/1ps

module tb_lane
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_lane_UE6M2.txt",
    parameter string             NAME  = "LANE UE6M2"
);

  logic signed [10:0]      p27 = $signed({{2{P_EXP[8]}}, P_EXP}) + 11'sd27;
  logic                    clk = 1'b0;
  logic                    clr = 1'b0, in_valid = 1'b0;
  // THIS BENCH CLEARS BY `clr`, WHICH THE VECTOR FILE DRIVES AT EVERY TILE BOUNDARY, so it does not need the marker.
  // The marker's own gate is `tb_fwd_engine`: there the sequencer fires every clock and a wrong marker leaves the
  // accumulator uncleared, which shows up as wrong store words.
  logic                    in_last = 1'b0;
  payload_t                ia[BLOCK], iw[BLOCK];
  logic [3:0]              ea[BLOCK];
  always_comb for (int i = 0; i < BLOCK; i++) ea[i] = payload_enc(ia[i][PAYLOAD_MAG_W-1:0]);
  scale_t                  sc_a = '0, sc_w = '0;
  logic signed [10:0]      p27_ea;
  logic [3:0]              na_i;
  logic                    sa_nan_i;
  logic [5:0]              ea_d;
  always_comb begin
    if (FMT == SCALE_UE6M2) begin
      na_i = 4'd4 + {2'b00, sc_a[1:0]};
      ea_d = sc_a[7:2];
    end else begin
      na_i = 4'd8 + {1'b0, sc_a[2:0]};
      ea_d = {1'b0, sc_a[7:3]};
    end
    sa_nan_i = (sc_a == SCALE_NAN);
    p27_ea   = p27 - $signed({5'b0, ea_d});
  end
  logic signed [ACC_W-1:0] acc;
  logic                    ovf, nan, acc_valid, acc_last;
  logic                    ctl_v4 = 1'b0, ctl_last = 1'b0, ctl_valid = 1'b0;
  logic [3:0]              ctl_na2 = 4'd0;

  lane #(.FMT(FMT)) dut (.*);

  always #5 clk = ~clk;

  // ------------------------------------------------------------------------------------ the monitor
  logic [ACC_W-1:0] q_acc[$];      // the expected accumulator of every block still in the pipeline
  bit               q_ovf[$];      // and its expected overflow flag
  bit               q_nan[$];      // and its expected NaN flag
  logic [ACC_W-1:0] now_acc = '0;  // what the register must show right now
  bit               now_ovf = 1'b0;
  bit               now_nan = 1'b0;
  bit               armed   = 1'b0;
  int               checks  = 0;
  int               fails   = 0;
  int               blocks  = 0;

  always @(posedge clk) begin
    #1;
    if (armed) begin
      if (clr) begin
        now_acc = '0;
        now_ovf = 1'b0;
        now_nan = 1'b0;
      end else if (acc_valid) begin
        if (q_acc.size() == 0) begin
          fails++;
          $display("FAIL %s: acc_valid is high and no block is in flight (t=%0t)", NAME, $time);
        end else begin
          now_acc = q_acc.pop_front();
          now_ovf = q_ovf.pop_front();
          now_nan = q_nan.pop_front();
          blocks++;
        end
      end
      checks += 3;
      if (acc !== now_acc) begin
        fails++;
        if (fails <= 10) $display("FAIL %s block %0d: acc got %h want %h (t=%0t)", NAME, blocks, acc, now_acc, $time);
      end
      if (ovf !== now_ovf) begin
        fails++;
        if (fails <= 10) $display("FAIL %s block %0d: ovf got %b want %b (t=%0t)", NAME, blocks, ovf, now_ovf, $time);
      end
      if (nan !== now_nan) begin
        fails++;
        if (fails <= 10) $display("FAIL %s block %0d: nan got %b want %b (t=%0t)", NAME, blocks, nan, now_nan, $time);
      end
    end
  end

  // ------------------------------------------------------------------------------------ the driver
  int          fd, n, lines = 0;
  int          vclr, vgap, vovf, vnan;
  logic [63:0] va, vw;
  logic [7:0]  vsa, vsw;
  logic [47:0] vacc;

  initial begin
    foreach (ia[i]) begin
      ia[i] = '0;
      iw[i] = '0;
    end

    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);

    // Power up. Eight cycles of clear are more than the five of the pipeline, so no stale valid bit survives.
    clr = 1'b1;
    repeat (8) @(negedge clk);
    clr = 1'b0;
    armed = 1'b1;

    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d %h %h %h %h %h %d %d\n", vclr, vgap, va, vw, vsa, vsw, vacc, vovf, vnan);
      if (n == 9) begin
        lines++;
        if (vclr != 0) begin
          in_valid = 1'b0;
          repeat (8) @(negedge clk);       // every block in flight reaches the accumulator first
          clr = 1'b1;
          @(negedge clk);
          clr = 1'b0;
        end else if (vgap > 0) begin
          in_valid = 1'b0;
          repeat (vgap) @(negedge clk);
        end
        foreach (ia[i]) begin
          ia[i] = va[4*i +: 4];
          iw[i] = vw[4*i +: 4];
        end
        sc_a = vsa;
        sc_w = vsw;
        q_acc.push_back(vacc);
        q_ovf.push_back(vovf != 0);
        q_nan.push_back(vnan != 0);
        in_valid = 1'b1;
        @(negedge clk);
      end
    end

    in_valid = 1'b0;
    repeat (10) @(negedge clk);
    $fclose(fd);

    if (q_acc.size() != 0) begin
      fails++;
      $display("FAIL %s: %0d blocks never came out of the pipeline", NAME, q_acc.size());
    end
    if (blocks != lines) begin
      fails++;
      $display("FAIL %s: sent %0d blocks, saw %0d", NAME, lines, blocks);
    end

    $display("");
    if (fails == 0) $display("%s PASS: %0d blocks, %0d checks, 0 failures", NAME, blocks, checks);
    else            $display("%s FAIL: %0d blocks, %0d checks, %0d failures", NAME, blocks, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule

// The two tops. UE6M2 sits at point 40 and UE5M3 at point 24, as in python/lane_vectors.py.
module tb_lane_ue6m2;
  tb_lane #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_lane_UE6M2.txt"), .NAME("LANE UE6M2")) t();
endmodule

module tb_lane_ue5m3;
  tb_lane #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_lane_UE5M3.txt"), .NAME("LANE UE5M3")) t();
endmodule
