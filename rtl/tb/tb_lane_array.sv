// tb/tb_lane_array.sv
//
// The gate for four lanes side by side. It holds NO reference model: the expected numbers come from
// python/intmodel.py through the same vector files as a single lane. What this bench proves is that lane k of
// the array produces exactly what a single lane produces, and it proves it for all four k by running the whole
// file into one lane at a time. A swapped port, a shared register that should have been per lane, or a lane that
// is never driven all show up here.
//
// WHY ONE LANE AT A TIME AND NOT FOUR AT ONCE. The four lanes share `clr` and `in_valid`, and the vector file
// carries its own clear and gap pattern per block. Four independent streams would need four clear patterns at
// once. Running the file four times, once per lane, keeps the proven single lane stimulus exactly as it is and
// still touches every lane with every block of the file.
`timescale 1ns/1ps

module tb_lane_array
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter logic signed [8:0] P_EXP = 9'sd40,
    parameter string             VEC   = "tb/vec_lane_UE6M2.txt",
    parameter string             NAME  = "LANE_ARRAY UE6M2"
);

  logic signed [8:0]       p_exp = P_EXP;      // the point arrives on a port now, not a generic
  logic                    clk = 1'b0;
  logic                    clr = 1'b0, in_valid = 1'b0;
  payload_t                ia[4][BLOCK], iw[4][BLOCK];
  scale_t                  sc_a[4], sc_w[4];
  logic signed [ACC_W-1:0] acc[4];
  logic                    ovf[4], nan[4], acc_valid, acc_last;
  logic                    in_last = 1'b0;   // cleared by `clr` here, see tb_lane

  lane_array #(.FMT(FMT), .LANES(4)) dut (.*);

  always #5 clk = ~clk;

  int cur = 0;                     // the lane under test
  int checks = 0, fails = 0, blocks = 0;


  // ------------------------------------------------------------------------------------ the monitor
  logic [ACC_W-1:0] q_acc[$];
  bit               q_ovf[$];
  bit               q_nan[$];
  logic [ACC_W-1:0] now_acc = '0;
  bit               now_ovf = 1'b0;
  bit               now_nan = 1'b0;
  bit               armed   = 1'b0;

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
          if (fails <= 6)
            $display("FAIL %s lane %0d: acc_valid is high and the queue is empty at t=%0t, blocks %0d",
                     NAME, cur, $time, blocks);
        end else begin
          now_acc = q_acc.pop_front();
          now_ovf = q_ovf.pop_front();
          now_nan = q_nan.pop_front();
          blocks++;
        end
      end
      checks += 3;
      if (acc[cur] !== now_acc) begin
        fails++;
        if (fails <= 10) $display("FAIL %s lane %0d block %0d: acc got %h want %h", NAME, cur, blocks, acc[cur], now_acc);
      end
      if (ovf[cur] !== now_ovf) begin
        fails++;
        if (fails <= 10) $display("FAIL %s lane %0d block %0d: ovf got %b want %b", NAME, cur, blocks, ovf[cur], now_ovf);
      end
      if (nan[cur] !== now_nan) begin
        fails++;
        if (fails <= 10) $display("FAIL %s lane %0d block %0d: nan got %b want %b", NAME, cur, blocks, nan[cur], now_nan);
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
    for (int k = 0; k < 4; k++) begin
      foreach (ia[k][i]) begin
        ia[k][i] = '0;
        iw[k][i] = '0;
      end
      sc_a[k] = '0;
      sc_w[k] = '0;
    end

    for (cur = 0; cur < 4; cur++) begin
      fd = $fopen(VEC, "r");
      if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
      armed = 1'b0;
      q_acc.delete(); q_ovf.delete(); q_nan.delete();
      now_acc = '0; now_ovf = 1'b0; now_nan = 1'b0;
      clr   = 1'b1;
      in_valid = 1'b0;
      repeat (8) @(negedge clk);
      clr = 1'b0;
      armed = 1'b1;
      while (!$feof(fd)) begin
        n = $fscanf(fd, "%d %d %h %h %h %h %h %d %d\n", vclr, vgap, va, vw, vsa, vsw, vacc, vovf, vnan);
        if (n == 9) begin
          lines++;
          if (vclr != 0) begin
            in_valid = 1'b0;
            repeat (8) @(negedge clk);
            clr = 1'b1;
            @(negedge clk);
            clr = 1'b0;
          end else if (vgap > 0) begin
            in_valid = 1'b0;
            repeat (vgap) @(negedge clk);
          end
          foreach (ia[cur][i]) begin
            ia[cur][i] = va[4*i +: 4];
            iw[cur][i] = vw[4*i +: 4];
          end
          // The activation scale is shared by every lane in the hardware, so drive it on all lanes here.
          for (int k = 0; k < 4; k++) sc_a[k] = vsa;
          sc_w[cur] = vsw;
          // EVERY line pushes, including a clear line, because a clear line also drives in_valid and the lane
          // then produces a valid pulse for it. Skipping the push left the queue empty while the pipeline was
          // still delivering, and that showed up as 54,940 failures. This is exactly what tb_lane does, and
          // tb_lane passes 102,219 checks.
          q_acc.push_back(vacc);
          q_ovf.push_back(vovf != 0);
          q_nan.push_back(vnan != 0);
          in_valid = 1'b1;
          @(negedge clk);
        end
      end
      in_valid = 1'b0;
      repeat (10) @(negedge clk);
      armed = 1'b0;
      $display("NOTE %s lane %0d: %0d blocks, %0d checks, %0d failures, %0d expectations left",
               NAME, cur, blocks, checks, fails, q_acc.size());
      if (q_acc.size() != 0) begin
        fails++;
        $display("FAIL %s lane %0d: %0d blocks were pushed and never compared", NAME, cur, q_acc.size());
      end
      $fclose(fd);
    end

    if (fails == 0) $display("%s PASS: 4 lanes, %0d blocks, %0d checks, 0 failures", NAME, blocks, checks);
    else            $display("%s FAIL: 4 lanes, %0d blocks, %0d checks, %0d failures", NAME, blocks, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule

module tb_lane_array_ue6m2;
  tb_lane_array #(.FMT(fpg4_pkg::SCALE_UE6M2), .P_EXP(9'sd40), .VEC("tb/vec_lane_UE6M2.txt"),
                  .NAME("LANE_ARRAY UE6M2")) t();
endmodule

module tb_lane_array_ue5m3;
  tb_lane_array #(.FMT(fpg4_pkg::SCALE_UE5M3), .P_EXP(9'sd24), .VEC("tb/vec_lane_UE5M3.txt"),
                  .NAME("LANE_ARRAY UE5M3")) t();
endmodule
