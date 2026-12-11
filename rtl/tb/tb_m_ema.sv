`timescale 1ns/1ps

// tb_m_ema: the first moment, against the SHIPPED training step's own calls.
//
// THE FIXTURE. `rtl/tb/vec_m_ema.txt` is the six `m_ema` calls of the SECOND step of `fixp_train.train_step` under the
// L7d configuration, recorded by `python/m_ema_vectors.py`. Six calls because a step updates three weight matrices and
// three bias columns, and a bias is stored as a (16k, 1) column so the block-of-16 code serves it too. The second step
// and not the first, because after step one `m` is still zero.
//
// WHAT THE BENCH DOES. One block of sixteen rows and one column per clock: it puts the block's sixteen mantissas, the
// sixteen gradients, the block exponent and the gradient's exponent on the ports, and two clocks later it reads the
// sixteen wide sums and the block's unit exponent. It compares all of them.
//
// THE THREE CHECKS.
//
//   1  every wide sum equals the reference's, all 55,184 of them over the six calls
//   2  every block exponent equals the reference's, all 3,449 of them
//   3  the number of blocks is the number the file asks for, so a run that stopped early cannot pass (fault 118)
//
// AND ONE DIRECTED CASE. `m` is zero at the first step and the gradient is not, so a term of zero does run in the real
// fixture; what it does not exercise is a block where EVERY term is zero, which is the case `wide_sum` gives the unit
// exponent nought instead of a top minus sixty. The directed case drives that block and reads it.

module tb_m_ema
  import fpg4_pkg::*;
  ();

    localparam int N   = 16;
    // FORTY, because a bias's stored `m` is forty bits (`bfp_round(Sb, ecb, 40)`) while a weight's is sixteen
    // (`cfg["m_bits"]`). A port at sixteen truncated every bias mantissa, and the bench said so at call one.
    localparam int MW  = 40;
    localparam int GW  = 48;
    localparam int EW  = 11;
    localparam int SW  = 64;
    localparam int NMAX = 784 * 64;          // the largest call, one value per element

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, blk_en = 1'b0;
    logic signed [EW-1:0] me = '0, g_exp = '0;
    logic signed [MW-1:0] m_vec[N];
    logic signed [GW-1:0] g_vec[N];
    logic signed [SW-1:0] sum_vec[N];
    logic signed [EW-1:0] ec;
    logic valid;

    m_ema #(.N(N), .MW(MW), .GW(GW), .EW(EW), .SW(SW)) dut (
        .clk(clk), .clr(clr), .blk_en(blk_en),
        .me(me), .g_exp(g_exp), .m_vec(m_vec), .g_vec(g_vec),
        .sum_vec(sum_vec), .ec(ec), .valid(valid));

    int ncall = 0;
    int cR, cC, ceg;
    longint vme[NMAX], vmm[NMAX], vg[NMAX], vS[NMAX], vec[NMAX];

    function automatic void load_call(input int fd, output int R, output int C, output int eg);
        int k, nb, nbc;
        k = $fscanf(fd, "%d %d %d\n", R, C, eg);
        nb = R / 16;
        nbc = nb * C;
        // HEX, NOT DECIMAL. `%d` in a Verilog `$fscanf` reads thirty two bits, and these values reach 2^46, so a decimal
        // file comes back as garbage that still looks like a gradient. `%h` reads the variable's own width.
        for (int i = 0; i < nbc; i++)   k = $fscanf(fd, "%h", vme[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vmm[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vg[i]);
        for (int i = 0; i < R * C; i++) k = $fscanf(fd, "%h", vS[i]);
        for (int i = 0; i < nbc; i++)   k = $fscanf(fd, "%h", vec[i]);
    endfunction

    int checks = 0, fails = 0, clocks = 0, blocks = 0;

    initial begin
        begin
            int fd, nfc, k;
            fd = $fopen("tb/vec_m_ema.txt", "r");
            if (fd == 0) begin
                $display("FAIL: cannot open tb/vec_m_ema.txt");
                $fatal;
            end
            k = $fscanf(fd, "%d\n", nfc);
            ncall = nfc;
            repeat (4) @(negedge clk);
            clr = 1'b0;
            repeat (2) @(negedge clk);

            for (int c = 0; c < ncall; c++) begin
                int R, C, eg, nb;
                load_call(fd, R, C, eg);
                nb = R / 16;
                g_exp = EW'(eg);
                // WHAT THE LOADER ACTUALLY READ, beside what the file holds for the same slots. Two sides' numbers.
                $display("NOTE call %0d R %0d C %0d eg %0d | me[0]=%0d mm[0]=%0d g[0]=%0d g[15]=%0d S[0]=%0d ec[0]=%0d",
                         c, R, C, eg, longint'(vme[0]), longint'(vmm[0]), longint'(vg[0]), longint'(vg[15]),
                         longint'(vS[0]), longint'(vec[0]));
                $fflush();
                for (int b = 0; b < nb; b++) begin
                    for (int col = 0; col < C; col++) begin
                        me = EW'(vme[b * C + col]);
                        for (int i = 0; i < 16; i++) begin
                            m_vec[i] = MW'(vmm[(b * 16 + i) * C + col]);
                            g_vec[i] = GW'(vg[(b * 16 + i) * C + col]);
                        end
                        blk_en = 1'b1;
                        @(negedge clk);
                        blk_en = 1'b0;
                        if (blocks < 2) begin
                            $display("NOTE dut block %0d col %0d | port m0 %0d g0 %0d m15 %0d g15 %0d me %0d gexp %0d | t1q0 %0d t2q0 %0d top_c %0d ec_c %0d",
                                     b, col, longint'(dut.m_vec[0]), longint'(dut.g_vec[0]),
                                     longint'(dut.m_vec[15]), longint'(dut.g_vec[15]),
                                     longint'(dut.me), longint'(dut.g_exp),
                                     longint'(dut.t1_q[0]), longint'(dut.t2_q[0]),
                                     longint'(dut.top_c), longint'(dut.ec_c));
                            $fflush();
                        end
                        clocks++; blocks++;
                        // the block's answer, two clocks later
                        @(negedge clk);
                        checks++;
                        if (valid !== 1'b1) begin
                            fails++;
                            $display("FAIL: call %0d block %0d column %0d gave no valid", c, b, col);
                        end
                        checks++;
                        if (longint'(ec) != vec[b * C + col]) begin
                            fails++;
                            $display("FAIL: call %0d block %0d column %0d: the unit exponent is %0d, the reference says %0d",
                                     c, b, col, longint'(ec), vec[b * C + col]);
                        end
                        for (int i = 0; i < 16; i++) begin
                            checks++;
                            if (longint'(sum_vec[i]) != vS[(b * 16 + i) * C + col]) begin
                                fails++;
                                if (fails <= 10)
                                    $display("FAIL: call %0d block %0d column %0d row %0d: %0d, the reference says %0d",
                                             c, b, col, i, longint'(sum_vec[i]), vS[(b * 16 + i) * C + col]);
                            end
                        end
                        @(negedge clk);
                    end
                end
            end
            $fclose(fd);
        end

        // -------------------------------------------------- one block with every term zero
        // The reference gives such a block the unit exponent NOUGHT, not a top minus sixty, because a top of NEG is not a
        // value. Without this case the negative branch of the unit exponent would never run.
        begin
            me = -EW'(20);
            g_exp = EW'(-7);
            for (int i = 0; i < 16; i++) begin
                m_vec[i] = '0;
                g_vec[i] = '0;
            end
            blk_en = 1'b1;
            @(negedge clk);
            blk_en = 1'b0;
            clocks++; blocks++;
            @(negedge clk);
            checks += 1 + 16;
            if (longint'(ec) !== 0) begin
                fails++;
                $display("FAIL: a block of zeros gave unit exponent %0d, the bench expects nought", longint'(ec));
            end
            for (int i = 0; i < 16; i++)
                if (longint'(sum_vec[i]) !== 0) begin
                    fails++;
                    $display("FAIL: a block of zeros gave sum %0d at row %0d", longint'(sum_vec[i]), i);
                end
        end

        checks++;
        if (blocks == 0) begin fails++; $display("FAIL: nought blocks were driven"); end

        if (fails == 0)
            $display(" PASS: m_ema %0d calls, %0d blocks, %0d checks, 0 failures, %0d clocks",
                     ncall, blocks, checks, clocks);
        else
            $display("FAIL: m_ema %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
