`timescale 1ns/1ps

// tb_store_step: the arithmetic of the store update, on the whole weight matrix of every layer.
//
// WHAT THE VECTORS ARE. Three real cases, one per layer of the shipped store, each a whole weight matrix: the decoded
// store at its point, the step the reference's own `store_project` was given, the target it computed, the store it
// re-encoded, and the error `target - new store` it reported. Fifty five thousand values of real arithmetic. Plus
// twenty synthetic shifts at both signs, at the rounding ties, at a zero value and at the top of the container,
// against `fixp_train.shift_rn` itself.
//
// THE FOUR CHECKS PER VALUE.
//
//   1  `target` equals the reference's, at full 48 bit width
//   2  `err` equals the reference's, which is the number the injection carries
//   3  neither subtract saturated and the shift did not clamp, on a real case
//   4  `elements` counts every value offered, and the synthetic case at the top of the container DOES report a clamp,
//      so the flag is proved to be able to fire rather than always low
//
// THE LAST ONE MATTERS. A saturation flag that never rises in a bench proves nothing. So the synthetic shifts include
// a left shift that must saturate, and the bench asserts that it does.

module tb_store_step
  import fpg4_pkg::*;
  ();

    localparam int NCASE_MAX = 32;
    localparam int NSIZE_MAX = 50176;
    localparam int NONE      = 1;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0, want_err = 1'b0;
    logic signed [ACC_W-1:0] stored = '0, step_v = '0, stored_new = '0;
    logic signed [8:0] sh = '0;
    logic signed [ACC_W-1:0] target, err;
    logic valid, clamped, sat_target, sat_err;
    logic [31:0] saturations, elements;

    store_step dut (
        .clk(clk), .clr(clr), .start(start),
        .stored(stored), .step_v(step_v), .sh(sh), .stored_new(stored_new), .want_err(want_err),
        .target(target), .err(err), .valid(valid),
        .clamped(clamped), .sat_target(sat_target), .sat_err(sat_err),
        .saturations(saturations), .elements(elements));

    // ------------------------------------------------------------------ the vectors
    int ncase = 0;
    int vsh[NCASE_MAX], vsize[NCASE_MAX], vkind[NCASE_MAX];
    longint vstored[NCASE_MAX][NSIZE_MAX];
    longint vstep[NCASE_MAX][NSIZE_MAX];
    longint vwant[NCASE_MAX][NSIZE_MAX];
    longint vsnew[NCASE_MAX][NSIZE_MAX];
    longint verr[NCASE_MAX][NSIZE_MAX];

    function automatic void load();
        int fd, k;
        fd = $fopen("tb/vec_store_step.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_store_step.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", ncase);
        if (ncase > NCASE_MAX) begin
            $display("FAIL: %0d cases but the bench holds %0d", ncase, NCASE_MAX);
            $fatal;
        end
        for (int c = 0; c < ncase; c++) begin
            k = $fscanf(fd, "%d %d %d\n", vsh[c], vsize[c], vkind[c]);
            if (vsize[c] > NSIZE_MAX) begin
                $display("FAIL: case %0d holds %0d values but the bench holds %0d", c, vsize[c], NSIZE_MAX);
                $fatal;
            end
            for (int i = 0; i < vsize[c]; i++) k = $fscanf(fd, "%d", vstored[c][i]);
            for (int i = 0; i < vsize[c]; i++) k = $fscanf(fd, "%d", vstep[c][i]);
            for (int i = 0; i < vsize[c]; i++) k = $fscanf(fd, "%d", vwant[c][i]);
            for (int i = 0; i < vsize[c]; i++) k = $fscanf(fd, "%d", vsnew[c][i]);
            for (int i = 0; i < vsize[c]; i++) k = $fscanf(fd, "%d", verr[c][i]);
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0;
    int nseen = 0;

    initial begin
        load();
        if (ncase == 0) begin
            $display("FAIL: no cases were loaded");
            $finish;
        end
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        nseen = 0;
        for (int c = 0; c < ncase; c++) begin
            int nclamp;
            nclamp = 0;
            for (int i = 0; i < vsize[c]; i++) begin
                stored     = ACC_W'(vstored[c][i]);
                step_v     = ACC_W'(vstep[c][i]);
                stored_new = ACC_W'(vsnew[c][i]);
                sh         = 9'(vsh[c]);
                want_err   = 1'b1;
                // THE BENCH SAMPLES ON THE SECOND FALLING EDGE AFTER IT OFFERS `start`, and the trace that proved it
                // printed `valid` false one clock later and true here. The block is two clocks deep: one to shift the
                // step, one to subtract.
                start      = 1'b1;
                @(negedge clk);
                start      = 1'b0;
                @(negedge clk);
                clocks += 2;
                checks++;
                if (valid !== 1'b1) begin fails++; $display("FAIL: case %0d value %0d gave no valid", c, i); end
                if (clamped) nclamp++;
                // A CASE THAT MUST REPORT A CLAMP, and it must report it here rather than be excused by it
                if (vkind[c] == 2) begin
                    checks++;
                    if (clamped !== 1'b1) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: case %0d value %0d must report a clamp and did not", c, i);
                    end
                end else begin
                    checks++;
                    if (clamped !== 1'b0) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: case %0d value %0d clamped, and its shift fits", c, i);
                    end
                end
                checks++;
                if (longint'(target) !== vwant[c][i]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: case %0d value %0d target got %0d want %0d", c, i, longint'(target), vwant[c][i]);
                end
                checks++;
                if (longint'(err) !== verr[c][i]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: case %0d value %0d err got %0d want %0d", c, i, longint'(err), verr[c][i]);
                end
                checks++;
                if (sat_target || sat_err) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: case %0d value %0d saturated", c, i);
                end
            end
            // THE COUNT IS CHECKED AGAINST THE BENCH'S OWN TOTAL, because a bench may not drive a port of the block it
            // is testing: assigning `elements` here made xelab refuse the design with two concurrent drivers.
            nseen += vsize[c];
            checks++;
            if (elements != 32'(nseen)) begin
                fails++;
                $display("FAIL: case %0d counted %0d elements, want %0d", c, elements, nseen);
            end
            if (vkind[c] == 0) begin
                // a real case must never clamp
                checks++;
                if (nclamp != 0) begin fails++; $display("FAIL: case %0d clamped %0d times, a real case cannot", c, nclamp); end
            end
            @(negedge clk);
        end

        if (fails == 0)
            $display(" PASS: store_step %0d cases, %0d checks, 0 failures, %0d clocks, %0d saturations reported",
                     ncase, checks, clocks, saturations);
        else
            $display("FAIL: store_step %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
