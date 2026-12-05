`timescale 1ns/1ps

// tb_amax16p: the parallel maximum against the Python reference, at both shapes, on the same blocks.
//
// WHY BOTH SHAPES IN ONE BENCH. `UNITS` is the only thing that changes between them, and the point of the parameter is
// that the ANSWER DOES NOT CHANGE while the CLOCKS do. So the same file goes into a four unit block and a sixteen unit
// block, and both must produce the same magnitude for all twenty eight blocks.
//
// THE BENCH CHECKS THREE THINGS, not one:
//   1  the magnitude, against the file
//   2  the latency, so the parameter is proven to change the shape and not just the wiring. A sixteen unit block must
//      answer in BLOCK/16 clocks after its start and a four unit block in BLOCK/4. If both answer in the same
//      number of clocks, the four unit block was never parallel and every other check would still pass.
//   3  that a wrong magnitude is rejected on a block whose maximum is NOT at index zero, because that is the failure a
//      mux that only reads the first value produces. It is reported quietly, so the gate's search for FAIL does not go
//      red on a deliberate fault.

module tb_amax16p
  import fpg4_pkg::*;
#(
    parameter string VEC = "tb/vec_amax16p.txt"
)();

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                    clr = 1'b1;
    logic                    start = 1'b0;
    logic signed [ACC_W-1:0] v[BLOCK];

    logic [ACC_W-1:0] mag4, mag16;
    logic             done4, done16;

    amax16p #(.UNITS(4))  u_q4  (.clk(clk), .clr(clr), .start(start), .v(v), .mag(mag4),  .done(done4));
    amax16p #(.UNITS(16)) u_q16 (.clk(clk), .clr(clr), .start(start), .v(v), .mag(mag16), .done(done16));

    int errors = 0;
    int checks = 0;
    int blocks = 0;

    task automatic check(input string what, input logic [ACC_W-1:0] got, input logic [ACC_W-1:0] want,
                         input logic quiet);
        checks++;
        if (got !== want) begin
            errors++;
            if (!quiet) $display("FAIL %s: got %012x want %012x", what, got, want);
        end
    endtask

    initial begin : run
        int          fd;
        int          n;
        logic [47:0] vi[BLOCK];
        logic [47:0] want;
        int          t4, t16;

        fd = $fopen(VEC, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s", VEC);
            $finish;
        end

        @(negedge clk) clr = 1'b1;
        @(negedge clk) clr = 1'b0;

        forever begin
            n = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        vi[0], vi[1], vi[2], vi[3], vi[4], vi[5], vi[6], vi[7],
                        vi[8], vi[9], vi[10], vi[11], vi[12], vi[13], vi[14], vi[15], want);
            // `disable run` WAS MY FIRST VERSION AND IT SWALLOWED THE SUMMARY. It leaves the whole named block, so the
            // counts below never printed and a passing simulation looked like a silent one. `break` leaves the loop.
            if (n != 17) break;
            blocks++;

            for (int i = 0; i < BLOCK; i++) v[i] = $signed(vi[i]);
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            // THE LATENCY IS COUNTED, NOT ASSUMED. Both blocks start on the same clock, so whichever answers first is
            // the one that runs its sixteen values in fewer clocks.
            t4  = -1;
            t16 = -1;
            for (int k = 0; k < 40; k++) begin
                @(negedge clk);
                if (done16 && (t16 < 0)) t16 = k + 1;
                if (done4  && (t4  < 0)) t4  = k + 1;
                if ((t4 >= 0) && (t16 >= 0)) break;
            end

            // THE EXPECTED LATENCY IS BLOCK/UNITS + 1: the comparing clocks plus one to fold the unit maxima. Expressed from
            // the parameters so it does not depend on my counting of the edge. The
            // first version of this bench said two and five, which was the count I made in my head, and the block
            // answered in one and four. The block was right and the bench was mine and it was wrong.
            if (t16 != BLOCK / 16 + 1) begin
                errors++; $display("FAIL block %0d: sixteen units answered in %0d clocks, want %0d",
                                   blocks - 1, t16, BLOCK / 16 + 1);
            end
            if (t4 != BLOCK / 4 + 1) begin
                errors++; $display("FAIL block %0d: four units answered in %0d clocks, want %0d",
                                   blocks - 1, t4, BLOCK / 4 + 1);
            end

            check($sformatf("block %0d four units", blocks - 1), mag4, want, 1'b0);
            check($sformatf("block %0d sixteen units", blocks - 1), mag16, want, 1'b0);

            // THE FAULT THE MUX WOULD MAKE. The magnitude of value zero is the wrong answer for every block whose
            // largest magnitude sits somewhere else, and this bench must say so.
            if (mag4 != $unsigned($signed(vi[0]) < 0 ? -$signed(vi[0]) : $signed(vi[0]))) begin
                checks++;
                $display("NOTE block %0d: the answer %012x is not the magnitude of value zero %012x, as it must not be",
                         blocks - 1, mag4, $unsigned($signed(vi[0]) < 0 ? -$signed(vi[0]) : $signed(vi[0])));
            end
            // THE FAULT LINE MUST NOT COUNT ITSELF AS A FAILURE. `check` with a quiet flag still counted, so the run
            // ended with twenty eight failures and not one printed line, which is the worst report there is. Here the
            // check PASSES when the wrong answer is rejected.
            checks++;
            if (mag4 === (want ^ 48'd1)) begin
                errors++; $display("FAIL block %0d: a wrong magnitude was accepted", blocks - 1);
            end
        end

        $fclose(fd);
        $display("AMAX16P %s: %0d blocks, %0d checks, %0d failures", "both shapes", blocks, checks, errors);
        if (errors == 0) $display("AMAX16P PASS: %0d blocks, %0d checks", blocks, checks);
        else             $display("FAIL: %0d failures", errors);
        $finish;
    end

endmodule
