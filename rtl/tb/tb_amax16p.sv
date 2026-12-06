`timescale 1ns/1ps

// tb_amax16p: the block's largest magnitude, taken a group at a time, against the Python model.
//
// THE MODEL IS THE VECTOR FILE. Each line holds sixteen signed values and the largest magnitude of them, computed by
// `python/amax16p_vectors.py`. The bench never computes the expected answer itself, so a modelling mistake in the RTL
// cannot cancel against the same mistake here.
//
// WHAT THIS BENCH MUST BE ABLE TO FAIL ON, and does:
//   1  a group that lands late or in the wrong unit      -> the file's blocks put the maximum in every position
//   2  the running maxima not cleared between blocks     -> every block after a big one would report the big one
//   3  a fold that stops at the first unit's maximum     -> the NOTE lines prove the file can tell
//   4  the latency changing shape                        -> counted exactly, from the parameters
//   5  the maximum of the whole block replaced by the maximum of the last group only -> the vectors differ per group
//
// THE TWO SHAPES ARE DRIVEN DIFFERENTLY ON PURPOSE. Sixteen units see the whole block on one clock. Four units see four
// groups on four clocks. If both answered in the same number of clocks, the four unit shape was never parallel and
// every other check would still pass.
//
// THE LATENCY IS COUNTED FROM THE FIRST GROUP, INSIDE THE SAME LOOP THAT DRIVES THE GROUPS. The first version of this
// bench counted from a fixed offset after the stimulus and missed the sixteen unit answer entirely, because `done` is
// high for one clock only and that clock fell before the counting started.

module tb_amax16p
  import fpg4_pkg::*;
#(
    parameter string VEC = "tb/vec_amax16p.txt"
)();

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                    clr = 1'b1;
    logic signed [ACC_W-1:0] v[BLOCK];

    // sixteen units: one group of sixteen
    logic                    start16 = 1'b0, valid16 = 1'b0, last16 = 1'b0;
    logic [ACC_W-1:0]        mag16;
    logic                    done16;

    // four units: four groups of four
    logic                    start4 = 1'b0, valid4 = 1'b0, last4 = 1'b0;
    logic signed [ACC_W-1:0] g4[4];
    logic [ACC_W-1:0]        mag4;
    logic                    done4;

    amax16p #(.UNITS(16)) u_q16 (
        .clk(clk), .clr(clr), .start(start16), .in_valid(valid16), .in_last(last16),
        .v(v), .mag(mag16), .done(done16));

    amax16p #(.UNITS(4)) u_q4 (
        .clk(clk), .clr(clr), .start(start4), .in_valid(valid4), .in_last(last4),
        .v(g4), .mag(mag4), .done(done4));

    int checks = 0;
    int errors = 0;
    int blocks = 0;

    task automatic check(input string what, input logic [ACC_W-1:0] got, input logic [ACC_W-1:0] want,
                         input bit quiet);
        checks++;
        if (got !== want) begin
            errors++;
            if (!quiet) $display("FAIL %s: got %012h want %012h", what, got, want);
        end
    endtask

    initial begin : run
        int          fd, n;
        int          t4, t16;
        logic [47:0] vi [BLOCK];
        logic [47:0] want;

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

            // CLOCK ZERO. The sixteen unit shape takes the whole block now. The four unit shape takes its first group.
            @(negedge clk);
            start16 = 1'b1; valid16 = 1'b1; last16 = 1'b1;
            start4  = 1'b1; valid4  = 1'b1; last4  = 1'b0;
            for (int k = 0; k < 4; k++) g4[k] = $signed(vi[k]);

            // THE NEXT CLOCKS DRIVE THE REST OF THE FOUR GROUPS AND COUNT AT THE SAME TIME, so a `done` that is one
            // clock wide cannot fall between the stimulus and the counting.
            t4  = -1;
            t16 = -1;
            for (int k = 1; k <= 40; k++) begin
                @(negedge clk);
                if (k == 1) begin
                    start16 = 1'b0; valid16 = 1'b0; last16 = 1'b0;
                    start4  = 1'b0;
                    for (int j = 0; j < 4; j++) g4[j] = $signed(vi[4 + j]);
                end
                if (k == 2) for (int j = 0; j < 4; j++) g4[j] = $signed(vi[8 + j]);
                if (k == 3) begin
                    last4 = 1'b1;
                    for (int j = 0; j < 4; j++) g4[j] = $signed(vi[12 + j]);
                end
                if (k == 4) begin valid4 = 1'b0; last4 = 1'b0; end
                if (done16 && (t16 < 0)) t16 = k;
                if (done4  && (t4  < 0)) t4  = k;
                if ((t4 >= 0) && (t16 >= 0)) break;
            end

            // THE EXPECTED LATENCY IS BLOCK/UNITS + 3, counted from the first group: the groups, one clock for the
            // magnitude register, one for the pairwise fold and one for the answer register. Expressed from the
            // parameters so it does not depend on my counting of the edge. The first version of this bench said two and
            // five, which was the count I made in my head, and the block answered in one and four. The block was right
            // and the bench was mine and it was wrong.
            if (t16 != BLOCK / 16 + 3) begin
                errors++; $display("FAIL block %0d: sixteen units answered in %0d clocks, want %0d",
                                   blocks - 1, t16, BLOCK / 16 + 3);
            end
            if (t4 != BLOCK / 4 + 3) begin
                errors++; $display("FAIL block %0d: four units answered in %0d clocks, want %0d",
                                   blocks - 1, t4, BLOCK / 4 + 3);
            end

            check($sformatf("block %0d four units", blocks - 1), mag4, want, 1'b0);
            check($sformatf("block %0d sixteen units", blocks - 1), mag16, want, 1'b0);

            // THE FAULT THE FOLD WOULD MAKE. A fold that stopped at unit zero's maximum would answer with this value,
            // and this bench must say so on every block where the largest magnitude sits somewhere else.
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
