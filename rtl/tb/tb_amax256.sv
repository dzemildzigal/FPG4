`timescale 1ns/1ps

// tb_amax256: the maximum of a whole 16 by 16 tile, which is what sets a tile's scale.
//
// THE JOIN THIS PROVES. `amax16p` was benched at sixteen values in one group and four units. The tile needs 256 values
// and sixteen units, and this bench runs exactly that: sixteen groups of sixteen, `start` on the first, `in_last` on
// the sixteenth. So a unit count, a fold depth or a `start` that clears one clock late cannot hide here.
//
// THE FOUR CHECKS.
//
//   1  the answer equals Python's `abs(tile).max()` for every tile, including twenty real weight tiles at the store's
//      own point, a negative spike of the same size as a positive one, a tile of zeros, and a magnitude at the top of
//      the 48 bit port
//   2  `done` arrives exactly 256/16 + 3 = 19 clocks after the first group, which is the documented latency, and no
//      sooner
//   3  `done` is a one clock strobe and not a level, so a caller that waits for it cannot count a second block twice
//   4  tiles run back to back with the next `start` on the clock after `done`, so the running maximum is proved to
//      clear; a `start` that did nothing would answer with the largest value of every earlier tile

module tb_amax256
  import fpg4_pkg::*;
  ();

    localparam int UNITS = 16;
    localparam int NTG   = 16;          // groups per tile
    localparam int LAT   = NTG + 3;     // the documented latency: groups plus the three stage tail
    localparam int NT_MAX = 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0, in_valid = 1'b0, in_last = 1'b0;
    logic signed [ACC_W-1:0] v[UNITS];
    logic [ACC_W-1:0] mag;
    logic done;

    amax16p #(.UNITS(UNITS)) dut (
        .clk(clk), .clr(clr), .start(start), .in_valid(in_valid), .in_last(in_last),
        .v(v), .mag(mag), .done(done));

    int ntiles = 0;
    longint vexp[NT_MAX];
    longint vval[NT_MAX][NTG][UNITS];

    function automatic void load();
        int fd, k;
        fd = $fopen("tb/vec_amax256.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_amax256.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", ntiles);
        if (ntiles > NT_MAX) begin
            $display("FAIL: %0d tiles but the bench holds %0d", ntiles, NT_MAX);
            $fatal;
        end
        for (int t = 0; t < ntiles; t++) begin
            k = $fscanf(fd, "%d\n", vexp[t]);
            for (int g = 0; g < NTG; g++)
                for (int u = 0; u < UNITS; u++)
                    k = $fscanf(fd, "%d", vval[t][g][u]);
        end
        $fclose(fd);
    endfunction

    int checks = 0, fails = 0, clocks = 0;

    initial begin
        load();
        if (ntiles == 0) begin
            $display("FAIL: no tiles were loaded");
            $finish;
        end
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int t = 0; t < ntiles; t++) begin
            // sixteen groups, one per clock, back to back with the previous tile
            for (int g = 0; g < NTG; g++) begin
                start    = (g == 0) ? 1'b1 : 1'b0;
                in_valid = 1'b1;
                in_last  = (g == NTG - 1) ? 1'b1 : 1'b0;
                for (int u = 0; u < UNITS; u++) v[u] = ACC_W'(vval[t][g][u]);
                @(negedge clk);
                clocks++;
            end
            start = 1'b0; in_valid = 1'b0; in_last = 1'b0;

            // wait for done, and count the clocks from the first group of this tile
            begin
                int waited;
                waited = 0;
                while (done !== 1'b1 && waited < 40) begin
                    @(negedge clk);
                    waited++;
                end
                checks += 2;
                if (done !== 1'b1) begin
                    fails++;
                    $display("FAIL: tile %0d never gave done", t);
                end
                if (waited + NTG !== LAT) begin
                    fails++;
                    $display("FAIL: tile %0d answered in %0d clocks, the latency is %0d", t, waited + NTG, LAT);
                end
                checks++;
                if (longint'(mag) !== vexp[t]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: tile %0d magnitude got %0d want %0d", t, longint'(mag), vexp[t]);
                end
                // done must be a one clock strobe
                @(negedge clk);
                checks++;
                if (done !== 1'b0) begin
                    fails++;
                    $display("FAIL: tile %0d left done high for more than one clock", t);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: amax256 %0d tiles of 256 values, %0d checks, 0 failures, %0d clocks of input, latency %0d",
                     ntiles, checks, clocks, LAT);
        else
            $display("FAIL: amax256 %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
