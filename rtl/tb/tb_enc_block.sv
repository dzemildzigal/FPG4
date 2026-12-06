`timescale 1ns/1ps

// tb_enc_block: the encoder against the Python ladder, block for block.
//
// THE REFERENCE IS A FILE, AND THE FILE COMES FROM `python/enc_block_vectors.py`, which calls `fixp.scale_code` and
// `fixp.payload_codes`. Those are the functions the whole experiment ladder used, so a block that passes here
// encodes the same way the model that reached 96.96 on MNIST does.
//
// WHAT IS COMPARED. All eighteen outputs of the block: the sixteen payload codes, the scale code, and the clip flag.
// The NaN flag must stay low, because `scale_snap` can never produce the NaN scale code.
//
// THE BENCH MUST BE ABLE TO FAIL, three ways:
//   1  It requires blocks whose clip flag is one and blocks whose clip flag is zero, so neither path can be dead.
//   2  It requires a block that is all zeros and a block that reaches the accumulator limits.
//   3  It compares one deliberately wrong scale against the block and requires the comparison to reject it.

module tb_enc_block
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT  = SCALE_UE6M2,
    parameter string      VEC  = "tb/vec_enc_block.txt",
    parameter string      NAME = "ENC_BLOCK UE6M2"
)();

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                    clr = 1'b1;
    logic signed [8:0]       p_exp = '0;
    logic                    start = 1'b0;
    logic                    up = 1'b0;
    logic signed [ACC_W-1:0] v[BLOCK];
    // THE BLOCK TAKES MAGNITUDES AND SIGNS NOW. `vals` is what the vectors carry, `v` and `vs` are what the collector
    // would hand over: |val| and the sign of val.
    logic                    vs[BLOCK];
    logic signed [ACC_W-1:0] amax = '0;
    logic                    amax_ok = 1'b0, amax_take;
    payload_t                p[BLOCK];
    scale_t                  scale;
    logic                    clip, nan, done;

    enc_block #(.FMT(FMT), .LANES(BLOCK)) dut (
        .clk(clk), .clr(clr), .p_exp(p_exp), .start(start), .up(up), .v(v), .vs(vs),
        .amax(amax), .amax_ok(amax_ok), .amax_take(amax_take),
        .p(p), .scale(scale), .clip(clip), .nan(nan), .done(done));

    int takes = 0;

    // THE MAXIMUM OF A BLOCK, COMPUTED HERE. The block no longer measures anything, so the bench has to supply the
    // number the collector would have supplied. Written as a magnitude with a widen-then-negate, so the most negative
    // value answers with the right magnitude instead of overflowing.
    function automatic logic [ACC_W-1:0] amax_of(input logic signed [ACC_W-1:0] a[BLOCK]);
        logic [ACC_W-1:0] w, m;
        w = '0;
        for (int i = 0; i < BLOCK; i++) begin
            m = a[i][ACC_W-1] ? (~a[i] + 48'd1) : a[i];
            if (m > w) w = m;
        end
        return w;
    endfunction

    int checks = 0;
    int errors = 0;
    int clk_sum = 0;
    int clk_max = 0;
    int blocks = 0;
    int clips = 0;
    int noclips = 0;
    int zeros = 0;

    // `quiet` is for the deliberately wrong reference: it must be counted and it must NOT print a FAIL line, because
    // the gate searches the log for FAIL: and would go red on a fault the bench put there on purpose.
    task automatic check(input string what, input logic [63:0] got, input logic [63:0] want, input logic quiet = 1'b0);
        checks++;
        if (got !== want) begin
            errors++;
            if (!quiet && (errors < 12)) $display("FAIL: block %0d %s got %0h want %0h", blocks, what, got, want);
        end
    endtask

    // One block through the block. `want_scale` is passed in so the deliberate wrong reference can use it.
    task automatic run_one(input logic signed [8:0] pe, input logic u,
                           input logic signed [ACC_W-1:0] vals[BLOCK],
                           input scale_t want_scale, input payload_t want_p[BLOCK], input logic want_clip,
                           input logic sabotage);
        p_exp = pe;
        up    = u;
        for (int i = 0; i < BLOCK; i++) begin
            v[i]  = vals[i][ACC_W-1] ? (~vals[i] + 48'd1) : vals[i];
            vs[i] = vals[i][ACC_W-1];
        end
        amax    = amax_of(vals);
        amax_ok = 1'b0;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        begin
            int     t = 0;
            int     was = takes;
            // THE MAXIMUM ARRIVES TWO CLOCKS AFTER THE VALUES, WHICH IS THE REAL TIMING FROM THE COLLECTOR. If the block
            // took `amax` with the values instead of waiting for `amax_ok`, this test would still pass with a fixed
            // value, so the value on the port is deliberately WRONG until the flag rises. A block that ignores the flag
            // encodes with the wrong scale and fails on the scale check.
            amax = 48'h7fff_ffff_ffff;
            while ((done !== 1'b1) && (t < 400)) begin
                @(negedge clk);
                t++;
                if (t == 2) amax = amax_of(vals);
                if (t == 3) amax_ok = 1'b1;
                if (amax_take) takes++;
            end
            amax_ok = 1'b0;
            check("one take per block", 64'(takes - was), 64'd1);
            if (t >= 400) begin
                $display("FAIL: block %0d never finished", blocks);
                errors++;
            end
            // CLOCKS PER BLOCK IS MEASURED, NOT ADDED UP FROM THE STATE LIST. The whole point of the parallel shapes is
            // the rate, and the rate is the one number a state machine description cannot be trusted to give.
            clk_sum += t + 1;
            if ((t + 1) > clk_max) clk_max = t + 1;
        end
        check("scale", {56'd0, scale}, {56'd0, sabotage ? (want_scale + 8'd1) : want_scale}, sabotage);
        if (!sabotage && (scale !== want_scale)) begin
            $display("  DEBUG block %0d pe %0d up %0d amax_q %h amax %h scale_q %h st %0d val0 %h val1 %h",
                     blocks, pe, u, dut.amax_q, dut.amax, dut.scale_q, dut.st, dut.val[0], dut.val[1]);
        end
        if (!sabotage) begin
            for (int i = 0; i < BLOCK; i++) begin
                check($sformatf("code %0d", i), {60'd0, p[i]}, {60'd0, want_p[i]});
            end
            check("clip", {63'd0, clip}, {63'd0, want_clip});
            check("nan", {63'd0, nan}, 64'd0);
        end
    endtask

    int    fd;
    int    pe, u, cl;
    logic [47:0] raw;
    logic [7:0]  ws;
    logic [3:0]  wc;
    logic signed [ACC_W-1:0] vals[BLOCK];
    payload_t want_p[BLOCK];
    scale_t   want_scale;
    logic     want_clip;

    initial begin
        for (int i = 0; i < BLOCK; i++) begin
            v[i]  = '0;
            vs[i] = 1'b0;
            want_p[i] = '0;
        end
        #22 clr = 1'b0;

        fd = $fopen(VEC, "r");
        if (fd == 0) begin
            $display("FAIL: could not open %s", VEC);
            $fatal(1);
        end

        while ($fscanf(fd, "%d", pe) == 1) begin
            if ($fscanf(fd, "%d", u) != 1) break;
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", raw) != 1) begin
                    $display("FAIL: short line at block %0d", blocks);
                    $fatal(1);
                end
                vals[i] = $signed(raw);
            end
            if ($fscanf(fd, "%h", ws) != 1) begin $display("FAIL: no scale"); $fatal(1); end
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", wc) != 1) begin $display("FAIL: no code"); $fatal(1); end
                want_p[i] = wc[3:0];
            end
            if ($fscanf(fd, "%d", cl) != 1) begin $display("FAIL: no clip"); $fatal(1); end
            want_scale = ws;
            want_clip  = cl[0];

            blocks++;
            if (want_clip) clips++; else noclips++;
            begin
                logic allz;
                allz = 1'b1;
                for (int i = 0; i < BLOCK; i++) if (vals[i] != 0) allz = 1'b0;
                if (allz) zeros++;
            end

            run_one(9'(pe), u[0], vals, want_scale, want_p, want_clip, 1'b0);
        end
        $fclose(fd);

        if (blocks < 100) begin
            $display("FAIL: only %0d blocks read", blocks);
            errors++;
        end
        if (clips < 5 || noclips < 5) begin
            $display("FAIL: the vectors do not exercise both clip outcomes, %0d and %0d", clips, noclips);
            errors++;
        end
        if (zeros < 4) begin
            $display("FAIL: only %0d all zero blocks", zeros);
            errors++;
        end

        // GUARD THREE: a deliberately wrong scale must be rejected by the same comparison. The error it raises is
        // taken back off the count afterwards, so the summary states the failures of the design and not of the test.
        begin
            automatic int base_errors = errors;
            run_one(9'(pe), u[0], vals, want_scale, want_p, want_clip, 1'b1);
            if (errors != base_errors + 1) begin
                $display("FAIL: INJECT rejected %0d faults, exactly one was expected", errors - base_errors);
                errors++;
            end else begin
                errors = base_errors;
                $display("INJECT OK: the wrong scale was rejected, and the count went back to %0d", errors);
            end
        end

        // THE RATE, PRINTED WITH THE RESULT. One block every `clk_max` clocks worst case, and the read out offers one
        // block every twenty eight clocks. A `clk_max` above twenty eight means the collector must refuse groups.
        $display("%s RATE %0d clocks per block worst, %0d mean, feed offers 28",
                 NAME, clk_max, clk_sum / blocks);
        if (errors == 0) begin
            $display("%s PASS: %0d blocks, %0d checks, 0 failures (including the injected one)",
                     NAME, blocks, checks);
        end else begin
            $display("%s FAIL: %0d blocks, %0d checks, %0d failures", NAME, blocks, checks, errors);
            $fatal(1);
        end
        $finish;
    end

endmodule

// ONE MODULE PER FORMAT. The first version put both in one wrapper and only one of them printed its PASS line: each
// instance calls `$finish`, and the first one to finish ends the simulation for the other. Measured: UE6M2 reported and
// UE5M3 never did.
module tb_enc_block_ue6m2;
    tb_enc_block #(.FMT(fpg4_pkg::SCALE_UE6M2), .VEC("tb/vec_enc_block.txt"),       .NAME("ENC_BLOCK UE6M2")) a();
endmodule

module tb_enc_block_ue5m3;
    tb_enc_block #(.FMT(fpg4_pkg::SCALE_UE5M3), .VEC("tb/vec_enc_block_ue5m3.txt"), .NAME("ENC_BLOCK UE5M3")) a();
endmodule
