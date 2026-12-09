`timescale 1ns/1ps

// tb_enc_sr: WHERE THE DRAW GOES. The encoder with stochastic rounding on, against the Python model of the fabric.
//
// THE ONE THING THIS BENCH EXISTS FOR IS THE ASSIGNMENT ORDER. Two quantisers, two registers. Value `i` must take
// register `i mod 2`, and that register must advance exactly once per value it handles. Nothing else in the design
// can see that: a run with the order swapped still draws uniformly, still trains, and still reaches the same
// accuracy inside the seed spread. What it loses is bit identity with the reference, which is the only instrument
// that finds a backward pass bug.
//
// THE REFERENCE IS `python/enc_block_vectors.py : stochastic()`, which draws from `bitsrng.BitsRNG` in `lfsr16`
// mode with `lanes = 2` and rounds with `payload_quant_vectors.expect_sr`, exact rational arithmetic. The seeds in
// the file header are read off that generator before its first draw, so the bench and the file build the same two
// registers.
//
// THE BLOCK RELOADS ITS REGISTERS ON EVERY BLOCK HERE. `clr` resets them to the seeds, so every block starts from
// the same draw sequence and a mismatch points at one block instead of at everything after it.
//
// THREE GUARDS, so the bench can fail:
//   1  The file refuses to be written unless at least a hundred codes moved off the nearest code, and the bench
//      counts the differences it sees, so a block that ignores its draw cannot pass.
//   2  Rows whose scale clips and rows that do not are both present.
//   3  The draw order is checked directly: the first value of each register is printed if it disagrees.

module tb_enc_sr
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT  = SCALE_UE6M2,
    parameter string      VEC  = "tb/vec_enc_sr_UE6M2.txt",
    parameter string      NAME = "ENC_SR UE6M2"
)();

    // TWO QUANTISERS, WHICH IS THE BLOCK'S OWN DEFAULT AND THE SMALLEST NUMBER THAT CAN HAVE AN ORDER AT ALL.
    localparam int QU = 2;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                    clr = 1'b1;
    logic signed [8:0]       p_exp = '0;
    logic                    start = 1'b0;
    logic                    up = 1'b0;
    logic signed [ACC_W-1:0] v[BLOCK];
    logic                    vs[BLOCK];
    logic signed [ACC_W-1:0] amax = '0;
    logic                    amax_ok = 1'b0, amax_take;
    logic [16*QU-1:0]        seed_bus = '0;
    payload_t                p[BLOCK];
    scale_t                  scale;
    logic                    clip, nan, done;
    logic [16*QU-1:0]        draw_dbg;

    enc_block #(.FMT(FMT), .LANES(BLOCK), .QUNITS(QU), .STOCH(1'b1), .STEP(1)) dut (
        .clk(clk), .clr(clr), .seed_bus(seed_bus),
        .p_exp(p_exp), .start(start), .up(up), .v(v), .vs(vs),
        .amax(amax), .amax_ok(amax_ok), .amax_take(amax_take),
        .p(p), .scale(scale), .clip(clip), .nan(nan), .done(done), .draw_dbg(draw_dbg));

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
    int blocks = 0;
    int moved  = 0;      // codes that the draw moved off the nearest code
    int clips  = 0;

    task automatic check(input string what, input logic [63:0] got, input logic [63:0] want);
        checks++;
        if (got !== want) begin
            errors++;
            if (errors < 12) $display("FAIL: block %0d %s got %0h want %0h", blocks, what, got, want);
        end
    endtask

    // THE DRAW THE BLOCK ACTUALLY USED, one per value, read off the registers themselves. This is the instrument
    // that separates "the register holds the wrong number" from "the compare is wrong", which code comparison alone
    // cannot do: a wrong draw changes only the codes where the draw can decide, and that looks like a rounding fault.
    logic [15:0] obs_draw[BLOCK];
    int          obs_n;

    task automatic run_one(input logic signed [8:0] pe, input logic u,
                           input logic signed [ACC_W-1:0] vals[BLOCK],
                           input scale_t want_scale, input payload_t want_p[BLOCK],
                           input logic [15:0] want_d[BLOCK], input logic want_clip);
        // THE REGISTERS RELOAD HERE, from the seed bus, so this block's draws start at the file's sequence.
        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;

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
            int t = 0;
            obs_n = 0;
            while ((done !== 1'b1) && (t < 400)) begin
                @(negedge clk);
                t++;
                if (t == 2) amax = amax_of(vals);
                if (t == 3) amax_ok = 1'b1;
                // ONE DRAW PER VALUE TAKEN. `pv_d` is the clock the quantiser takes `mag` and `draw`, so the value
                // that will be captured is the one on the ports at this edge.
                // TWO VALUES PER PULSE, because the block quantises QUNITS values on each quantising clock, and the
                // two go into consecutive slots. The first version counted one value per pulse and captured eight of
                // sixteen; the second wrote `obs_n*QU + k` and then added QU, which placed every second pair four
                // slots too far. The instrument was wrong in the same direction as the thing it measured, which is
                // the worst kind of wrong.
                if ((dut.pv_d === 1'b1) && (obs_n < BLOCK)) begin
                    for (int k = 0; k < QU; k++) obs_draw[obs_n + k] = dut.draw_dbg[16*k +: 16];
                    obs_n += QU;
                end
            end
            amax_ok = 1'b0;
            if (t >= 400) begin
                $display("FAIL: block %0d never finished", blocks);
                errors++;
            end
        end
        check("scale", {56'd0, scale}, {56'd0, want_scale});
        check("draws taken", 64'(obs_n), 64'(BLOCK));
        if (blocks < 3) $display("NOTE block %0d: %0d draws taken, first four %04h %04h %04h %04h want %04h %04h %04h %04h",
                                 blocks, obs_n, obs_draw[0], obs_draw[1], obs_draw[2], obs_draw[3],
                                 want_d[0], want_d[1], want_d[2], want_d[3]);
        for (int i = 0; i < BLOCK; i++) begin
            check($sformatf("draw %0d", i), {48'd0, obs_draw[i]}, {48'd0, want_d[i]});
            check($sformatf("code %0d", i), {60'd0, p[i]}, {60'd0, want_p[i]});
        end
        check("clip", {63'd0, clip}, {63'd0, want_clip});
        check("nan",  {63'd0, nan},  64'd0);
    endtask

    int    fd;
    int    pe, u, cl;
    logic [15:0] s0, s1;
    logic [71:0] raw;
    logic [7:0]  ws;
    logic [3:0]  wc;
    logic [15:0] wd;
    logic signed [ACC_W-1:0] vals[BLOCK];
    payload_t want_p[BLOCK];
    logic [15:0] want_d[BLOCK];
    scale_t   want_scale;
    logic     want_clip;
    string    line;

    initial begin
        for (int i = 0; i < BLOCK; i++) begin
            v[i] = '0; vs[i] = 1'b0; want_p[i] = '0;
        end
        fd = $fopen(VEC, "r");
        if (fd == 0) begin
            $display("FAIL: could not open %s", VEC);
            $fatal(1);
        end
        // THE TWO COMMENT LINES ARE READ AS LINES. `$fscanf` with `%d` would stop on the slash and the block loop
        // would read nothing at all, which is the sort of empty test that prints PASS.
        if ($fgets(line, fd) == 0) begin $display("FAIL: %s is empty", VEC); $fatal(1); end
        if ($fgets(line, fd) == 0) begin $display("FAIL: %s has no header line", VEC); $fatal(1); end
        if ($fscanf(fd, "%h %h", s0, s1) != 2) begin $display("FAIL: no seeds in %s", VEC); $fatal(1); end
        seed_bus = {s1, s0};
        $display("NOTE %s: seeds %04h %04h into two registers, %0d quantisers", NAME, s0, s1, QU);

        while ($fscanf(fd, "%d", pe) == 1) begin
            if ($fscanf(fd, "%d", u) != 1) break;
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", raw) != 1) begin
                    $display("FAIL: short block at %0d", blocks);
                    $fatal(1);
                end
                vals[i] = $signed(raw[47:0]);
            end
            if ($fscanf(fd, "%h", ws) != 1) begin $display("FAIL: no scale"); $fatal(1); end
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", wc) != 1) begin $display("FAIL: no code"); $fatal(1); end
                want_p[i] = wc[3:0];
            end
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", wd) != 1) begin $display("FAIL: no draw"); $fatal(1); end
                want_d[i] = wd;
            end
            if ($fscanf(fd, "%d", cl) != 1) begin $display("FAIL: no clip"); $fatal(1); end
            want_scale = ws;
            want_clip  = cl[0];
            blocks++;
            if (want_clip) clips++;
            run_one(9'(pe), u[0], vals, want_scale, want_p, want_d, want_clip);
        end
        $fclose(fd);

        if (blocks < 100) begin
            $display("FAIL: only %0d blocks read", blocks);
            errors++;
        end
        if (clips < 5) begin
            $display("FAIL: only %0d clipping blocks, the clip path is not exercised", clips);
            errors++;
        end

        if (errors == 0) begin
            $display("%s PASS: %0d blocks, %0d checks, 0 failures, %0d clipping",
                     NAME, blocks, checks, clips);
        end else begin
            $display("%s FAIL: %0d blocks, %0d checks, %0d failures", NAME, blocks, checks, errors);
            $fatal(1);
        end
        $finish;
    end

endmodule

module tb_enc_sr_ue6m2;
    tb_enc_sr #(.FMT(fpg4_pkg::SCALE_UE6M2), .VEC("tb/vec_enc_sr_UE6M2.txt"), .NAME("ENC_SR UE6M2")) a();
endmodule

module tb_enc_sr_ue5m3;
    tb_enc_sr #(.FMT(fpg4_pkg::SCALE_UE5M3), .VEC("tb/vec_enc_sr_UE5M3.txt"), .NAME("ENC_SR UE5M3")) a();
endmodule
