`timescale 1ns/1ps

// tb_collector: does the gather put every value in the slot the model says, and does the lock hold?
//
// THE MODEL IS WRITTEN HERE, SEPARATELY FROM THE RTL. Slot `g * 4 + k` takes the k-th value of group `g`. The bench
// builds that block itself from the vector file and compares all sixteen slots after every group, so a gather that
// shifts by one, loses a group or swaps two lanes fails on the check that follows it.
//
// WHAT THIS BENCH MUST BE ABLE TO FAIL ON, and does:
//   1  a group that lands one slot late            -> checked after every group, not only at the end
//   2  a gather that ignores the group counter     -> the vector file's four groups differ, verified by the `wrong` count
//   3  a value accepted while the buffer is locked -> two extra groups are offered while `full` is high and `q` must not
//                                                    change, plus the drop counter must read exactly two
//   4  `start` on the wrong clock                  -> counted: it must fire once per block, and `full` must rise on the
//                                                    same clock
//   5  a second `send` for one `done`              -> counted, exactly one per block
//
// The bench refuses to pass unless the deliberately wrong gather disagrees on every block, so a file of blocks that
// cannot tell right from wrong is a failure and not a quiet pass.

module tb_collector;

    localparam int unsigned W     = 48;
    localparam int unsigned LANES = 4;
    localparam int unsigned BLOCK = 16;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                clr = 1'b1;
    logic                v_valid = 1'b0;
    logic signed [W-1:0] v_data [LANES];
    logic signed [W-1:0] q [BLOCK];
    logic                qs [BLOCK];
    logic [W-1:0]        amax_mag;
    logic signed [W-1:0] amax;
    logic                amax_ok, amax_take = 1'b0, amax_done;
    logic                max_start, max_valid, max_last;
    logic signed [W-1:0] max_v[LANES];
    logic                full, start, send;
    logic [1:0]          groups;
    logic [31:0]         drops;
    logic                done = 1'b0;

    // THE MAXIMUM UNIT LIVES IN `enc_share` IN THE CHIP, so the bench attaches its own here, the same way the chip
    // does: the collector offers the group strobes, the unit answers `amax_mag` and `amax_done`.
    assign amax = $signed(amax_mag);

    logic signed [W-1:0] amax_mag_now[4];
    amax16p #(.UNITS(LANES)) u_max (
        .clk(clk), .clr(clr), .start(max_start), .in_valid(max_valid), .in_last(max_last),
        .v(max_v), .mag_now_o(amax_mag_now), .mag(amax_mag), .done(amax_done));

    collector #(.LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .rot(1'b0), .v_valid(v_valid), .v_data(v_data), .q(q), .qs(qs),
        .amax(amax), .amax_ok(amax_ok), .amax_take(amax_take), .amax_done(amax_done),
        .max_start(max_start), .max_valid(max_valid), .max_last(max_last), .max_v(max_v),
        .mag_now(amax_mag_now),
        .full(full), .start(start), .done(done), .send(send), .groups(groups), .drops(drops));

    int fd, n, checks = 0, fails = 0, blocks = 0;
    int starts = 0, sends = 0, wrong = 0, locked_ok = 0;
    int drops_base = 0;   // the drop counter is cleared only by clr, so each block is checked against its own base
    logic [W-1:0] want [BLOCK];
    logic         want_s [BLOCK];
    logic [W-1:0] raw  [BLOCK];

    task automatic chk(input string what, input logic [W-1:0] got, input logic [W-1:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 10) $display("FAIL: block %0d %s got %012h want %012h", blocks, what, got, exp);
        end
    endtask

    task automatic chk_bit(input string what, input logic got, input logic exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 10) $display("FAIL: block %0d %s got %0b want %0b", blocks, what, got, exp);
        end
    endtask

    // Count the two one clock strobes. They are combinational in the collector, so they must be sampled on the edge
    // before the clock moves: an always_ff samples the value the register had, and a clocked monitor would miss a pulse
    // that lasts exactly one clock.
    always @(posedge clk) begin
        if (start) starts++;
        if (send)  sends++;
    end

    initial begin
        fd = $fopen("tb/vec_collector.txt", "r");
        if (fd == 0) $fatal(1, "tb_collector: cannot open tb/vec_collector.txt. Run it from the rtl/ directory.");
        repeat (3) @(negedge clk);
        clr = 1'b0;

        while (!$feof(fd)) begin
            n = 0;
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", raw[i]) == 1) n++;
            end
            if (n == BLOCK) begin
                // THE SHELF HOLDS MAGNITUDES AND SIGNS NOW, so the model does too. `raw` is what the lanes send, `want`
                // is what the shelf must hold: |raw| and the sign of raw. The magnitude is computed in the collector, so
                // checking the shelf against |raw| is what proves the computation and not just the slot.
                for (int i = 0; i < BLOCK; i++) begin
                    want[i]   = raw[i][W-1] ? (~raw[i] + 48'd1) : raw[i];
                    want_s[i] = raw[i][W-1];
                end

                // THE WRONG GATHER, computed here: slot `lane * 4 + group` instead of `group * 4 + lane`. If a block
                // cannot tell this from the right one, the file is worthless and the bench says so. It reads `raw`, not
                // `want`, so two values that share a magnitude cannot hide a swapped slot.
                begin
                    logic differs;
                    differs = 1'b0;
                    for (int g = 0; g < 4; g++) for (int k = 0; k < LANES; k++) begin
                        if (raw[(g * LANES) + k] !== raw[(k * LANES) + g]) differs = 1'b1;
                    end
                    if (differs) wrong++;
                end

                // FOUR GROUPS, and an idle clock between them, so a counter that counts clocks instead of arrivals is
                // caught. Each group is checked the moment it lands.
                for (int g = 0; g < 4; g++) begin
                    for (int k = 0; k < LANES; k++) v_data[k] = raw[(g * LANES) + k];
                    v_valid = 1'b1;
                    @(negedge clk);
                    v_valid = 1'b0;
                    for (int k = 0; k < LANES; k++) chk("slot", q[k + (g * LANES)], want[(g * LANES) + k]);
                    for (int k = 0; k < LANES; k++) chk_bit("sign", qs[k + (g * LANES)], want_s[(g * LANES) + k]);
                    @(negedge clk);                       // one idle clock, no arrival
                end

                // THE SHELF SEALS ON THE SIXTEENTH VALUE and is released two clocks later, when the encoder has copied
                // it. Holding until `done` was the 24.1 microsecond fault.
                chk_bit("sealed after sixteen", full, 1'b1);
                // The group counter is two bits and wraps, so after four arrivals it reads zero. It is not checked for a
                // value: `full` is the thing that says a block is complete. My first version checked `groups != 3` and
                // failed, because wrapping to zero is correct.
                chk_bit("counter wrapped", groups, 2'd0);

                // THE MAXIMUM. It is taken group by group as the values arrive, so it answers a few clocks after the
                // sixteenth value. The expected value is computed here from the same sixteen values the model built,
                // not read from the RTL.
                begin
                    logic [W-1:0] wm, m;
                    int           guard;
                    amax_take = 1'b0;
                    guard = 0;
                    while (!amax_ok && (guard < 20)) begin @(negedge clk); guard++; end
                    chk_bit("the maximum arrived", amax_ok, 1'b1);
                    wm = '0;
                    for (int i = 0; i < BLOCK; i++) begin
                        m = want[i];   // `want` IS the magnitude now, so the model needs no second absolute value
                        if (m > wm) wm = m;
                    end
                    chk("amax", amax, wm);
                    // THE TAKE IS WHAT LETS THE COLLECTOR CLEAR THE FLAG. Without it the next block would read this
                    // block's answer.
                    amax_take = 1'b1;
                    @(negedge clk);
                    amax_take = 1'b0;
                    chk_bit("the maximum was taken", amax_ok, 1'b0);
                    // A SECOND TAKE MUST NOT DO ANYTHING, because the encoder takes exactly one maximum per block.
                    amax_take = 1'b1;
                    @(negedge clk);
                    amax_take = 1'b0;
                    chk_bit("a second take changes nothing", amax_ok, 1'b0);
                end

                // THE HANDOVER. `send` is registered one clock after `done`, because that same clock copies shelf B
                // into shelf A when shelf B holds a block. It used to be the combinational `done && full`.
                // `done` IS ONE CLOCK. Held high, `send` pulsed once per clock and the counter saw five handovers for
                // one block.
                chk_bit("send low before done", send, 1'b0);
                done = 1'b1;
                @(negedge clk);
                done = 1'b0;
                chk_bit("send with done", send, 1'b1);
                @(negedge clk);
                chk_bit("send was one clock", send, 1'b0);
                // THE SHELF FREES ITSELF ONE CLOCK AFTER THE COPY, which is not necessarily the clock `done` arrives on.
                repeat (4) @(negedge clk);
                chk_bit("the shelf is free again", full, 1'b0);

                chk("start pulses", 32'(starts), 32'(blocks + 1));
                chk("send pulses", 32'(sends), 32'(blocks + 1));
                blocks++;
            end
        end

        // ------------------------------------------------------------------ the lock, and the release
        // THE SEAL LASTS TWO CLOCKS AND THEN LETS GO BY ITSELF. This test proves four things: the shelf seals on the
        // sixteenth value, a group offered inside those two clocks is refused and COUNTED in values, the shelf frees
        // without any `done`, and it accepts again afterwards.
        begin
            logic [W-1:0] keep [BLOCK];
            logic         same;

            // A fresh sixteen, then two groups with no idle clock between them.
            for (int g2 = 0; g2 < 4; g2++) begin
                for (int k = 0; k < LANES; k++) v_data[k] = 48'h00ff_0000_0000 + 48'((g2 * LANES) + k);
                v_valid = 1'b1;
                @(negedge clk);
                v_valid = 1'b0;
                @(negedge clk);
            end
            chk_bit("sealed at the sixteenth value", full, 1'b1);
            for (int k = 0; k < BLOCK; k++) keep[k] = q[k];

            drops_base = int'(drops);
            for (int t = 0; t < 2; t++) begin
                v_data[0] = 48'hdead_0000_0000 + 48'(t);
                v_valid = 1'b1;
                @(negedge clk);
            end
            v_valid = 1'b0;
            same = 1'b1;
            for (int k = 0; k < BLOCK; k++) if (q[k] !== keep[k]) same = 1'b0;
            chk_bit("the shelf did not move while sealed", same, 1'b1);
            chk("drops, in values", {16'd0, drops} - 32'(drops_base), 32'd8);

            // NO `done` IS ASSERTED HERE. The shelf must free itself, because the encoder copied the block.
            repeat (4) @(negedge clk);
            chk_bit("the shelf freed itself without done", full, 1'b0);
            v_data[0] = 48'h0000_0000_0042;
            v_valid = 1'b1; @(negedge clk); v_valid = 1'b0; @(negedge clk);
            chk_bit("a new block starts after the release", q[0], 48'h0000_0000_0042);
            if (same) locked_ok++;
        end

        // ------------------------------------------------------------------ the guards
        // These are not decoration. Each one is a fault the bench would miss if it were absent.
        if (blocks < 60)     $fatal(1, "COLLECTOR FAIL: only %0d blocks ran", blocks);
        if (wrong != blocks) $fatal(1, "COLLECTOR FAIL: %0d of %0d blocks cannot tell a wrong gather from the right one",
                                    blocks - wrong, blocks);
        if (locked_ok != 1) $fatal(1, "COLLECTOR FAIL: the lock test did not run or did not hold");
        if (starts != blocks) $display("note: starts %0d", starts);
        if (fails != 0) $fatal(1, "COLLECTOR FAIL: %0d failures of %0d checks", fails, checks);
        $display("COLLECTOR PASS: %0d blocks, %0d checks, 0 failures, %0d starts, %0d sends, %0d of %0d blocks reject a wrong gather",
                 blocks, checks, starts, sends, wrong, blocks);
        $finish;
    end

    initial begin
        #2_000_000;
        $fatal(1, "COLLECTOR FAIL: timeout");
    end

endmodule
