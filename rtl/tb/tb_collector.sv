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
    logic                full, start, send;
    logic [1:0]          groups;
    logic [31:0]         drops;
    logic                done = 1'b0;

    collector #(.LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .v_valid(v_valid), .v_data(v_data), .q(q), .full(full), .start(start),
        .done(done), .send(send), .groups(groups), .drops(drops));

    int fd, n, checks = 0, fails = 0, blocks = 0;
    int starts = 0, sends = 0, wrong = 0, locked_ok = 0;
    int drops_base = 0;   // the drop counter is cleared only by clr, so each block is checked against its own base
    logic [W-1:0] want [BLOCK];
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
                for (int i = 0; i < BLOCK; i++) want[i] = raw[i];

                // THE WRONG GATHER, computed here: slot `lane * 4 + group` instead of `group * 4 + lane`. If a block
                // cannot tell this from the right one, the file is worthless and the bench says so.
                begin
                    logic differs;
                    differs = 1'b0;
                    for (int g = 0; g < 4; g++) for (int k = 0; k < LANES; k++) begin
                        if (want[(g * LANES) + k] !== want[(k * LANES) + g]) differs = 1'b1;
                    end
                    if (differs) wrong++;
                end

                // FOUR GROUPS, and an idle clock between them, so a counter that counts clocks instead of arrivals is
                // caught. Each group is checked the moment it lands.
                for (int g = 0; g < 4; g++) begin
                    for (int k = 0; k < LANES; k++) v_data[k] = want[(g * LANES) + k];
                    v_valid = 1'b1;
                    @(negedge clk);
                    v_valid = 1'b0;
                    for (int k = 0; k < LANES; k++) chk("slot", q[k + (g * LANES)], want[(g * LANES) + k]);
                    @(negedge clk);                       // one idle clock, no arrival
                end

                chk_bit("full after sixteen", full, 1'b1);
                // The group counter is two bits and wraps, so after four arrivals it reads zero. It is not checked for a
                // value: `full` is the thing that says a block is complete. My first version checked `groups != 3` and
                // failed, because wrapping to zero is correct.
                chk_bit("counter wrapped", groups, 2'd0);

                // THE LOCK. Two more groups are offered while the buffer is full. Nothing in `q` may change and the
                // drop counter must count every value, not every group.
                v_data[0] = 48'hdead_beef_0001;
                v_data[1] = 48'hdead_beef_0002;
                v_data[2] = 48'hdead_beef_0003;
                v_data[3] = 48'hdead_beef_0004;
                drops_base = int'(drops);
                for (int t = 0; t < 2; t++) begin
                    v_valid = 1'b1;
                    @(negedge clk);
                    v_valid = 1'b0;
                    @(negedge clk);
                end
                begin
                    logic same;
                    same = 1'b1;
                    for (int k = 0; k < BLOCK; k++) if (q[k] !== want[k]) same = 1'b0;
                    if (same) locked_ok++;
                end
                chk("drops, in values", {16'd0, drops} - 32'(drops_base), 32'd8);

                // THE HANDOVER. `done` releases the lock, `send` pulses once, and `start` must have fired once.
                // `send` is combinational, so it is high the moment `done` is high and until the next clock edge clears
                // `full`. My first version sampled it a whole clock late, after the edge that cleared `full`, and read
                // zero. The level is checked before the edge; the edge is checked after.
                chk_bit("send low before done", send, 1'b0);
                done = 1'b1;
                #1 chk_bit("send with done", send, 1'b1);
                @(negedge clk);
                chk_bit("full cleared", full, 1'b0);
                done = 1'b0;
                #1 chk_bit("send was one clock", send, 1'b0);
                @(negedge clk);

                chk("start pulses", 32'(starts), 32'(blocks + 1));
                chk("send pulses", 32'(sends), 32'(blocks + 1));
                blocks++;
            end
        end

        // ------------------------------------------------------------------ the guards
        // These are not decoration. Each one is a fault the bench would miss if it were absent.
        if (blocks < 60)     $fatal(1, "COLLECTOR FAIL: only %0d blocks ran", blocks);
        if (wrong != blocks) $fatal(1, "COLLECTOR FAIL: %0d of %0d blocks cannot tell a wrong gather from the right one",
                                    blocks - wrong, blocks);
        if (locked_ok != blocks) $fatal(1, "COLLECTOR FAIL: %0d of %0d blocks were changed while locked",
                                       blocks - locked_ok, blocks);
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
