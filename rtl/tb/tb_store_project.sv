`timescale 1ns/1ps

// tb_store_project: the store moved by the step and put back on the grid, against the SHIPPED step's own calls.
//
// Three calls, 128 images: 784x64, 64x64 and 64x12. The bench drives one block of sixteen along K at a time with that
// block's old scale code and the sixteen steps, and checks three answers:
//
//   `new_code`  the payload codes the block lands on
//   `new_ws`    its new scale code
//   `err`       e = target - stored, which `inject` carries into the momentum
//
// THE DRAW IS OFF IN THIS FIXTURE. `cfg["draw"] = 0` makes the reference take the nearest payload, and `STOCH` is 0
// here for the same reason: a stochastic payload cannot be bit-identical to numpy's generator, its equivalence is
// statistical and `tb_enc_sr` and the L6d rung measure it. What this bench proves is the datapath around the draw.
//
// THE LATENCY IS MEASURED. The sequencer is longer than any block in it, so the bench waits for `done`, counts the
// clocks and prints the count on the first block. A guessed latency has cost three runs in this stretch.

module tb_store_project
  import fpg4_pkg::*;
  ();

    localparam int N     = 16;
    localparam int PW    = 7;
    localparam int WW    = 8;
    localparam int QU    = 2;
    localparam int SZ    = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic [PW-1:0] P = '0;
    logic [WW-1:0] ws = '0;
    logic [3:0] code[N];
    logic signed [63:0] dw[N];
    logic [16*QU-1:0] seed_bus = '0;

    logic [3:0] new_code[N];
    logic [WW-1:0] new_ws;
    logic signed [63:0] target[N], err[N];
    logic clip, busy, done;

    store_project #(.N(N), .PW(PW), .WW(WW), .QUNITS(QU), .STOCH(1'b0)) dut (
        .clk(clk), .clr(clr), .start(start), .P(P), .ws(ws), .code(code), .dw(dw), .seed_bus(seed_bus),
        .new_code(new_code), .new_ws(new_ws), .target(target), .err(err), .clip(clip), .busy(busy), .done(done));

    int checks = 0, fails = 0, blocks = 0, want_blocks = 0, dir_blocks = 0, clips = 0;

    longint v_ws[SZ], v_wc[SZ], v_dw[SZ], v_nws[SZ], v_nwc[SZ], v_err[SZ], v_tgt[SZ];

    initial begin
        int fd, k, ncall;

        fd = $fopen("tb/vec_store_project.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_store_project.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", ncall);
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int c = 0; c < ncall; c++) begin
            int R, C, Pp, n, nb;
            k = $fscanf(fd, "%d %d %d\n", R, C, Pp);
            n  = R * C;
            nb = R / 16;
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", v_ws[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_wc[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_dw[i]);
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", v_nws[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_nwc[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_err[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_tgt[i]);
            P = PW'(Pp);
            want_blocks += nb * C;
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    ws = WW'(v_ws[b * C + col]);
                    for (int i = 0; i < N; i++) begin
                        code[i] = 4'(v_wc[(b * 16 + i) * C + col]);
                        dw[i]   = 64'(v_dw[(b * 16 + i) * C + col]);
                    end
                    start = 1'b1;
                    @(negedge clk);
                    start = 1'b0;
                    begin
                        int w;
                        w = 0;
                        while (done !== 1'b1 && w < 400) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE store_project latency is %0d clocks", w + 1);
                    end
                    checks += 2;
                    blocks++;
                    if (done !== 1'b1) begin fails++; $display("FAIL: store_project gave no done"); end
                    if (clip) clips++;
                    if (longint'(new_ws) !== v_nws[b * C + col]) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: store_project call %0d block %0d column %0d: new_ws %0d, the reference says %0d",
                                                 c, b, col, longint'(new_ws), v_nws[b * C + col]);
                    end
                    for (int i = 0; i < N; i++) begin
                        checks += 3;
                        if (longint'(new_code[i]) !== v_nwc[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: store_project call %0d [%0d][%0d]: code %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(new_code[i]), v_nwc[(b * 16 + i) * C + col]);
                        end
                        if (longint'(err[i]) !== v_err[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: store_project call %0d [%0d][%0d]: err %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(err[i]), v_err[(b * 16 + i) * C + col]);
                        end
                        // THE TARGET IS THE STEPPED STORE ITSELF, and it is what the encoder saw. A bench that only
                        // checked the codes would pass with a target that was right in its top bits and wrong below
                        // the payload grid, which is exactly the part `inject` carries.
                        checks++;
                        if (longint'(target[i]) !== v_tgt[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: store_project call %0d [%0d][%0d]: target %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(target[i]), v_tgt[(b * 16 + i) * C + col]);
                        end
                    end
                    // `done` IS ASSERTED WHILE THE SEQUENCER IS STILL IN ITS LAST STATE, so `busy` is high on that
                    // clock by construction. The check is that it has fallen on the NEXT one.
                    @(negedge clk);
                    if (busy) begin fails++; $display("FAIL: the sequencer stayed busy after done"); end
                end
            end
        end
        $fclose(fd);

        checks++;
        if (blocks != want_blocks || blocks == 0) begin
            fails++;
            $display("FAIL: %0d blocks were driven, the fixture asks for %0d", blocks, want_blocks);
        end

        if (fails == 0)
            $display(" PASS: store_project %0d calls, %0d blocks, %0d checks, 0 failures, %0d clips, %0d clocks",
                     ncall, blocks, checks, clips, blocks);
        else
            $display("FAIL: store_project %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
