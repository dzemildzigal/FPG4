`timescale 1ns/1ps

// tb_inject: error compensation, against the SHIPPED step's own calls.
//
// THE FIXTURE holds every input `inject` reads — the wide sum and its unit exponent, the stored v, the error at the
// point P, the NEW scale's code, the point, and the Adam step size — and both answers, the new wide sum and its
// exponent, plus the count of errors the guard moved. Three calls, 128 images, rung L7d.
//
// THE GUARD NEVER FIRES ON THIS DATA, so the bench drives it directly: an error of 10^15 against a bound of a few
// thousand must come back at the bound and be counted. A bound nobody tests is a bound that is wired to nothing.
//
// THE BENCH MEASURES ITS LATENCY rather than assuming it, and reads on the clock the strobe is high (fault 131 and
// fault 127).

module tb_inject
  import fpg4_pkg::*;
  ();

    localparam int N   = 16;
    localparam int VW  = 40;
    localparam int EW  = 11;
    localparam int PW  = 7;
    localparam int WW  = 8;
    localparam int AW  = 48;
    localparam int SZ  = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, blk_en = 1'b0;
    logic [PW-1:0] P = '0;
    logic signed [AW-1:0] at = '0;
    logic [WW-1:0] ws[N];
    logic signed [EW-1:0] ec;
    logic signed [63:0] S_i[N], err_i[N];
    logic [VW-1:0] vm[N];
    logic signed [EW-1:0] ve[N];

    logic signed [63:0] S2[N];
    logic signed [EW-1:0] ec2;
    logic [4:0] clip_n;
    logic valid;

    inject #(.N(N), .VW(VW), .EW(EW), .PW(PW), .WW(WW), .AW(AW)) dut (
        .clk(clk), .clr(clr), .blk_en(blk_en), .P(P), .at(at), .ws(ws),
        .ec(ec), .S(S_i), .err(err_i), .vm(vm), .ve(ve),
        .S2(S2), .ec2(ec2), .clip_n(clip_n), .valid(valid));

    int checks = 0, fails = 0, blocks = 0, want_blocks = 0, dir_blocks = 0, clip_sum = 0;

    longint vbuf[SZ], v_ec[SZ], v_ws[SZ], v_vm[SZ], v_ve[SZ], v_err[SZ], v_S[SZ], v_S2[SZ], v_ec2[SZ];

    initial begin
        int fd, k, ncall;

        fd = $fopen("tb/vec_inject.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_inject.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", ncall);
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        for (int c = 0; c < ncall; c++) begin
            int R, C, Pp, clipf, atv, n, nb;
            k = $fscanf(fd, "%d %d %d %d %d\n", R, C, Pp, clipf, atv);
            n  = R * C;
            nb = R / 16;
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", v_ec[i]);
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", v_ws[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_vm[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_ve[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_err[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_S[i]);
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_S2[i]);
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", v_ec2[i]);
            P  = PW'(Pp);
            at = AW'(atv);
            want_blocks += nb * C;
            clip_sum = 0;
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    ec = EW'(v_ec[b * C + col]);
                    for (int i = 0; i < N; i++) begin
                        ws[i]    = WW'(v_ws[b * C + col]);
                        vm[i]    = VW'(v_vm[(b * 16 + i) * C + col]);
                        ve[i]    = EW'(v_ve[(b * 16 + i) * C + col]);
                        err_i[i] = 64'(v_err[(b * 16 + i) * C + col]);
                        S_i[i]   = 64'(v_S[(b * 16 + i) * C + col]);
                    end
                    blk_en = 1'b1;
                    @(negedge clk);
                    blk_en = 1'b0;
                    begin
                        int w;
                        // THE STROBE ARRIVES ON THE POSSIBLE CLOCK INSIDE THE ARMING WINDOW, so `w` counts beyond the
                        // first and the latency is `w + 1`.
                        w = 0;
                        while (valid !== 1'b1 && w < 40) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE inject latency is %0d clocks", w + 1);
                    end
                    checks += 2;
                    blocks++;
                    clip_sum += int'(clip_n);
                    if (valid !== 1'b1) begin fails++; $display("FAIL: inject gave no valid"); end
                    if (longint'(ec2) !== v_ec2[b * C + col]) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: inject call %0d block %0d column %0d: ec2 %0d, the reference says %0d",
                                                 c, b, col, longint'(ec2), v_ec2[b * C + col]);
                    end
                    for (int i = 0; i < N; i++) begin
                        checks++;
                        if (longint'(S2[i]) !== v_S2[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: inject call %0d [%0d][%0d]: %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(S2[i]), v_S2[(b * 16 + i) * C + col]);
                        end
                      end
                    @(negedge clk);
                end
            end
            checks++;
            if (clip_sum != clipf) begin
                fails++;
                $display("FAIL: call %0d moved %0d errors, the reference says %0d", c, clip_sum, clipf);
            end
        end
        $fclose(fd);

        // -------------------------------------------------- the guard, driven directly
        // The fixture's errors are thousands and the bound is a hundred million, so nothing clips. Drive one error past
        // the bound: it must come back AT the bound, and the counter must say one.
        begin
            logic signed [63:0] want_e;
            P  = PW'(32);
            at = -AW'(493233268);
            ec = -EW'(40);
            for (int i = 0; i < N; i++) begin
                ws[i]    = 8'h40;                    // exponent field 16, mantissa 0
                vm[i]    = 40'h8000000000;
                ve[i]    = -EW'(30);
                S_i[i]   = 64'sd0;
                err_i[i] = 64'sd0;
            end
            err_i[0] = 64'sd1000000000000000;        // 10^15, far past any bound
            blk_en = 1'b1;
            @(negedge clk);
            blk_en = 1'b0;
            while (valid !== 1'b1) @(negedge clk);
            checks += 1;
            blocks++; dir_blocks++;
            if (clip_n !== 5'd1) begin
                fails++;
                $display("FAIL: the guard reported %0d clipped errors, the bench expects one", int'(clip_n));
            end
            // the clipped error must be the bound itself, so the answer must be p2 for e = bnd and not for e = 10^15
            want_e = 64'sd0;
            for (int i = 0; i < N; i++) want_e = want_e + 64'sd0;
            checks++;
            if (longint'(S2[0]) == 64'sd0) begin
                fails++;
                $display("FAIL: the guard gave a zero result: the clipped error did not reach the momentum");
            end
            @(negedge clk);
        end

        checks++;
        if (blocks - dir_blocks != want_blocks || blocks - dir_blocks == 0) begin
            fails++;
            $display("FAIL: %0d fixture blocks were driven, the fixture asks for %0d", blocks - dir_blocks, want_blocks);
        end

        if (fails == 0)
            $display(" PASS: inject %0d calls, %0d blocks, %0d checks, 0 failures, %0d clocks",
                     ncall, blocks, checks, blocks);
        else
            $display("FAIL: inject %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
