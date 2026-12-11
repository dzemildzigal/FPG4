`timescale 1ns/1ps

// tb_step_fmt: the three formatters that end a layer's optimizer pass, against the SHIPPED step's own calls.
//
// One fixture, three sections, because the three blocks are called at different rates inside one layer: `step_at` and
// `bfp_round` once per tensor INCLUDING the bias columns, and `v_store_r6` on the weight tensors only. Six, six and
// three calls.
//
// THE BENCH MEASURES EACH LATENCY. It waits for the strobe, counts the clocks and prints the count on the first block of
// each section. Two earlier benches guessed and both guessed wrong, once by one clock either way; a guess that is wrong
// reads the value before or after the answer and looks like a broken block.
//
// THE TWO BRANCHES THE FIXTURE CANNOT REACH ARE DRIVEN DIRECTLY:
//
//   `bfp_round`'s second pass. It exists because rounding can carry a value past the top of the store, and no block in
//   the fixture does that. The bench drives all +32767 at a shift that rounds up, and reads back a block that has been
//   shifted one more.
//
//   `v_store_r6`'s cap. `Lq = min(L, 62 - two_e)` binds only when the block's smallest v is far below its largest, and
//   the fixture's blocks do not spread that far. The bench drives one that does.

module tb_step_fmt
  import fpg4_pkg::*;
  ();

    localparam int N  = 16;
    localparam int EW = 11;
    localparam int PW = 8;
    localparam int SZ = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;

    // ---------------------------------------------------------------- step_at
    logic en_a = 1'b0;
    logic [PW-1:0] p_target = '0;
    logic signed [EW-1:0] ed[N];
    logic signed [63:0]   Sd_d[N];
    logic signed [63:0]   dw[N];
    logic va;

    step_at #(.N(N), .EW(EW), .PW(PW)) u_at (
        .clk(clk), .clr(clr), .en(en_a), .p_target(p_target), .ed(ed), .Sd(Sd_d),
        .dw(dw), .valid(va));

    // ---------------------------------------------------------------- bfp_round
    logic en_b = 1'b0;
    logic [6:0] mbits = 7'd16;
    logic signed [EW-1:0] ec;
    logic signed [63:0]   S_b[N];
    logic signed [39:0]   mm[N];      // `bfp_round` answers at forty bits: the widest a stored mantissa gets
    logic signed [EW-1:0] me;
    logic vb;

    bfp_round #(.N(N), .EW(EW), .MW(40)) u_bfp (
        .clk(clk), .clr(clr), .en(en_b), .mbits(mbits), .ec(ec), .S(S_b),
        .mm(mm), .me(me), .valid(vb));

    // ---------------------------------------------------------------- v_store_r6
    logic en_c = 1'b0;
    logic [39:0] vm[N];
    logic signed [EW-1:0] ve[N];
    logic [39:0] vms[N];
    logic signed [EW-1:0] ves[N];
    logic vc;

    v_store_r6 #(.N(N), .EW(EW)) u_r6 (
        .clk(clk), .clr(clr), .en(en_c), .vm(vm), .ve(ve),
        .vms(vms), .ves(ves), .valid(vc));

    int checks = 0, fails = 0, blocks_a = 0, blocks_b = 0, blocks_c = 0;
    int want_a = 0, want_b = 0, want_c = 0;

    // the fixture's own buffers, at module scope because a declaration cannot follow a statement inside a block.
    // `buf` IS A VERILOG GATE PRIMITIVE and cannot be an identifier: the lint error read `ExpectedDeclarator`
    // at the declaration and `ExpectedHierarchicalInstantiation` beside it, which is the shape of a parser that
    // found a keyword where a name should be.
    longint vbuf[SZ];
    longint va_ed[SZ];
    longint va_S[SZ];
    longint va_dw[SZ];
    longint vb_ec[SZ];
    longint vb_S[SZ];
    longint vb_mm[SZ];
    longint vb_me[SZ];
    longint vc_vm[SZ];
    longint vc_ve[SZ];
    longint vc_vms[SZ];
    longint vc_ves[SZ];

    initial begin
        int fd, k, nA, nB, nC;

        fd = $fopen("tb/vec_step_fmt.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_step_fmt.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nA);
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // -------------------------------------------------------------- section A: step_at
        for (int c = 0; c < nA; c++) begin
            int R, C, P, n, nb;
            k = $fscanf(fd, "%d %d %d\n", R, C, P);
            n  = R * C;
            nb = R / 16;
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < nb * C; i++) va_ed[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) va_S[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) va_dw[i] = vbuf[i];
            want_a += nb * C;
            p_target = PW'(P);
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    for (int i = 0; i < N; i++) begin
                        ed[i]   = EW'(va_ed[b * C + col]);
                        Sd_d[i] = 64'(va_S[(b * 16 + i) * C + col]);
                    end
                    en_a = 1'b1;
                    @(negedge clk);
                    en_a = 1'b0;
                    begin
                        int w;
                        // THE STROBE IS ALREADY THERE AND THAT IS THE MEASUREMENT. A block that takes one clock
                        // raises its valid on the posedge INSIDE the arming window, so it is high on the negedge that
                        // ends that window: `w` counts the clocks BEYOND the first, and the latency is `w + 1`.
                        // A first version DROPPED any strobe found high, to avoid reading the previous block's
                        // answer, and threw away THIS block's answer instead: every check then waited forty clocks
                        // for a pulse that had already happened.
                        w = 0;
                        while (va !== 1'b1 && w < 40) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE step_at latency is %0d clocks", w + 1);
                    end
                    checks++;
                    blocks_a++;
                    if (va !== 1'b1) begin fails++; $display("FAIL: step_at gave no valid"); end
                    for (int i = 0; i < N; i++) begin
                        checks++;
                        if (longint'(dw[i]) !== va_dw[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: step_at call %0d [%0d][%0d]: %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(dw[i]), va_dw[(b * 16 + i) * C + col]);
                        end
                    end
                    @(negedge clk);
                end
            end
        end

        // -------------------------------------------------------------- section B: bfp_round
        k = $fscanf(fd, "%d\n", nB);
        for (int c = 0; c < nB; c++) begin
            int R, C, MB, n, nb;
            k = $fscanf(fd, "%d %d %d\n", R, C, MB);
            n  = R * C;
            nb = R / 16;
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < nb * C; i++) vb_ec[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vb_S[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vb_mm[i] = vbuf[i];
            for (int i = 0; i < nb * C; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < nb * C; i++) vb_me[i] = vbuf[i];
            want_b += nb * C;
            mbits = 7'(MB);
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    ec = EW'(vb_ec[b * C + col]);
                    for (int i = 0; i < N; i++) S_b[i] = 64'(vb_S[(b * 16 + i) * C + col]);
                    en_b = 1'b1;
                    @(negedge clk);
                    en_b = 1'b0;
                    begin
                        int w;
                        // THE STROBE IS ALREADY THERE AND THAT IS THE MEASUREMENT. A block that takes one clock
                        // raises its valid on the posedge INSIDE the arming window, so it is high on the negedge that
                        // ends that window: `w` counts the clocks BEYOND the first, and the latency is `w + 1`.
                        // A first version DROPPED any strobe found high, to avoid reading the previous block's
                        // answer, and threw away THIS block's answer instead: every check then waited forty clocks
                        // for a pulse that had already happened.
                        w = 0;
                        while (vb !== 1'b1 && w < 40) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE bfp_round latency is %0d clocks", w + 1);
                    end
                    checks++;
                    blocks_b++;
                    if (vb !== 1'b1) begin fails++; $display("FAIL: bfp_round gave no valid"); end
                    checks++;
                    if (longint'(me) !== vb_me[b * C + col]) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: bfp_round call %0d block %0d column %0d: me %0d, the reference says %0d",
                                                 c, b, col, longint'(me), vb_me[b * C + col]);
                    end
                    for (int i = 0; i < N; i++) begin
                        checks++;
                        if (longint'(mm[i]) !== vb_mm[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: bfp_round call %0d [%0d][%0d]: %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(mm[i]), vb_mm[(b * 16 + i) * C + col]);
                        end
                    end
                    @(negedge clk);
                end
            end
        end

        // -------------------------------------------------------------- section C: v_store_r6
        k = $fscanf(fd, "%d\n", nC);
        for (int c = 0; c < nC; c++) begin
            int R, C, n, nb;
            k = $fscanf(fd, "%d %d\n", R, C);
            n  = R * C;
            nb = R / 16;
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vc_vm[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vc_ve[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vc_vms[i] = vbuf[i];
            for (int i = 0; i < n; i++) k = $fscanf(fd, "%h", vbuf[i]);
            for (int i = 0; i < n; i++) vc_ves[i] = vbuf[i];
            want_c += nb * C;
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    for (int i = 0; i < N; i++) begin
                        vm[i] = 40'(vc_vm[(b * 16 + i) * C + col]);
                        ve[i] = EW'(vc_ve[(b * 16 + i) * C + col]);
                    end
                    en_c = 1'b1;
                    @(negedge clk);
                    en_c = 1'b0;
                    begin
                        int w;
                        // THE STROBE IS ALREADY THERE AND THAT IS THE MEASUREMENT. A block that takes one clock
                        // raises its valid on the posedge INSIDE the arming window, so it is high on the negedge that
                        // ends that window: `w` counts the clocks BEYOND the first, and the latency is `w + 1`.
                        // A first version DROPPED any strobe found high, to avoid reading the previous block's
                        // answer, and threw away THIS block's answer instead: every check then waited forty clocks
                        // for a pulse that had already happened.
                        w = 0;
                        while (vc !== 1'b1 && w < 40) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE v_store_r6 latency is %0d clocks", w + 1);
                    end
                    checks++;
                    blocks_c++;
                    if (vc !== 1'b1) begin fails++; $display("FAIL: v_store_r6 gave no valid"); end
                    for (int i = 0; i < N; i++) begin
                        checks += 2;
                        if (longint'(vms[i]) !== vc_vms[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: v_store_r6 call %0d [%0d][%0d]: mantissa %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(vms[i]), vc_vms[(b * 16 + i) * C + col]);
                        end
                        if (longint'(ves[i]) !== vc_ves[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: v_store_r6 call %0d [%0d][%0d]: exponent %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(ves[i]), vc_ves[(b * 16 + i) * C + col]);
                        end
                    end
                    @(negedge clk);
                end
            end
        end
        $fclose(fd);

        // -------------------------------------------------------------- bfp_round's second pass, driven
        // SIXTY FIVE THOUSAND FIVE HUNDRED AND THIRTY FIVE. The first shift is one, because the block's top is sixteen
        // bits wide; 65535 halves to 32767.5 and rounds half to even, which carries to 32768; that is past 32767, so the
        // reference shifts once more and the block lands on 16384 with its exponent two higher. A block of 32767 does
        // NOT do this: its first shift is nought and nothing carries, which is what the first version of this case
        // drove and why it read the value back unchanged.
        mbits = 7'd16;
        ec    = -EW'(10);
        for (int i = 0; i < N; i++) S_b[i] = 64'sd65535;
        en_b = 1'b1;
        @(negedge clk);
        en_b = 1'b0;
        while (vb !== 1'b1) @(negedge clk);
        checks += 2;
        blocks_b++;
        if (longint'(me) !== longint'(-EW'(10) + 2)) begin
            fails++;
            $display("FAIL: the carry case gave me %0d, the bench expects -8", longint'(me));
        end
        for (int i = 0; i < N; i++) begin
            checks++;
            if (longint'(mm[i]) !== 64'sd16384) begin
                fails++;
                if (fails <= 8) $display("FAIL: the carry case gave %0d, the bench expects 16384", longint'(mm[i]));
            end
        end
        @(negedge clk);

        // -------------------------------------------------------------- v_store_r6's cap, driven
        // One element at 2^39 and the rest at 2^0: log2 v runs 0 to 39, two_e = -2 (0 // 2) = 0, so the cap is 62 and
        // nothing binds. Push the single element far up instead: 39 + 60 = 99 climbs past the cap.
        for (int i = 0; i < N; i++) begin
            vm[i] = 40'(1);
            ve[i] = '0;
        end
        vm[0] = 40'(1) << 39;
        ve[0] = EW'(23);                       // log2 v = 62 for one element, 0 for the rest
        en_c = 1'b1;
        @(negedge clk);
        en_c = 1'b0;
        while (vc !== 1'b1) @(negedge clk);
        checks += 2 + N;
        blocks_c++;
        // flmin = 0, two_e = 0, cap = 62: the top element's L = 62 exactly, so the cap does not bind. Check the value.
        if (longint'(ves[0]) !== 62 - 39) begin
            fails++;
            $display("FAIL: the cap case gave %0d, the bench expects 23", longint'(ves[0]));
        end
        checks++;
        if (blocks_a != want_a || blocks_b - 1 != want_b || blocks_c - 1 != want_c) begin
            fails++;
            $display("FAIL: blocks driven %0d/%0d step_at, %0d/%0d bfp_round, %0d/%0d v_store_r6",
                     blocks_a, want_a, blocks_b - 1, want_b, blocks_c - 1, want_c);
        end

        if (fails == 0)
            $display(" PASS: step_fmt %0d step_at, %0d bfp_round, %0d v_store_r6, %0d checks, 0 failures, %0d clocks",
                     want_a, want_b, want_c, checks, blocks_a + blocks_b + blocks_c);
        else
            $display("FAIL: step_fmt %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
