`timescale 1ns/1ps

// tb_decode_at_p: the store decoded to integers at the point P, against the SHIPPED step's own calls.
//
// Eight calls: `store_project` decodes the store it moves and the store it lands on, for three layers, plus the two
// tensors at the next step. Every call is 784x64, 64x64 or 64x12, and the bench drives one block of sixteen along K at a
// time with that block's scale code — the same granularity the weights use everywhere else in this datapath.
//
// THE BENCH MEASURES ITS LATENCY and prints the count. The fixture carries no dirigible case, so the bench also drives
// the two things the data does not: the ZERO code, which must give nought and not a scaled nought, and the SIGN bit,
// which must reach the output.
//
// The check that a run happened is the block count against the fixture's own (fault 118).

module tb_decode_at_p
  import fpg4_pkg::*;
  ();

    localparam int N  = 16;
    localparam int PW = 7;
    localparam int WW = 8;
    localparam int SZ = 784 * 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, en = 1'b0;
    logic [PW-1:0] P = '0;
    logic [WW-1:0] ws = '0;
    logic [3:0] code[N];

    logic signed [47:0] v[N];
    logic valid;

    decode_at_p #(.N(N), .PW(PW), .WW(WW)) dut (
        .clk(clk), .clr(clr), .en(en), .P(P), .ws(ws), .code(code), .v(v), .valid(valid));

    int checks = 0, fails = 0, blocks = 0, want_blocks = 0, dir_blocks = 0;

    longint v_ws[SZ], v_wc[SZ], v_v[SZ];

    initial begin
        int fd, k, ncall;

        fd = $fopen("tb/vec_decode_at_p.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_decode_at_p.txt");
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
            for (int i = 0; i < n; i++)      k = $fscanf(fd, "%h", v_v[i]);
            P = PW'(Pp);
            want_blocks += nb * C;
            for (int b = 0; b < nb; b++) begin
                for (int col = 0; col < C; col++) begin
                    ws = WW'(v_ws[b * C + col]);
                    for (int i = 0; i < N; i++) code[i] = 4'(v_wc[(b * 16 + i) * C + col]);
                    en = 1'b1;
                    @(negedge clk);
                    en = 1'b0;
                    begin
                        int w;
                        w = 0;
                        while (valid !== 1'b1 && w < 40) begin @(negedge clk); w++; end
                        if (c == 0 && b == 0 && col == 0) $display("NOTE decode_at_p latency is %0d clocks", w + 1);
                    end
                    checks++;
                    blocks++;
                    if (valid !== 1'b1) begin fails++; $display("FAIL: decode_at_p gave no valid"); end
                    for (int i = 0; i < N; i++) begin
                        checks++;
                        if (longint'(v[i]) !== v_v[(b * 16 + i) * C + col]) begin
                            fails++;
                            if (fails <= 8) $display("FAIL: decode_at_p call %0d [%0d][%0d]: %0d, the reference says %0d",
                                                     c, b * 16 + i, col, longint'(v[i]), v_v[(b * 16 + i) * C + col]);
                        end
                    end
                    @(negedge clk);
                end
            end
        end
        $fclose(fd);

        // -------------------------------------------------- the zero code and the sign bit, driven directly
        P  = PW'(32);
        ws = 8'd96;                              // the store's own scale field, near the fixture's

        // THE ZERO CODE MUST GIVE NOUGHT, whatever the scale says. A decode that multiplies first and tests later gives a
        // scaled nought, which is zero here and would not be zero for the magnitude table of a wider format.
        for (int i = 0; i < N; i++) code[i] = 4'h0;
        en = 1'b1; @(negedge clk); en = 1'b0;
        while (valid !== 1'b1) @(negedge clk);
        checks++;
        blocks++; dir_blocks++;
        for (int i = 0; i < N; i++) if (v[i] !== 64'sd0) begin
            fails++;
            $display("FAIL: code 0 gave %0d", longint'(v[i]));
        end
        @(negedge clk);

        // THE TWO SIGNS OF THE LARGEST MAGNITUDE MUST BE EXACT NEGATIVES OF EACH OTHER.
        for (int i = 0; i < N; i++) code[i] = 4'h7;
        en = 1'b1; @(negedge clk); en = 1'b0;
        while (valid !== 1'b1) @(negedge clk);
        begin
            longint pos;
            pos = longint'(v[0]);
            checks += 2;
            if (pos <= 0) begin fails++; $display("FAIL: code 7 gave %0d, the bench expects a positive magnitude", pos); end
            for (int i = 0; i < N; i++) code[i] = 4'hf;
            en = 1'b1; @(negedge clk); en = 1'b0;
            while (valid !== 1'b1) @(negedge clk);
            checks++;
            blocks++; dir_blocks++;
            if (longint'(v[0]) !== -pos || longint'(v[0]) >= 0) begin
                fails++;
                $display("FAIL: code 15 gave %0d, code 7 gave %0d, the bench expects exact negatives", longint'(v[0]), pos);
            end
        end
        @(negedge clk);

        checks++;
        if (blocks - dir_blocks != want_blocks || blocks - dir_blocks == 0) begin
            fails++;
            $display("FAIL: %0d fixture blocks were driven, the fixture asks for %0d", blocks - dir_blocks, want_blocks);
        end

        if (fails == 0)
            $display(" PASS: decode_at_p %0d calls, %0d blocks, %0d checks, 0 failures, %0d clocks",
                     ncall, blocks, checks, blocks);
        else
            $display("FAIL: decode_at_p %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
