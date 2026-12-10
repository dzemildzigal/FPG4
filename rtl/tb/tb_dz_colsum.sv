`timescale 1ns/1ps

// tb_dz_colsum: the bias gradient block against `fixp_train`, exact.
//
// THE REFERENCE IS `backward_fp4`'s `gb, pgb = fit_bits(dz.sum(axis=0), pdz)`: the exact column sum, then the cut to
// forty bits with its point movement. The vectors carry both numbers, so the bench checks the sum AND the movement.
//
// WHAT THE CASES ARE FOR:
//   six batches of a hundred and twenty eight, whose dZ comes from real logits through `softmax_ce_int`, so the
//   gradients are the ones the last layer really produces;
//   one batch of four thousand and ninety six copies of a large row, which needs forty three bits and therefore forces
//   the cut. A block that never cuts passes the first six cases and fails this one.
//
// THE SUM IS EXACT AND IS CHECKED AT FULL WIDTH. The accumulator is forty eight bits and the widest case needs forty
// three, so every case is compared against Python's integer with no tolerance. `rows` is checked too, because a block
// that counts rows wrongly reports a mean over the wrong batch.

module tb_dz_colsum;

    localparam int N  = 10;
    localparam int W  = 32;
    localparam int AW = 48;
    localparam int OW = 40;
    localparam int NC = 8;
    localparam int MAXR = 4096;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0, en = 1'b0, finish = 1'b0;
    logic signed [W-1:0] d[N];
    logic signed [OW-1:0] sum_o[N];
    logic [7:0] sh;
    logic valid;
    logic [31:0] rows, saturations;

    dz_colsum #(.N(N), .W(W), .AW(AW), .OW(OW)) dut (
        .clk(clk), .clr(clr), .start(start), .en(en), .d(d), .finish(finish),
        .sum_o(sum_o), .sh(sh), .valid(valid), .rows(rows), .saturations(saturations));

    int ncase = 0;
    int crows[NC];
    int crep[NC];
    int csh[NC];
    longint csum[NC][N];
    longint cdata[NC][MAXR][N];
    reg [8*256-1:0] line;
    int checks = 0, fails = 0;

    function automatic void load();
        int fd, k, n;
        fd = $fopen("tb/vec_colsum.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_colsum.txt");
            fails++;
            return;
        end
        k = $fgets(line, fd);      // into a string, so the comment line is really consumed
        k = $fscanf(fd, "%d\n", n);
        ncase = n;
        if (ncase > NC) begin
            $display("FAIL: %0d cases but the bench holds %0d", ncase, NC);
            fails++;
            ncase = NC;
        end
        for (int c = 0; c < ncase; c++) begin
            k = $fscanf(fd, "%d %d %d\n", crows[c], crep[c], csh[c]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", csum[c][j]);
            if (crep[c]) begin
                for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", cdata[c][0][j]);
            end else begin
                if (crows[c] > MAXR) begin
                    $display("FAIL: case %0d has %0d rows, the bench holds %0d", c, crows[c], MAXR);
                    fails++;
                end
                for (int i2 = 0; i2 < crows[c] && i2 < MAXR; i2++)
                    for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", cdata[c][i2][j]);
            end
        end
        $fclose(fd);
    endfunction

    task automatic one(input int c);
        int t;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        for (int i = 0; i < crows[c]; i++) begin
            for (int j = 0; j < N; j++) d[j] = W'(crep[c] ? cdata[c][0][j] : cdata[c][i][j]);
            en = 1'b1;
            @(negedge clk);
            en = 1'b0;
            @(negedge clk);
        end
        finish = 1'b1;
        @(negedge clk);
        finish = 1'b0;
        t = 0;
        while ((valid !== 1'b1) && (t < 50)) begin
            @(negedge clk);
            t++;
        end
        if (valid !== 1'b1) begin
            fails++;
            $display("FAIL: case %0d never presented a sum", c);
            return;
        end
        checks += 2;
        if (rows !== 32'(crows[c])) begin
            fails++;
            $display("FAIL: case %0d rows got %0d want %0d", c, rows, crows[c]);
        end
        if (sh !== 8'(csh[c])) begin
            fails++;
            $display("FAIL: case %0d sh got %0d want %0d", c, sh, csh[c]);
        end
        for (int j = 0; j < N; j++) begin
            checks++;
            if (sum_o[j] !== OW'(csum[c][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: case %0d sum[%0d] got %0d want %0d", c, j, sum_o[j], csum[c][j]);
            end
        end
    endtask

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);
        if (ncase == 0) begin
            $display("FAIL: no cases were loaded");
            $finish;
        end
        for (int c = 0; c < ncase; c++) one(c);
        checks++;
        if (saturations != 32'd0) begin
            $display("FAIL: %0d accumulator saturations, no case should", saturations);
            fails++;
        end
        if (fails == 0)
            $display(" PASS: dz_colsum %0d cases, %0d checks, 0 failures, one case cuts by %0d bits", ncase, checks, csh[6]);
        else
            $display("FAIL: dz_colsum %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
