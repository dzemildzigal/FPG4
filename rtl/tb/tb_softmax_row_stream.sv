`timescale 1ns/1ps

// tb_softmax_row_stream: exact fixture check for the one-row-per-clock streaming softmax.

module tb_softmax_row_stream;

    localparam int N  = 10;
    localparam int ZW = 48;
    localparam int Q  = 30;
    localparam int MAXR = 64;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_ready;
    logic signed [ZW-1:0] z[N];
    logic [7:0] target, frac, batch_shift;
    logic [N-1:0] valid = {N{1'b1}};
    logic out_valid;
    logic [Q:0] p[N];
    logic signed [Q+1:0] dz[N];
    logic dead, tiny_true;
    logic [31:0] loss_q24;
    logic [63:0] loss_sum;
    logic [31:0] rows, dead_rows, tiny_rows;

    softmax_row_stream #(.N(N), .ZW(ZW), .Q(Q)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .in_ready(in_ready),
        .z(z), .target(target), .frac(frac), .batch_shift(batch_shift), .valid(valid),
        .out_valid(out_valid), .p(p), .dz(dz), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum), .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));

    logic signed [ZW-1:0] rz [0:MAXR-1][N];
    logic [Q:0]           rp [0:MAXR-1][N];
    logic signed [Q+1:0]  rdz[0:MAXR-1][N];
    int                   rtgt[0:MAXR-1], rfr[0:MAXR-1], rbs[0:MAXR-1];
    logic                 rdead[0:MAXR-1], rtiny[0:MAXR-1];
    logic [31:0]          rloss[0:MAXR-1];
    int nrows = 0;

    int checks = 0, fails = 0;
    int out_count = 0;
    int first_in_cyc = -1, first_out_cyc = -1;
    int last_out_cyc = -1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    function automatic int ilog2(input int v);
        int r, x;
        r = 0; x = v;
        while (x > 1) begin x = x >> 1; r = r + 1; end
        return r;
    endfunction

    // Output checker: one row per clock, in order.
    always @(posedge clk) begin
        if (!clr && out_valid) begin
            if (out_count == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (out_count >= nrows) begin
                fails++;
                if (fails <= 12) $display("FAIL: extra output row %0d", out_count);
            end else begin
                checks += 2;
                if (dead !== rdead[out_count]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: row %0d dead got %0b want %0b", out_count, dead, rdead[out_count]);
                end
                if (tiny_true !== rtiny[out_count]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: row %0d tiny got %0b want %0b", out_count, tiny_true, rtiny[out_count]);
                end
                checks++;
                if (loss_q24 !== rloss[out_count]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: row %0d loss got %08h want %08h", out_count, loss_q24, rloss[out_count]);
                end
                for (int i = 0; i < N; i++) begin
                    checks += 2;
                    if (p[i] !== rp[out_count][i]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: row %0d p[%0d] got %08h want %08h", out_count, i, p[i], rp[out_count][i]);
                    end
                    if (dz[i] !== rdz[out_count][i]) begin
                        fails++;
                        if (fails <= 12) $display("FAIL: row %0d dz[%0d] got %08h want %08h", out_count, i, dz[i], rdz[out_count][i]);
                    end
                end
            end
            out_count <= out_count + 1;
        end
    end

    // Input sampler: records the cycle of the first accepted row.
    always @(posedge clk) begin
        if (!clr && in_valid && in_ready && first_in_cyc < 0) first_in_cyc <= cyc;
    end

    int fd;
    string line;
    int ncl, tgt, fr, bs, wd_i, wt_i;
    logic [31:0] rl;
    logic signed [ZW-1:0] zz[N];
    logic [Q:0] wp[N];
    logic signed [Q+1:0] wdz[N];
    logic [63:0] r0, r1, r2, r3, r4, r5, r6, r7, r8, r9;

    initial begin
        for (int i = 0; i < N; i++) z[i] = '0;
        #13 clr = 1'b0;

        fd = $fopen("tb/vec_softmax.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_softmax.txt");
            $fatal(1);
        end
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%d %d %d %d", ncl, tgt, fr, bs) != 4) begin
                fails++; continue;
            end
            if (ncl != N) begin
                $display("FAIL: vector classes %0d != %0d", ncl, N);
                $fatal(1);
            end
            if (nrows >= MAXR) begin $display("FAIL: too many rows"); $fatal(1); end
            if ($fgets(line, fd) == 0) begin $display("FAIL: no logit line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: logit line [%s]", line); $fatal(1);
            end
            zz[0]=r0[ZW-1:0]; zz[1]=r1[ZW-1:0]; zz[2]=r2[ZW-1:0]; zz[3]=r3[ZW-1:0]; zz[4]=r4[ZW-1:0];
            zz[5]=r5[ZW-1:0]; zz[6]=r6[ZW-1:0]; zz[7]=r7[ZW-1:0]; zz[8]=r8[ZW-1:0]; zz[9]=r9[ZW-1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no p line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: p line [%s]", line); $fatal(1);
            end
            wp[0]=r0[Q:0]; wp[1]=r1[Q:0]; wp[2]=r2[Q:0]; wp[3]=r3[Q:0]; wp[4]=r4[Q:0];
            wp[5]=r5[Q:0]; wp[6]=r6[Q:0]; wp[7]=r7[Q:0]; wp[8]=r8[Q:0]; wp[9]=r9[Q:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no dz line"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h", r0, r1, r2, r3, r4, r5, r6, r7, r8, r9) != N) begin
                $display("FAIL: dz line [%s]", line); $fatal(1);
            end
            wdz[0]=r0[Q+1:0]; wdz[1]=r1[Q+1:0]; wdz[2]=r2[Q+1:0]; wdz[3]=r3[Q+1:0]; wdz[4]=r4[Q+1:0];
            wdz[5]=r5[Q+1:0]; wdz[6]=r6[Q+1:0]; wdz[7]=r7[Q+1:0]; wdz[8]=r8[Q+1:0]; wdz[9]=r9[Q+1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no flag line"); $fatal(1); end
            if ($sscanf(line, "%d %d %h", wd_i, wt_i, rl) != 3) begin
                $display("FAIL: flag line [%s]", line); $fatal(1);
            end
            for (int i = 0; i < N; i++) begin
                rz[nrows][i] = zz[i];
                rp[nrows][i] = wp[i];
                rdz[nrows][i] = wdz[i];
            end
            rtgt[nrows] = tgt;
            rfr[nrows]  = fr;
            rbs[nrows]  = ilog2(bs);
            rdead[nrows] = wd_i[0];
            rtiny[nrows] = wt_i[0];
            rloss[nrows] = rl;
            nrows++;
        end
        $fclose(fd);

        // Drive all rows back to back, one on every clock.
        @(negedge clk);
        for (int r = 0; r < nrows; r++) begin
            in_valid = 1'b1;
            for (int i = 0; i < N; i++) z[i] = rz[r][i];
            target = 8'(rtgt[r]);
            frac = 8'(rfr[r]);
            batch_shift = 8'(rbs[r]);
            @(negedge clk);
        end
        in_valid = 1'b0;

        begin : wait_done
            int w;
            w = 0;
            while ((out_count < nrows) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        checks++;
        if (out_count != nrows) begin
            fails++;
            $display("FAIL: output rows %0d want %0d", out_count, nrows);
        end
        checks++;
        if ((last_out_cyc - first_out_cyc + 1) != nrows) begin
            fails++;
            $display("FAIL: output span %0d != rows %0d", last_out_cyc - first_out_cyc + 1, nrows);
        end
        checks++;
        if ((first_out_cyc - first_in_cyc) != 62) begin
            fails++;
            $display("FAIL: fixed latency %0d clocks, want 62", first_out_cyc - first_in_cyc);
        end
        $display("NOTE softmax_row_stream: rows %0d, first-in %0d, first-out %0d, latency %0d clocks",
                 nrows, first_in_cyc, first_out_cyc, first_out_cyc - first_in_cyc);
        if (fails == 0)
            $display(" PASS: softmax_row_stream %0d checks, %0d rows, fixed latency %0d clocks",
                     checks, nrows, first_out_cyc - first_in_cyc);
        else
            $display("FAIL: softmax_row_stream %0d failures of %0d checks", fails, checks);
        $finish;
    end

endmodule
