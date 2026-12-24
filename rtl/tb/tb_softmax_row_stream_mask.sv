`timescale 1ns/1ps

// tb_softmax_row_stream_mask: masked 16-class fixture check for softmax_row_stream.

module tb_softmax_row_stream_mask;

    localparam int N  = 16;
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
    logic [N-1:0] valid;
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
    logic [N-1:0]         rval[0:MAXR-1];
    logic                 rdead[0:MAXR-1], rtiny[0:MAXR-1];
    logic [31:0]          rloss[0:MAXR-1];
    int nrows = 0;

    int checks = 0, fails = 0;
    int out_count = 0;
    int first_in_cyc = -1, first_out_cyc = -1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    function automatic int ilog2(input int v);
        int r, x;
        r = 0; x = v;
        while (x > 1) begin x = x >> 1; r = r + 1; end
        return r;
    endfunction

    always @(posedge clk) begin
        if (!clr && in_valid && in_ready && first_in_cyc < 0) first_in_cyc <= cyc;
        if (!clr && out_valid) begin
            if (out_count == 0) first_out_cyc <= cyc;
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

    int fd;
    string line;
    int ncl, tgt, fr, bs, wd_i, wt_i;
    logic [15:0] vm;
    logic [63:0] r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
    logic [31:0] rl;

    initial begin
        for (int i = 0; i < N; i++) z[i] = '0;
        valid = '0;
        #13 clr = 1'b0;

        fd = $fopen("tb/vec_softmax_mask.txt", "r");
        if (fd == 0) begin $display("FAIL: could not open tb/vec_softmax_mask.txt"); $fatal(1); end
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%d %d %d %d %h", ncl, tgt, fr, bs, vm) != 5) begin
                fails++; $display("FAIL: bad header [%s]", line); continue;
            end
            if (ncl != N) begin $display("FAIL: classes %0d want %0d", ncl, N); $fatal(1); end
            if (nrows >= MAXR) begin $display("FAIL: too many rows"); $fatal(1); end
            if ($fgets(line, fd) == 0) begin $display("FAIL: no logits"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != N) begin
                $display("FAIL: logits [%s]", line); $fatal(1);
            end
            rz[nrows][0]=r0[ZW-1:0]; rz[nrows][1]=r1[ZW-1:0]; rz[nrows][2]=r2[ZW-1:0]; rz[nrows][3]=r3[ZW-1:0];
            rz[nrows][4]=r4[ZW-1:0]; rz[nrows][5]=r5[ZW-1:0]; rz[nrows][6]=r6[ZW-1:0]; rz[nrows][7]=r7[ZW-1:0];
            rz[nrows][8]=r8[ZW-1:0]; rz[nrows][9]=r9[ZW-1:0]; rz[nrows][10]=r10[ZW-1:0]; rz[nrows][11]=r11[ZW-1:0];
            rz[nrows][12]=r12[ZW-1:0]; rz[nrows][13]=r13[ZW-1:0]; rz[nrows][14]=r14[ZW-1:0]; rz[nrows][15]=r15[ZW-1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no p"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != N) begin
                $display("FAIL: p [%s]", line); $fatal(1);
            end
            rp[nrows][0]=r0[Q:0]; rp[nrows][1]=r1[Q:0]; rp[nrows][2]=r2[Q:0]; rp[nrows][3]=r3[Q:0];
            rp[nrows][4]=r4[Q:0]; rp[nrows][5]=r5[Q:0]; rp[nrows][6]=r6[Q:0]; rp[nrows][7]=r7[Q:0];
            rp[nrows][8]=r8[Q:0]; rp[nrows][9]=r9[Q:0]; rp[nrows][10]=r10[Q:0]; rp[nrows][11]=r11[Q:0];
            rp[nrows][12]=r12[Q:0]; rp[nrows][13]=r13[Q:0]; rp[nrows][14]=r14[Q:0]; rp[nrows][15]=r15[Q:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no dz"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != N) begin
                $display("FAIL: dz [%s]", line); $fatal(1);
            end
            rdz[nrows][0]=r0[Q+1:0]; rdz[nrows][1]=r1[Q+1:0]; rdz[nrows][2]=r2[Q+1:0]; rdz[nrows][3]=r3[Q+1:0];
            rdz[nrows][4]=r4[Q+1:0]; rdz[nrows][5]=r5[Q+1:0]; rdz[nrows][6]=r6[Q+1:0]; rdz[nrows][7]=r7[Q+1:0];
            rdz[nrows][8]=r8[Q+1:0]; rdz[nrows][9]=r9[Q+1:0]; rdz[nrows][10]=r10[Q+1:0]; rdz[nrows][11]=r11[Q+1:0];
            rdz[nrows][12]=r12[Q+1:0]; rdz[nrows][13]=r13[Q+1:0]; rdz[nrows][14]=r14[Q+1:0]; rdz[nrows][15]=r15[Q+1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no flags"); $fatal(1); end
            if ($sscanf(line, "%d %d %h", wd_i, wt_i, rl) != 3) begin
                $display("FAIL: flags [%s]", line); $fatal(1);
            end
            rtgt[nrows] = tgt;
            rfr[nrows]  = fr;
            rbs[nrows]  = ilog2(bs);
            rval[nrows] = vm;
            rdead[nrows] = wd_i[0];
            rtiny[nrows] = wt_i[0];
            rloss[nrows] = rl;
            nrows++;
        end
        $fclose(fd);

        @(negedge clk);
        for (int r = 0; r < nrows; r++) begin
            in_valid = 1'b1;
            for (int i = 0; i < N; i++) z[i] = rz[r][i];
            target = 8'(rtgt[r]);
            frac = 8'(rfr[r]);
            batch_shift = 8'(rbs[r]);
            valid = rval[r];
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
        if ((first_out_cyc - first_in_cyc) != 62) begin
            fails++;
            $display("FAIL: fixed latency %0d clocks, want 62", first_out_cyc - first_in_cyc);
        end
        $display("NOTE softmax_row_stream_mask: rows %0d, latency %0d clocks", nrows, first_out_cyc - first_in_cyc);
        if (fails == 0)
            $display(" PASS: softmax_row_stream_mask %0d checks, %0d rows, fixed latency %0d clocks",
                     checks, nrows, first_out_cyc - first_in_cyc);
        else
            $display("FAIL: softmax_row_stream_mask %0d failures of %0d checks", fails, checks);
        $finish;
    end

endmodule
