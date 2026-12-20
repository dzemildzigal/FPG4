`timescale 1ns/1ps
// tb_softmax_row_mask: masked 16-class softmax row against fixp_softmax.softmax_ce_int(valid=...).
module tb_softmax_row_mask;
    localparam int N  = 16;
    localparam int ZW = 48;
    localparam int Q  = 30;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, start = 1'b0;
    logic signed [ZW-1:0] z[N];
    logic [7:0] target, frac, batch_shift;
    logic [N-1:0] valid;
    logic [Q:0] p[N];
    logic signed [Q+1:0] dz[N];
    logic busy, done, dead, tiny_true;
    logic [31:0] loss_q24;
    logic [63:0] loss_sum;
    logic [31:0] rows, dead_rows, tiny_rows;

    softmax_row #(.N(N), .ZW(ZW), .Q(Q)) dut (
        .clk(clk), .clr(clr), .start(start), .z(z), .target(target), .frac(frac),
        .batch_shift(batch_shift), .valid(valid),
        .p(p), .dz(dz), .busy(busy), .done(done), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum),
        .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));

    int checks = 0, fails = 0, nrows = 0;
    int fd;
    string line;
    int ncl, tgt, fr, bs, wd_i, wt_i;
    logic [15:0] vm;
    logic [63:0] r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
    logic [31:0] rl;
    logic signed [ZW-1:0] zz[N];
    logic [Q:0] wp[N];
    logic signed [Q+1:0] wdz[N];

    function automatic int ilog2(input int v);
        int r, x;
        r = 0; x = v;
        while (x > 1) begin x = x >> 1; r = r + 1; end
        return r;
    endfunction

    initial begin
        for (int i = 0; i < N; i++) begin z[i] = '0; end
        valid = '0;
        #22 clr = 1'b0;
        fd = $fopen("tb/vec_softmax_mask.txt", "r");
        if (fd == 0) begin $display("FAIL: could not open tb/vec_softmax_mask.txt"); $fatal(1); end
        // skip the single comment line
        if ($fgets(line, fd) == 0) begin $display("FAIL: empty fixture"); $fatal(1); end
        while ($fgets(line, fd) != 0) begin
            if (line.len() < 4) continue;
            if ((line[0] == "/") && (line[1] == "/")) continue;
            if ($sscanf(line, "%d %d %d %d %h", ncl, tgt, fr, bs, vm) != 5) begin
                $display("FAIL: bad header [%s]", line); fails++; continue;
            end
            if (ncl != N) begin $display("FAIL: fixture classes %0d want %0d", ncl, N); $fatal(1); end
            if ($fgets(line, fd) == 0) begin $display("FAIL: no logits"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != 16) begin
                $display("FAIL: logits [%s]", line); $fatal(1);
            end
            zz[0]=r0[ZW-1:0]; zz[1]=r1[ZW-1:0]; zz[2]=r2[ZW-1:0]; zz[3]=r3[ZW-1:0];
            zz[4]=r4[ZW-1:0]; zz[5]=r5[ZW-1:0]; zz[6]=r6[ZW-1:0]; zz[7]=r7[ZW-1:0];
            zz[8]=r8[ZW-1:0]; zz[9]=r9[ZW-1:0]; zz[10]=r10[ZW-1:0]; zz[11]=r11[ZW-1:0];
            zz[12]=r12[ZW-1:0]; zz[13]=r13[ZW-1:0]; zz[14]=r14[ZW-1:0]; zz[15]=r15[ZW-1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no p"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != 16) begin
                $display("FAIL: p [%s]", line); $fatal(1);
            end
            wp[0]=r0[Q:0]; wp[1]=r1[Q:0]; wp[2]=r2[Q:0]; wp[3]=r3[Q:0];
            wp[4]=r4[Q:0]; wp[5]=r5[Q:0]; wp[6]=r6[Q:0]; wp[7]=r7[Q:0];
            wp[8]=r8[Q:0]; wp[9]=r9[Q:0]; wp[10]=r10[Q:0]; wp[11]=r11[Q:0];
            wp[12]=r12[Q:0]; wp[13]=r13[Q:0]; wp[14]=r14[Q:0]; wp[15]=r15[Q:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no dz"); $fatal(1); end
            if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15) != 16) begin
                $display("FAIL: dz [%s]", line); $fatal(1);
            end
            wdz[0]=r0[Q+1:0]; wdz[1]=r1[Q+1:0]; wdz[2]=r2[Q+1:0]; wdz[3]=r3[Q+1:0];
            wdz[4]=r4[Q+1:0]; wdz[5]=r5[Q+1:0]; wdz[6]=r6[Q+1:0]; wdz[7]=r7[Q+1:0];
            wdz[8]=r8[Q+1:0]; wdz[9]=r9[Q+1:0]; wdz[10]=r10[Q+1:0]; wdz[11]=r11[Q+1:0];
            wdz[12]=r12[Q+1:0]; wdz[13]=r13[Q+1:0]; wdz[14]=r14[Q+1:0]; wdz[15]=r15[Q+1:0];
            if ($fgets(line, fd) == 0) begin $display("FAIL: no flags"); $fatal(1); end
            if ($sscanf(line, "%d %d %h", wd_i, wt_i, rl) != 3) begin
                $display("FAIL: flags [%s]", line); $fatal(1);
            end
            for (int i = 0; i < N; i++) z[i] = zz[i];
            valid  = vm;
            target = 8'(tgt);
            frac   = 8'(fr);
            batch_shift = 8'(ilog2(bs));
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            begin
                int t;
                t = 0;
                while ((done !== 1'b1) && (t < 5000)) begin @(negedge clk); t++; end
                checks++;
                if (done !== 1'b1) begin
                    fails++; $display("FAIL: row %0d timeout", nrows); continue;
                end
            end
            nrows++;
            checks += 3;
            if (dead !== 1'(wd_i[0])) begin fails++; $display("FAIL: row %0d dead got %0b want %0b", nrows, dead, wd_i[0]); end
            if (tiny_true !== 1'(wt_i[0])) begin fails++; $display("FAIL: row %0d tiny got %0b want %0b", nrows, tiny_true, wt_i[0]); end
            if (loss_q24 !== rl) begin fails++; $display("FAIL: row %0d loss got %08h want %08h", nrows, loss_q24, rl); end
            for (int i = 0; i < N; i++) begin
                checks += 2;
                if (p[i] !== wp[i]) begin fails++; $display("FAIL: row %0d p[%0d] got %08h want %08h", nrows, i, p[i], wp[i]); end
                if (dz[i] !== wdz[i]) begin fails++; $display("FAIL: row %0d dz[%0d] got %08h want %08h", nrows, i, dz[i], wdz[i]); end
            end
        end
        $fclose(fd);
        checks++;
        if (nrows < 10) begin fails++; $display("FAIL: only %0d rows read", nrows); end
        if (fails == 0)
            $display(" PASS: softmax_row_mask %0d rows, %0d checks, 0 failures", nrows, checks);
        else
            $display("FAIL: softmax_row_mask %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
