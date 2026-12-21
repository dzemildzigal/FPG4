`timescale 1ns/1ps
// tb_softmax_compact: softmax_compact against the softmax16 vectors and the masked 16-class vectors.

module tb_softmax_compact;
    localparam int N = 16;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic tw_we = 1'b0;
    logic [11:0] aw_addr = '0, ar_addr = '0;
    logic [31:0] w_data = '0;
    logic [31:0] aux_rdata;
    logic aux_sel;

    softmax_compact dut (
        .clk(clk), .clr(clr),
        .tw_we(tw_we), .aw_addr(aw_addr), .w_data(w_data),
        .ar_addr(ar_addr), .aux_rdata(aux_rdata), .aux_sel(aux_sel));

    int checks = 0, fails = 0;

    task automatic wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        tw_we = 1'b1; aw_addr = a; w_data = d;
        @(negedge clk);
        tw_we = 1'b0;
    endtask

    task automatic rd(input logic [11:0] a, output logic [31:0] d);
        @(negedge clk);
        ar_addr = a;
        #1;
        d = aux_rdata;
    endtask

    function automatic int ilog2(input int v);
        int r, x;
        r = 0; x = v;
        while (x > 1) begin x = x >> 1; r++; end
        return r;
    endfunction

    task automatic run_row(
        input logic signed [7:0] sh, input logic [7:0] fr, input logic [7:0] tg,
        input logic [4:0] bs, input logic [15:0] maskv,
        input logic signed [47:0] raw[N],
        input logic [31:0] wp[N], input logic [31:0] wdz[N],
        input logic wdead, input logic wtiny, input logic [31:0] wloss,
        input int tag, input bit check_sat);
        logic [31:0] d, st, sat;
        int t;
        wr(12'h37C, {16'd0, maskv});
        wr(12'h380, {8'(bs), tg, fr, 8'(sh)});
        wr(12'h384, 32'd0);
        for (int i = 0; i < N; i++) begin
            wr(12'h388, {raw[i][31:0]});
            wr(12'h38C, {16'd0, raw[i][47:32]});
        end
        wr(12'h390, 32'd1);
        t = 0;
        begin
            logic [31:0] rdv;
            while (t < 200000) begin
                rd(12'h394, rdv);
                if (rdv[1] && !rdv[0]) break;
                t++;
            end
            st = rdv;
        end
        if (!(st[1] && !st[0])) begin
            fails++; $display("FAIL: row %0d timeout status %08x", tag, st);
            return;
        end
        checks += 3;
        if (st[2] !== wdead) begin fails++; $display("FAIL: row %0d dead %b want %b", tag, st[2], wdead); end
        if (st[3] !== wtiny) begin fails++; $display("FAIL: row %0d tiny %b want %b", tag, st[3], wtiny); end
        rd(12'h3A4, d);
        if (d !== wloss) begin fails++; $display("FAIL: row %0d loss %08x want %08x", tag, d, wloss); end
        if (check_sat) begin
            checks++;
            rd(12'h3A0, sat);
            if (sat !== 32'd0) begin fails++; $display("FAIL: row %0d sat %0d want 0", tag, sat); end
        end
        for (int i = 0; i < N; i++) begin
            wr(12'h398, 32'(i));
            rd(12'h39C, d);
            checks++;
            if (d !== wp[i]) begin fails++; if (fails <= 20) $display("FAIL: row %0d p[%0d] %08x want %08x", tag, i, d, wp[i]); end
            wr(12'h398, 32'(16 + i));
            rd(12'h39C, d);
            checks++;
            if (d !== wdz[i]) begin fails++; if (fails <= 20) $display("FAIL: row %0d dz[%0d] %08x want %08x", tag, i, d, wdz[i]); end
        end
    endtask

    initial begin
        int fd, k, nrow, sh, fr, tg, bs, wd, wt;
        longint rawl[N], wpl[N], wdzl[N];
        longint wloss;
        logic signed [47:0] raw48[N];
        logic [31:0] wp32[N], wdz32[N];
        int clk0, clk1;
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- softmax16_vectors.txt (same format as tb_engine_aux)
        fd = $fopen("tb/softmax16_vectors.txt", "r");
        if (fd == 0) begin fails++; $display("FAIL: cannot open softmax16_vectors.txt"); end
        else begin
            k = $fscanf(fd, "%d\n", nrow);
            for (int r = 0; r < nrow; r++) begin
                k = $fscanf(fd, "%d %d %d %d\n", sh, fr, tg, bs);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", rawl[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", wpl[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", wdzl[i]);
                k = $fscanf(fd, "%d %d %d\n", wd, wt, wloss);
                for (int i = 0; i < N; i++) begin
                    raw48[i] = rawl[i][47:0];
                    wp32[i]  = wpl[i][31:0];
                    wdz32[i] = wdzl[i][31:0];
                end
                clk0 = $time;
                run_row(8'(sh), 8'(fr), 8'(tg), 5'(bs), 16'hFFFF, raw48, wp32, wdz32,
                        1'(wd), 1'(wt), wloss[31:0], 100 + r, (sh >= 0));
            end
            $fclose(fd);
        end

        // ---- vec_softmax_mask.txt: n target frac batch valid_hex, logits hex, p hex, dz hex, dead tiny loss
        begin
            string line;
            logic [63:0] r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15;
            logic [63:0] p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15;
            logic [63:0] q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15;
            logic [15:0] vm;
            logic [31:0] rl;
            int ncl, rowi;
            fd = $fopen("tb/vec_softmax_mask.txt", "r");
            if (fd == 0) begin fails++; $display("FAIL: cannot open vec_softmax_mask.txt"); end
            else begin
                if ($fgets(line, fd) == 0) begin fails++; $display("FAIL: empty mask fixture"); end
                rowi = 0;
                while ($fgets(line, fd) != 0) begin
                    if (line.len() < 4) continue;
                    if ((line[0] == "/") && (line[1] == "/")) continue;
                    if (($sscanf(line, "%d %d %d %d %h", ncl, tg, fr, bs, vm) != 5)) begin
                        $display("FAIL: bad mask header [%s]", line); fails++; continue;
                    end
                    if ($fgets(line, fd) == 0) begin fails++; $display("FAIL: no mask logits"); break; end
                    if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                                r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15) != 16) begin
                        $display("FAIL: mask logits [%s]", line); fails++; continue;
                    end
                    raw48[0]=r0[47:0]; raw48[1]=r1[47:0]; raw48[2]=r2[47:0]; raw48[3]=r3[47:0];
                    raw48[4]=r4[47:0]; raw48[5]=r5[47:0]; raw48[6]=r6[47:0]; raw48[7]=r7[47:0];
                    raw48[8]=r8[47:0]; raw48[9]=r9[47:0]; raw48[10]=r10[47:0]; raw48[11]=r11[47:0];
                    raw48[12]=r12[47:0]; raw48[13]=r13[47:0]; raw48[14]=r14[47:0]; raw48[15]=r15[47:0];
                    if ($fgets(line, fd) == 0) begin fails++; $display("FAIL: no mask p"); break; end
                    if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                                p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15) != 16) begin
                        $display("FAIL: mask p [%s]", line); fails++; continue;
                    end
                    wp32[0]=p0[31:0]; wp32[1]=p1[31:0]; wp32[2]=p2[31:0]; wp32[3]=p3[31:0];
                    wp32[4]=p4[31:0]; wp32[5]=p5[31:0]; wp32[6]=p6[31:0]; wp32[7]=p7[31:0];
                    wp32[8]=p8[31:0]; wp32[9]=p9[31:0]; wp32[10]=p10[31:0]; wp32[11]=p11[31:0];
                    wp32[12]=p12[31:0]; wp32[13]=p13[31:0]; wp32[14]=p14[31:0]; wp32[15]=p15[31:0];
                    if ($fgets(line, fd) == 0) begin fails++; $display("FAIL: no mask dz"); break; end
                    if ($sscanf(line, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                                q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15) != 16) begin
                        $display("FAIL: mask dz [%s]", line); fails++; continue;
                    end
                    wdz32[0]=q0[31:0]; wdz32[1]=q1[31:0]; wdz32[2]=q2[31:0]; wdz32[3]=q3[31:0];
                    wdz32[4]=q4[31:0]; wdz32[5]=q5[31:0]; wdz32[6]=q6[31:0]; wdz32[7]=q7[31:0];
                    wdz32[8]=q8[31:0]; wdz32[9]=q9[31:0]; wdz32[10]=q10[31:0]; wdz32[11]=q11[31:0];
                    wdz32[12]=q12[31:0]; wdz32[13]=q13[31:0]; wdz32[14]=q14[31:0]; wdz32[15]=q15[31:0];
                    if ($fgets(line, fd) == 0) begin fails++; $display("FAIL: no mask flags"); break; end
                    if ($sscanf(line, "%d %d %h", wd, wt, rl) != 3) begin
                        $display("FAIL: mask flags [%s]", line); fails++; continue;
                    end
                    run_row(8'sd0, 8'(fr), 8'(tg), 5'(ilog2(bs)), vm, raw48, wp32, wdz32,
                            1'(wd), 1'(wt), rl, 200 + rowi, 1'b1);
                    rowi++;
                end
                $fclose(fd);
            end
        end

        if (fails == 0) $display(" PASS: softmax_compact %0d checks", checks);
        else $display("FAIL: softmax_compact %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
