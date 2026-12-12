`timescale 1ns/1ps

// tb_opt_engine: the DDR record in, the moved record out, with every row printed.
//
// The fixture is the one `tb_optim_loop` uses and the arithmetic is the same. What is new is the FORMAT: fields at word
// boundaries, elements contiguous inside them. A field at a wrong offset or an element at a wrong stride answers wrongly
// here and nowhere else.
//
// EVERY ROW IS PRINTED with its input as the record holds it, its answer and Python's answer. The first version of this
// bench reported only failures, and the first failure was row eight answering with row seven's numbers - which says the
// loop did not run, and says nothing about why.

module tb_opt_engine
  import fpg4_pkg::*;
  ();

    localparam int N  = 16;
    localparam int VW = 40;
    localparam int EW = 11;
    localparam int GW = 48;
    localparam int PW = 7;
    localparam int WW = 8;
    localparam int AW = 48;
    localparam int QU = 2;
    localparam int NW = 4 + 1 + 10 + 3 + 1 + 1 + 12;
    localparam int NB = 10 + 1 + 10 + 3 + 1 + 1 + 12;

    localparam int WOFF_ME = 4 * 64;
    localparam int WOFF_VM = WOFF_ME + 64;
    localparam int WOFF_VE = WOFF_VM + 640;
    localparam int WOFF_WC = WOFF_VE + 192;
    localparam int WOFF_WS = WOFF_WC + 64;
    localparam int WOFF_G  = WOFF_WS + 64;
    localparam int BOFF_ME = 10 * 64;
    localparam int BOFF_VM = BOFF_ME + 64;
    localparam int BOFF_VE = BOFF_VM + 640;
    localparam int BOFF_WC = BOFF_VE + 192;
    localparam int BOFF_WS = BOFF_WC + 64;
    localparam int BOFF_G  = BOFF_WS + 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [PW-1:0] w_P = '0, w_pg = '0, b_P = '0, b_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0, b_ct = '0, b_at = '0;

    logic [NW*64-1:0] w_rec_i = '0, w_rec_o;
    logic [NB*64-1:0] b_rec_i = '0, b_rec_o;
    logic [N*64-1:0]  w_dw, w_err, b_dw, b_err;
    logic [4:0] w_hot, b_hot;
    logic [5:0] w_clip, b_clip;
    logic       w_eclip, b_eclip, w_busy, b_busy, w_done, b_done;
    logic       w_start = 1'b0, b_start = 1'b0;

    opt_engine #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
                 .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr), .start(w_start), .P(w_P), .pg(w_pg), .ct(w_ct), .at_in(w_at), .seed_bus('0),
        .rec_i(w_rec_i), .rec_o(w_rec_o), .dw_o(w_dw), .err_o(w_err), .hot_o(w_hot), .clip_o(w_clip),
        .enc_clip_o(w_eclip), .busy(w_busy), .done(w_done));

    opt_engine #(.N(N), .MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
                 .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1)) u_b (
        .clk(clk), .clr(clr), .start(b_start), .P(b_P), .pg(b_pg), .ct(b_ct), .at_in(b_at), .seed_bus('0),
        .rec_i(b_rec_i), .rec_o(b_rec_o), .dw_o(b_dw), .err_o(b_err), .hot_o(b_hot), .clip_o(b_clip),
        .enc_clip_o(b_eclip), .busy(b_busy), .done(b_done));

    longint f_mm[N], f_vm[N], f_ve[N], f_g[N], f_wc[N];
    longint f_mm_o[N], f_vm_o[N], f_ve_o[N], f_wc_o[N], f_dw[N], f_err[N];

    // A NARROW FIELD COMPARED TO A PYTHON INTEGER IS A MASK, NOT A CAST. `longint'(slice)` zero-extends, so an
    // eleven-bit -22 reads as 2026 and never equals the -22 from the file. The record holds bit patterns; the mask
    // says which bits the field owns.
    int checks = 0, fails = 0;
    int w_starts = 0, b_starts = 0, w_dones = 0, b_dones = 0;

    always_ff @(posedge clk) begin
        if (w_start) w_starts <= w_starts + 1;
        if (b_start) b_starts <= b_starts + 1;
        if (w_done)  w_dones  <= w_dones + 1;
        if (b_done)  b_dones  <= b_dones + 1;
    end

    int pme, pws;

    task automatic pack_w(input int me, input int ws);
        w_rec_i = '0;
        for (int i = 0; i < N; i++) begin
            w_rec_i[i*16 +: 16]           = f_mm[i][15:0];
            w_rec_i[WOFF_VM + i*VW +: VW] = f_vm[i][VW-1:0];
            w_rec_i[WOFF_VE + i*EW +: EW] = f_ve[i][EW-1:0];
            w_rec_i[WOFF_WC + i*4 +: 4]   = f_wc[i][3:0];
            w_rec_i[WOFF_G + i*GW +: GW]  = f_g[i][GW-1:0];
        end
        w_rec_i[WOFF_ME +: EW] = EW'(me);
        w_rec_i[WOFF_WS +: WW] = WW'(ws);
    endtask

    task automatic pack_b(input int me, input int ws);
        b_rec_i = '0;
        for (int i = 0; i < N; i++) begin
            b_rec_i[i*40 +: 40]           = f_mm[i][39:0];
            b_rec_i[BOFF_VM + i*VW +: VW] = f_vm[i][VW-1:0];
            b_rec_i[BOFF_VE + i*EW +: EW] = f_ve[i][EW-1:0];
            b_rec_i[BOFF_WC + i*4 +: 4]   = f_wc[i][3:0];
            b_rec_i[BOFF_G + i*GW +: GW]  = f_g[i][GW-1:0];
        end
        b_rec_i[BOFF_ME +: EW] = EW'(me);
        b_rec_i[BOFF_WS +: WW] = WW'(ws);
    endtask

    initial begin
        int fd, k, nrow;
        int isb, Pv, pgv, ctv, atv, mev, wsv, meo, wso;

        fd = $fopen("tb/vec_optim_loop.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_optim_loop.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nrow);
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        for (int r = 0; r < nrow; r++) begin
            k = $fscanf(fd, "%d %d %d %d %d %d\n", isb, Pv, pgv, ctv, atv, mev);
            k = $fscanf(fd, "%d\n", wsv);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_g[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc[i]);
            k = $fscanf(fd, "%d\n", meo);
            k = $fscanf(fd, "%d\n", wso);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_dw[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_err[i]);

            // THE FIXTURE'S THIRD FIELD IS THE GRADIENT'S REAL EXPONENT, NOT THE POINT OF IT. `optim_loop` wants
            // `pg` and computes `eg = pg - 68` itself (OFFSET is a format field, §5.103). Feeding `eg` in as `pg`
            // subtracted the offset twice: rows nought to seven are all zeros and could not show it, and row eight
            // came back with a block exponent of +36 where Python has -22.
            if (isb == 1) begin
                b_P = PW'(Pv); b_pg = PW'(pgv + 68); b_ct = AW'(ctv); b_at = AW'(atv);
                pack_b(mev, wsv);
                b_start = 1'b1;
                @(negedge clk);
                b_start = 1'b0;
                begin
                    int w;
                    w = 0;
                    while (b_done !== 1'b1 && w < 400) begin @(negedge clk); w++; end
                end
                $display("NOTE row %0d bias   in me %0d ws %0d g0 %h | dut me %0d mm0 %h dw0 %h | py me %0d mm0 %h dw0 %h",
                         r, mev, wsv, f_g[0][GW-1:0], longint'(b_rec_o[BOFF_ME +: EW]), b_rec_o[0 +: 40], b_dw[63:0],
                         meo, f_mm_o[0][39:0], f_dw[0]);
                checks += 3;
                if (b_done !== 1'b1) begin fails++; $display("FAIL: bias row %0d gave no done", r); end
                if ((longint'(b_rec_o[BOFF_ME +: EW]) & 64'h7ff) !== (longint'(meo) & 64'h7ff)) begin fails++; $display("FAIL: bias row %0d me %0d, python %0d", r, longint'(b_rec_o[BOFF_ME +: EW]), meo); end
                if (longint'(b_rec_o[BOFF_WS +: WW]) !== longint'(wso)) begin fails++; $display("FAIL: bias row %0d ws %0d, python %0d", r, longint'(b_rec_o[BOFF_WS +: WW]), wso); end
                for (int i = 0; i < N; i++) begin
                    checks += 4;
                    if (b_rec_o[i*40 +: 40] !== f_mm_o[i][39:0]) begin fails++; if (fails <= 10) $display("FAIL: bias row %0d element %0d mm %h, python %h", r, i, b_rec_o[i*40 +: 40], f_mm_o[i][39:0]); end
                    if (b_rec_o[BOFF_VM + i*VW +: VW] !== f_vm_o[i][VW-1:0]) begin fails++; if (fails <= 10) $display("FAIL: bias row %0d element %0d vm %h, python %h", r, i, b_rec_o[BOFF_VM + i*VW +: VW], f_vm_o[i][VW-1:0]); end
                    if (b_rec_o[BOFF_VE + i*EW +: EW] !== f_ve_o[i][EW-1:0]) begin fails++; if (fails <= 10) $display("FAIL: bias row %0d element %0d ve %h, python %h", r, i, b_rec_o[BOFF_VE + i*EW +: EW], f_ve_o[i][EW-1:0]); end
                    if (b_dw[i*64 +: 64] !== f_dw[i]) begin fails++; if (fails <= 10) $display("FAIL: bias row %0d element %0d dw %h, python %h", r, i, b_dw[i*64 +: 64], f_dw[i]); end
                end
            end else begin
                w_P = PW'(Pv); w_pg = PW'(pgv + 68); w_ct = AW'(ctv); w_at = AW'(atv);
                pack_w(mev, wsv);
                w_start = 1'b1;
                @(negedge clk);
                w_start = 1'b0;
                begin
                    int w;
                    w = 0;
                    while (w_done !== 1'b1 && w < 400) begin @(negedge clk); w++; end
                end
                $display("NOTE row %0d weight in me %0d ws %0d g0 %h | dut me %0d mm0 %h dw0 %h | py me %0d mm0 %h dw0 %h",
                         r, mev, wsv, f_g[0][GW-1:0], longint'(w_rec_o[WOFF_ME +: EW]), w_rec_o[0 +: 16], w_dw[63:0],
                         meo, f_mm_o[0][15:0], f_dw[0]);
                checks += 3;
                if (w_done !== 1'b1) begin fails++; $display("FAIL: weight row %0d gave no done", r); end
                if ((longint'(w_rec_o[WOFF_ME +: EW]) & 64'h7ff) !== (longint'(meo) & 64'h7ff)) begin fails++; $display("FAIL: weight row %0d me %0d, python %0d", r, longint'(w_rec_o[WOFF_ME +: EW]), meo); end
                if (longint'(w_rec_o[WOFF_WS +: WW]) !== longint'(wso)) begin fails++; $display("FAIL: weight row %0d ws %0d, python %0d", r, longint'(w_rec_o[WOFF_WS +: WW]), wso); end
                for (int i = 0; i < N; i++) begin
                    checks += 5;
                    if (w_rec_o[i*16 +: 16] !== f_mm_o[i][15:0]) begin fails++; if (fails <= 10) $display("FAIL: weight row %0d element %0d mm %h, python %h", r, i, w_rec_o[i*16 +: 16], f_mm_o[i][15:0]); end
                    if (w_rec_o[WOFF_VM + i*VW +: VW] !== f_vm_o[i][VW-1:0]) begin fails++; if (fails <= 10) $display("FAIL: weight row %0d element %0d vm %h, python %h", r, i, w_rec_o[WOFF_VM + i*VW +: VW], f_vm_o[i][VW-1:0]); end
                    if (w_rec_o[WOFF_VE + i*EW +: EW] !== f_ve_o[i][EW-1:0]) begin fails++; if (fails <= 10) $display("FAIL: weight row %0d element %0d ve %h, python %h", r, i, w_rec_o[WOFF_VE + i*EW +: EW], f_ve_o[i][EW-1:0]); end
                    if (w_rec_o[WOFF_WC + i*4 +: 4] !== f_wc_o[i][3:0]) begin fails++; if (fails <= 10) $display("FAIL: weight row %0d element %0d wc %h, python %h", r, i, w_rec_o[WOFF_WC + i*4 +: 4], f_wc_o[i][3:0]); end
                    if (w_dw[i*64 +: 64] !== f_dw[i]) begin fails++; if (fails <= 10) $display("FAIL: weight row %0d element %0d dw %h, python %h", r, i, w_dw[i*64 +: 64], f_dw[i]); end
                end
            end
            @(negedge clk);
        end
        $fclose(fd);

        checks += 4;
        $display("NOTE starts: weight %0d bias %0d, dones: weight %0d bias %0d", w_starts, b_starts, w_dones, b_dones);
        if (w_starts != w_dones) begin fails++; $display("FAIL: %0d weight starts and %0d dones", w_starts, w_dones); end
        if (b_starts != b_dones) begin fails++; $display("FAIL: %0d bias starts and %0d dones", b_starts, b_dones); end

        if (fails == 0)
            $display(" PASS: opt_engine %0d rows through the DDR layout, %0d checks, 0 failures", nrow, checks);
        else
            $display("FAIL: opt_engine %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
