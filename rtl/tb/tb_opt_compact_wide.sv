`timescale 1ns/1ps

// tb_optim_loop: one block's whole optimizer pass, against the SHIPPED training step's own per-block values.
//
// THE FIXTURE IS PYTHON. Each row is one block of sixteen along K, sliced out of the tensors `train_step` produced, and
// it carries every input the chain reads and every answer it makes: the stored momentum and its block exponent, the
// stored second moment, the gradient and its exponent, the store's codes and scale, the Adam clock and step size, and
// then the new momentum, the new second moment, the new codes and scale, the step and the error.
//
// TWO DUTS. A weight tensor runs the full chain. A bias column runs the same chain with NO STORE AND NO INJECTION,
// because `train_step` moves a bias with Adam on a register at accumulator width and never touches FP4 — and its
// momentum is stored at FORTY bits, not sixteen, which is why the two instances differ in `MW` as well as in `BIAS`.
//
// THE LATENCY IS MEASURED on the first row of each instance and printed. This chain is the longest in the design and a
// guessed latency has cost three runs in this stretch.
//
// THE COUNTERS ARE READ AND REPORTED, not hidden: the eps clamp, the step window, the injection guard and the encoder's
// clip count. This data does not reach the first three, so the bench also asserts they read nought.

module tb_opt_compact_wide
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

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;

    // ---------------------------------------------------------------- the weight tensor
    logic                  w_start = 1'b0;
    logic [PW-1:0]         w_P = '0, w_pg = '0;
    logic signed [AW-1:0]  w_ct = '0, w_at = '0;
    logic signed [EW-1:0]  w_me;
    logic signed [15:0]    w_mm[N];
    logic signed [EW-1:0]  w_ve[N];
    logic [VW-1:0]         w_vm[N];
    logic signed [GW-1:0]  w_g[N];
    logic [WW-1:0]         w_ws = '0;
    logic [3:0]            w_wc[N];

    logic signed [15:0]    w_mm_o[N];
    logic signed [EW-1:0]  w_me_o, w_ve_o[N];
    logic [VW-1:0]         w_vm_o[N];
    logic [WW-1:0]         w_ws_o;
    logic [3:0]            w_wc_o[N];
    logic signed [63:0]    w_dw[N], w_err[N];
    logic [4:0]            w_hot, w_inj;
    logic [5:0]            w_clip;
    logic                  w_eclip, w_busy, w_done;

    opt_compact #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .QUNITS(QU), .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr), .start(w_start), .P(w_P), .pg(w_pg), .ct(w_ct), .at(w_at),
        .me(w_me), .mm(w_mm), .ve_i(w_ve), .vm_i(w_vm), .g(w_g), .ws(w_ws), .wc(w_wc), .seed_bus('0),
        .mm_o(w_mm_o), .me_o(w_me_o), .ve_o(w_ve_o), .vm_o(w_vm_o), .ws_o(w_ws_o), .wc_o(w_wc_o),
        .dw_o(w_dw), .err_o(w_err), .hot_o(w_hot), .clip_o(w_clip), .inj_o(w_inj),
        .enc_clip_o(w_eclip), .busy(w_busy), .done(w_done));

    // ---------------------------------------------------------------- the bias column, at forty bits
    logic                  b_start = 1'b0;
    logic [PW-1:0]         b_P = '0, b_pg = '0;
    logic signed [AW-1:0]  b_ct = '0, b_at = '0;
    logic signed [EW-1:0]  b_me;
    logic signed [39:0]    b_mm[N];
    logic signed [EW-1:0]  b_ve[N];
    logic [VW-1:0]         b_vm[N];
    logic signed [GW-1:0]  b_g[N];
    logic [WW-1:0]         b_ws = '0;
    logic [3:0]            b_wc[N];

    logic signed [39:0]    b_mm_o[N];
    logic signed [EW-1:0]  b_me_o, b_ve_o[N];
    logic [VW-1:0]         b_vm_o[N];
    logic [WW-1:0]         b_ws_o;
    logic [3:0]            b_wc_o[N];
    logic signed [63:0]    b_dw[N], b_err[N];
    logic [4:0]            b_hot, b_inj;
    logic [5:0]            b_clip;
    logic                  b_eclip, b_busy, b_done;

    opt_compact #(.N(N), .MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .QUNITS(QU), .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1)) u_b (
        .clk(clk), .clr(clr), .start(b_start), .P(b_P), .pg(b_pg), .ct(b_ct), .at(b_at),
        .me(b_me), .mm(b_mm), .ve_i(b_ve), .vm_i(b_vm), .g(b_g), .ws(b_ws), .wc(b_wc), .seed_bus('0),
        .mm_o(b_mm_o), .me_o(b_me_o), .ve_o(b_ve_o), .vm_o(b_vm_o), .ws_o(b_ws_o), .wc_o(b_wc_o),
        .dw_o(b_dw), .err_o(b_err), .hot_o(b_hot), .clip_o(b_clip), .inj_o(b_inj),
        .enc_clip_o(b_eclip), .busy(b_busy), .done(b_done));

    int checks = 0, fails = 0, rows = 0, want_rows = 0, w_rows = 0, b_rows = 0;
    int w_clips = 0, b_clips = 0;

    longint f_mm[N], f_vm[N], f_ve[N], f_g[N], f_wc[N], f_mm_o[N], f_vm_o[N], f_ve_o[N], f_wc_o[N], f_dw[N], f_err[N];

    initial begin
        int fd, k, nrow;

        fd = $fopen("tb/vec_optim_wide.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_optim_wide.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nrow);
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        for (int r = 0; r < nrow; r++) begin
            int isb, Pv, egv, ctv, atv, mev, wsv, me_o, ws_o;
            k = $fscanf(fd, "%d %d %d %d %d %d\n", isb, Pv, egv, ctv, atv, mev);
            k = $fscanf(fd, "%d\n", wsv);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_g[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc[i]);
            k = $fscanf(fd, "%d\n", me_o);
            k = $fscanf(fd, "%d\n", ws_o);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc_o[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_dw[i]);
            for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_err[i]);
            want_rows++;

            if (isb == 1) begin
                b_P  = PW'(Pv);
                b_pg = PW'(egv + 68);
                b_ct = AW'(ctv);
                b_at = AW'(atv);
                b_me = EW'(mev);
                b_ws = WW'(wsv);
                for (int i = 0; i < N; i++) begin
                    b_mm[i] = 40'(f_mm[i]);
                    b_vm[i] = VW'(f_vm[i]);
                    b_ve[i] = EW'(f_ve[i]);
                    b_g[i]  = GW'(f_g[i]);
                    b_wc[i] = 4'(f_wc[i]);
                end
                b_start = 1'b1;
                @(negedge clk);
                b_start = 1'b0;
                begin
                    int w;
                    w = 0;
                    while (b_done !== 1'b1 && w < 400000) begin @(negedge clk); w++; end
                    if (b_rows == 0) $display("NOTE optim_loop bias latency is %0d clocks", w + 1);
                end
                checks += 5;
                rows++;
                b_rows++;
                b_clips += int'(b_eclip);
                if (b_done !== 1'b1) begin fails++; $display("FAIL: the bias loop gave no done"); end
                if (longint'(b_me_o) !== longint'(me_o)) begin fails++; $display("FAIL: bias row %0d me %0d, python %0d", r, longint'(b_me_o), longint'(me_o)); end
                if (longint'(b_ws_o) !== longint'(ws_o)) begin fails++; $display("FAIL: bias row %0d ws %0d, python %0d", r, longint'(b_ws_o), longint'(ws_o)); end
                if (b_hot !== 5'd0 || b_clip !== 6'd0 || b_inj !== 5'd0) begin
                    fails++;
                    $display("FAIL: bias row %0d counters hot %0d clip %0d inj %0d, python reaches none of them",
                             r, int'(b_hot), int'(b_clip), int'(b_inj));
                end
                if (longint'(b_mm_o[0]) === 'x) begin fails++; $display("FAIL: bias row %0d gave an unknown", r); end
                for (int i = 0; i < N; i++) begin
                    checks += 5;
                    if (longint'(b_mm_o[i]) !== f_mm_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: bias row %0d element %0d: mm %0d, python %0d", r, i, longint'(b_mm_o[i]), f_mm_o[i]);
                    end
                    if (longint'(b_vm_o[i]) !== f_vm_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: bias row %0d element %0d: vm %0d, python %0d", r, i, longint'(b_vm_o[i]), f_vm_o[i]);
                    end
                    if (longint'(b_ve_o[i]) !== f_ve_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: bias row %0d element %0d: ve %0d, python %0d", r, i, longint'(b_ve_o[i]), f_ve_o[i]);
                    end
                    if (longint'(b_dw[i]) !== f_dw[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: bias row %0d element %0d: dw %0d, python %0d", r, i, longint'(b_dw[i]), f_dw[i]);
                    end
                    if (longint'(b_wc_o[i]) !== f_wc_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: bias row %0d element %0d: wc %0d, python %0d", r, i, longint'(b_wc_o[i]), f_wc_o[i]);
                    end
                end
                @(negedge clk);
            end else begin
                w_P  = PW'(Pv);
                w_pg = PW'(egv + 68);
                w_ct = AW'(ctv);
                w_at = AW'(atv);
                w_me = EW'(mev);
                w_ws = WW'(wsv);
                for (int i = 0; i < N; i++) begin
                    w_mm[i] = 16'(f_mm[i]);
                    w_vm[i] = VW'(f_vm[i]);
                    w_ve[i] = EW'(f_ve[i]);
                    w_g[i]  = GW'(f_g[i]);
                    w_wc[i] = 4'(f_wc[i]);
                end
                w_start = 1'b1;
                @(negedge clk);
                w_start = 1'b0;
                begin
                    int w;
                    w = 0;
                    while (w_done !== 1'b1 && w < 400000) begin @(negedge clk); w++; end
                    if (w_rows == 0) $display("NOTE optim_loop weight latency is %0d clocks", w + 1);
                end
                checks += 5;
                rows++;
                w_rows++;
                w_clips += int'(w_eclip);
                if (w_done !== 1'b1) begin fails++; $display("FAIL: the weight loop gave no done"); end
                if (longint'(w_me_o) !== longint'(me_o)) begin fails++; $display("FAIL: weight row %0d me %0d, python %0d", r, longint'(w_me_o), longint'(me_o)); end
                if (longint'(w_ws_o) !== longint'(ws_o)) begin fails++; $display("FAIL: weight row %0d ws %0d, python %0d", r, longint'(w_ws_o), longint'(ws_o)); end
                if (w_hot !== 5'd0 || w_clip !== 6'd0 || w_inj !== 5'd0) begin
                    fails++;
                    $display("FAIL: weight row %0d counters hot %0d clip %0d inj %0d, python reaches none of them",
                             r, int'(w_hot), int'(w_clip), int'(w_inj));
                end
                for (int i = 0; i < N; i++) begin
                    checks += 6;
                    if (longint'(w_mm_o[i]) !== f_mm_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: mm %0d, python %0d", r, i, longint'(w_mm_o[i]), f_mm_o[i]);
                    end
                    if (longint'(w_vm_o[i]) !== f_vm_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: vm %0d, python %0d", r, i, longint'(w_vm_o[i]), f_vm_o[i]);
                    end
                    if (longint'(w_ve_o[i]) !== f_ve_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: ve %0d, python %0d", r, i, longint'(w_ve_o[i]), f_ve_o[i]);
                    end
                    if (longint'(w_wc_o[i]) !== f_wc_o[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: wc %0d, python %0d", r, i, longint'(w_wc_o[i]), f_wc_o[i]);
                    end
                    if (longint'(w_dw[i]) !== f_dw[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: dw %0d, python %0d", r, i, longint'(w_dw[i]), f_dw[i]);
                    end
                    if (longint'(w_err[i]) !== f_err[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: weight row %0d element %0d: err %0d, python %0d", r, i, longint'(w_err[i]), f_err[i]);
                    end
                end
                @(negedge clk);
            end
        end
        $fclose(fd);

        checks++;
        if (rows != want_rows || rows == 0) begin
            fails++;
            $display("FAIL: %0d rows were driven, the fixture asks for %0d", rows, want_rows);
        end

        if (fails == 0)
            $display(" PASS: opt_iter %0d rows (%0d weight, %0d bias), %0d checks, 0 failures, %0d encoder clips, %0d clocks",
                     rows, w_rows, b_rows, checks, w_clips + b_clips, rows);
        else
            $display("FAIL: opt_iter %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
