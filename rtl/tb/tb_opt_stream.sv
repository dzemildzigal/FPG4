`timescale 1ns/1ps

// tb_opt_stream: continuous streaming check of the pipelined optimizer chain against the
// same Python fixture as tb_opt_compact. Each row is split into two eight-element beats.
// The testbench feeds one beat per clock and expects one output beat per clock with no gap.

module tb_opt_stream
  import fpg4_pkg::*;
();

    localparam int N  = 2;
    localparam int NB = 8;
    localparam int PHW = 3;
    localparam int B  = 16;
    localparam int VW = 40;
    localparam int EW = 11;
    localparam int GW = 48;
    localparam int PW = 7;
    localparam int WW = 8;
    localparam int AW = 48;
    localparam int MAXR = 64;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;

    // weight DUT
    logic                 w_in_valid = 1'b0;
    logic [PHW-1:0]       w_in_ph = '0;
    logic [PW-1:0]        w_P = '0, w_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic signed [EW-1:0] w_me;
    logic signed [15:0]   w_mm [N];
    logic signed [EW-1:0] w_ve_i [N];
    logic [VW-1:0]        w_vm_i [N];
    logic signed [GW-1:0] w_g [N];
    logic [WW-1:0]        w_ws = '0;
    logic [3:0]           w_wc [N];
    logic                 w_out_valid;
    logic [PHW-1:0]       w_out_ph;
    logic signed [15:0]   w_mm_o [N];
    logic signed [EW-1:0] w_me_o, w_ve_o [N];
    logic [VW-1:0]        w_vm_o [N];
    logic [WW-1:0]        w_ws_o;
    logic [3:0]           w_wc_o [N];
    logic signed [63:0]   w_dw_o [N], w_err_o [N];
    logic [4:0]           w_hot_o, w_inj_o;
    logic [5:0]           w_clip_o;
    logic                 w_eclip_o;

    opt_stream #(.MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .N8(N), .PHW(PHW), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr),
        .in_valid(w_in_valid), .in_ph(w_in_ph),
        .P(w_P), .pg(w_pg), .ct(w_ct), .at(w_at), .me(w_me),
        .mm(w_mm), .ve_i(w_ve_i), .vm_i(w_vm_i), .g(w_g), .ws(w_ws), .wc(w_wc),
        .out_valid(w_out_valid), .out_ph(w_out_ph),
        .mm_o(w_mm_o), .me_o(w_me_o), .ve_o(w_ve_o), .vm_o(w_vm_o), .ws_o(w_ws_o),
        .wc_o(w_wc_o), .dw_o(w_dw_o), .err_o(w_err_o),
        .hot_o(w_hot_o), .clip_o(w_clip_o), .inj_o(w_inj_o), .enc_clip_o(w_eclip_o));

    // bias DUT
    logic                 b_in_valid = 1'b0;
    logic [PHW-1:0]       b_in_ph = '0;
    logic [PW-1:0]        b_P = '0, b_pg = '0;
    logic signed [AW-1:0] b_ct = '0, b_at = '0;
    logic signed [EW-1:0] b_me;
    logic signed [39:0]   b_mm [N];
    logic signed [EW-1:0] b_ve_i [N];
    logic [VW-1:0]        b_vm_i [N];
    logic signed [GW-1:0] b_g [N];
    logic [WW-1:0]        b_ws = '0;
    logic [3:0]           b_wc [N];
    logic                 b_out_valid;
    logic [PHW-1:0]       b_out_ph;
    logic signed [39:0]   b_mm_o [N];
    logic signed [EW-1:0] b_me_o, b_ve_o [N];
    logic [VW-1:0]        b_vm_o [N];
    logic [WW-1:0]        b_ws_o;
    logic [3:0]           b_wc_o [N];
    logic signed [63:0]   b_dw_o [N], b_err_o [N];
    logic [4:0]           b_hot_o, b_inj_o;
    logic [5:0]           b_clip_o;
    logic                 b_eclip_o;

    opt_stream #(.MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .N8(N), .PHW(PHW), .R6(1'b1), .BIAS(1'b1)) u_b (
        .clk(clk), .clr(clr),
        .in_valid(b_in_valid), .in_ph(b_in_ph),
        .P(b_P), .pg(b_pg), .ct(b_ct), .at(b_at), .me(b_me),
        .mm(b_mm), .ve_i(b_ve_i), .vm_i(b_vm_i), .g(b_g), .ws(b_ws), .wc(b_wc),
        .out_valid(b_out_valid), .out_ph(b_out_ph),
        .mm_o(b_mm_o), .me_o(b_me_o), .ve_o(b_ve_o), .vm_o(b_vm_o), .ws_o(b_ws_o),
        .wc_o(b_wc_o), .dw_o(b_dw_o), .err_o(b_err_o),
        .hot_o(b_hot_o), .clip_o(b_clip_o), .inj_o(b_inj_o), .enc_clip_o(b_eclip_o));

    int r_isb [0:MAXR-1];
    int r_P [0:MAXR-1], r_eg [0:MAXR-1], r_ct [0:MAXR-1], r_at [0:MAXR-1], r_me [0:MAXR-1];
    int r_ws [0:MAXR-1], r_me_o [0:MAXR-1], r_ws_o [0:MAXR-1];
    longint r_mm [0:MAXR-1][0:B-1];
    longint r_vm [0:MAXR-1][0:B-1];
    longint r_ve [0:MAXR-1][0:B-1];
    longint r_g  [0:MAXR-1][0:B-1];
    longint r_wc [0:MAXR-1][0:B-1];
    longint r_mm_o [0:MAXR-1][0:B-1];
    longint r_vm_o [0:MAXR-1][0:B-1];
    longint r_ve_o [0:MAXR-1][0:B-1];
    longint r_wc_o [0:MAXR-1][0:B-1];
    longint r_dw [0:MAXR-1][0:B-1];
    longint r_err [0:MAXR-1][0:B-1];

    int w_row_idx [0:MAXR-1];
    int b_row_idx [0:MAXR-1];
    int nw = 0, nb = 0;

    int checks = 0, fails = 0;
    int w_got = 0, b_got = 0;
    int w_clips = 0, b_clips = 0;
    int w_first = -1, b_first = -1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 25) $display("FAIL: %s", msg);
        end
    endtask

    // ------------------------------------------------------------------ weight output monitor
    always @(posedge clk) begin : p_w_mon
        int r, h, base, l;
        longint v;
        if (!clr && w_out_valid) begin
            if (w_first < 0) w_first = cyc;
            if (w_got >= NB * nw) begin
                fails++;
                if (fails <= 25) $display("FAIL: weight extra output beat %0d", w_got);
            end else begin
                r = w_row_idx[w_got / NB];
                h = w_got % NB;
                base = h * N;
                chk((w_out_ph === PHW'(h)), $sformatf("weight row %0d beat %0d ph", r, h));
                chk(longint'(w_me_o) === longint'(r_me_o[r]), $sformatf("weight row %0d me %0d want %0d", r, longint'(w_me_o), r_me_o[r]));
                chk(longint'(w_ws_o) === longint'(r_ws_o[r]), $sformatf("weight row %0d ws %0d want %0d", r, longint'(w_ws_o), r_ws_o[r]));
                chk(w_hot_o === 5'd0 && w_clip_o === 6'd0 && w_inj_o === 5'd0,
                    $sformatf("weight row %0d counters hot %0d clip %0d inj %0d", r, w_hot_o, w_clip_o, w_inj_o));
                if (h == 0) w_clips += int'(w_eclip_o);
                for (l = 0; l < N; l++) begin
                    v = longint'(w_mm_o[l]);
                    chk(v === r_mm_o[r][base+l], $sformatf("weight row %0d half %0d l %0d mm %0d want %0d", r, h, l, v, r_mm_o[r][base+l]));
                    v = longint'(w_vm_o[l]);
                    chk(v === r_vm_o[r][base+l], $sformatf("weight row %0d half %0d l %0d vm %0d want %0d", r, h, l, v, r_vm_o[r][base+l]));
                    v = longint'(w_ve_o[l]);
                    chk(v === r_ve_o[r][base+l], $sformatf("weight row %0d half %0d l %0d ve %0d want %0d", r, h, l, v, r_ve_o[r][base+l]));
                    v = longint'(w_wc_o[l]);
                    chk(v === r_wc_o[r][base+l], $sformatf("weight row %0d half %0d l %0d wc %0d want %0d", r, h, l, v, r_wc_o[r][base+l]));
                    v = longint'(w_dw_o[l]);
                    chk(v === r_dw[r][base+l], $sformatf("weight row %0d half %0d l %0d dw %0d want %0d", r, h, l, v, r_dw[r][base+l]));
                    v = longint'(w_err_o[l]);
                    chk(v === r_err[r][base+l], $sformatf("weight row %0d half %0d l %0d err %0d want %0d", r, h, l, v, r_err[r][base+l]));
                end
            end
            w_got++;
        end
    end

    // ------------------------------------------------------------------ bias output monitor
    always @(posedge clk) begin : p_b_mon
        int r, h, base, l;
        longint v;
        if (!clr && b_out_valid) begin
            if (b_first < 0) b_first = cyc;
            if (b_got >= NB * nb) begin
                fails++;
                if (fails <= 25) $display("FAIL: bias extra output beat %0d", b_got);
            end else begin
                r = b_row_idx[b_got / NB];
                h = b_got % NB;
                base = h * N;
                chk((b_out_ph === PHW'(h)), $sformatf("bias row %0d beat %0d ph", r, h));
                chk(longint'(b_me_o) === longint'(r_me_o[r]), $sformatf("bias row %0d me %0d want %0d", r, longint'(b_me_o), r_me_o[r]));
                chk(longint'(b_ws_o) === longint'(r_ws_o[r]), $sformatf("bias row %0d ws %0d want %0d", r, longint'(b_ws_o), r_ws_o[r]));
                chk(b_hot_o === 5'd0 && b_clip_o === 6'd0 && b_inj_o === 5'd0,
                    $sformatf("bias row %0d counters hot %0d clip %0d inj %0d", r, b_hot_o, b_clip_o, b_inj_o));
                if (h == 0) b_clips += int'(b_eclip_o);
                for (l = 0; l < N; l++) begin
                    v = longint'(b_mm_o[l]);
                    chk(v === r_mm_o[r][base+l], $sformatf("bias row %0d half %0d l %0d mm %0d want %0d", r, h, l, v, r_mm_o[r][base+l]));
                    v = longint'(b_vm_o[l]);
                    chk(v === r_vm_o[r][base+l], $sformatf("bias row %0d half %0d l %0d vm %0d want %0d", r, h, l, v, r_vm_o[r][base+l]));
                    v = longint'(b_ve_o[l]);
                    chk(v === r_ve_o[r][base+l], $sformatf("bias row %0d half %0d l %0d ve %0d want %0d", r, h, l, v, r_ve_o[r][base+l]));
                    v = longint'(b_wc_o[l]);
                    chk(v === r_wc_o[r][base+l], $sformatf("bias row %0d half %0d l %0d wc %0d want %0d", r, h, l, v, r_wc_o[r][base+l]));
                    v = longint'(b_dw_o[l]);
                    chk(v === r_dw[r][base+l], $sformatf("bias row %0d half %0d l %0d dw %0d want %0d", r, h, l, v, r_dw[r][base+l]));
                end
            end
            b_got++;
        end
    end

    initial begin : p_main
        int fd, k, nrow, r, l, h, base;
        int wbeat, bbeat;
        int timeout;
        int prv_wgap, prv_bgap;

        fd = $fopen("tb/vec_optim_loop.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_optim_loop.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nrow);
        for (r = 0; r < nrow; r++) begin
            int isb, Pv, egv, ctv, atv, mev, wsv, me_o, ws_o;
            k = $fscanf(fd, "%d %d %d %d %d %d\n", isb, Pv, egv, ctv, atv, mev);
            k = $fscanf(fd, "%d\n", wsv);
            r_isb[r] = isb; r_P[r] = Pv; r_eg[r] = egv; r_ct[r] = ctv; r_at[r] = atv;
            r_me[r] = mev; r_ws[r] = wsv;
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_mm[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_vm[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_ve[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_g[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_wc[r][l]);
            k = $fscanf(fd, "%d\n", me_o);
            k = $fscanf(fd, "%d\n", ws_o);
            r_me_o[r] = me_o; r_ws_o[r] = ws_o;
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_mm_o[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_vm_o[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_ve_o[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_wc_o[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_dw[r][l]);
            for (l = 0; l < B; l++) k = $fscanf(fd, "%h", r_err[r][l]);
            if (isb == 1) begin b_row_idx[nb] = r; nb++; end
            else begin w_row_idx[nw] = r; nw++; end
        end
        $fclose(fd);

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        // ---------------- weight stream: eight beats per row, continuous
        for (wbeat = 0; wbeat < NB * nw; wbeat++) begin
            r = w_row_idx[wbeat / NB];
            h = wbeat % NB;
            base = h * N;
            w_P  = PW'(r_P[r]);
            w_pg = PW'(r_eg[r] + 68);
            w_ct = AW'(r_ct[r]);
            w_at = AW'(r_at[r]);
            w_me = EW'(r_me[r]);
            w_ws = WW'(r_ws[r]);
            for (l = 0; l < N; l++) begin
                w_mm[l]   = 16'(r_mm[r][base+l]);
                w_vm_i[l] = VW'(r_vm[r][base+l]);
                w_ve_i[l] = EW'(r_ve[r][base+l]);
                w_g[l]    = GW'(r_g[r][base+l]);
                w_wc[l]   = 4'(r_wc[r][base+l]);
            end
            w_in_valid = 1'b1;
            w_in_ph    = PHW'(h);
            @(negedge clk);
        end
        w_in_valid = 1'b0;
        @(negedge clk);

        // wait for weight drain
        timeout = 0;
        while (w_got < NB * nw && timeout < 4000) begin
            @(negedge clk);
            timeout++;
        end
        chk(w_got == NB * nw, $sformatf("weight beat count %0d want %0d", w_got, NB * nw));

        // ---------------- bias stream
        for (bbeat = 0; bbeat < NB * nb; bbeat++) begin
            r = b_row_idx[bbeat / NB];
            h = bbeat % NB;
            base = h * N;
            b_P  = PW'(r_P[r]);
            b_pg = PW'(r_eg[r] + 68);
            b_ct = AW'(r_ct[r]);
            b_at = AW'(r_at[r]);
            b_me = EW'(r_me[r]);
            b_ws = WW'(r_ws[r]);
            for (l = 0; l < N; l++) begin
                b_mm[l]   = 40'(r_mm[r][base+l]);
                b_vm_i[l] = VW'(r_vm[r][base+l]);
                b_ve_i[l] = EW'(r_ve[r][base+l]);
                b_g[l]    = GW'(r_g[r][base+l]);
                b_wc[l]   = 4'(r_wc[r][base+l]);
            end
            b_in_valid = 1'b1;
            b_in_ph    = PHW'(h);
            @(negedge clk);
        end
        b_in_valid = 1'b0;
        @(negedge clk);

        timeout = 0;
        while (b_got < NB * nb && timeout < 4000) begin
            @(negedge clk);
            timeout++;
        end
        chk(b_got == NB * nb, $sformatf("bias beat count %0d want %0d", b_got, NB * nb));

        if (fails == 0)
            $display(" PASS: opt_stream %0d checks, 0 failures, weight %0d beats bias %0d beats, clips %0d, out_first %0d/%0d",
                     checks, w_got, b_got, w_clips + b_clips, w_first, b_first);
        else
            $display("FAIL: opt_stream %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
