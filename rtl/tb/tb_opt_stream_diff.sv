`timescale 1ns/1ps

// tb_opt_stream_diff: differential check of opt_stream against golden opt_compact
// and the Python optimizer chain on legal fixed-point input rows.
//
// Each row is one 16-element weight block. The fixture tb/vec_opt_diff.txt holds
// inputs and Python outputs, including rows that reach the hot, step-clip and
// injection-clip counters. opt_compact runs the row sequentially; opt_stream
// receives the same row as eight continuous beats on eight consecutive clocks.

module tb_opt_stream_diff
  import fpg4_pkg::*;
();

    localparam int N8 = 2;
    localparam int NB = 8;
    localparam int PHW = 3;
    localparam int N  = 16;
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

    // ---------------- opt_compact reference (weight) ----------------
    logic                  c_start = 1'b0;
    logic [PW-1:0]         c_P = '0, c_pg = '0;
    logic signed [AW-1:0]  c_ct = '0, c_at = '0;
    logic signed [EW-1:0]  c_me = '0;
    logic signed [15:0]    c_mm [N];
    logic signed [EW-1:0]  c_ve_i [N];
    logic [VW-1:0]         c_vm_i [N];
    logic signed [GW-1:0]  c_g [N];
    logic [WW-1:0]         c_ws = '0;
    logic [3:0]            c_wc [N];
    logic signed [15:0]    c_mm_o [N];
    logic signed [EW-1:0]  c_me_o, c_ve_o [N];
    logic [VW-1:0]         c_vm_o [N];
    logic [WW-1:0]         c_ws_o;
    logic [3:0]            c_wc_o [N];
    logic signed [63:0]    c_dw_o [N], c_err_o [N];
    logic [4:0]            c_hot_o, c_inj_o;
    logic [5:0]            c_clip_o;
    logic                  c_eclip_o, c_busy, c_done;

    opt_compact #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                  .QUNITS(2), .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_ref (
        .clk(clk), .clr(clr),
        .start(c_start), .P(c_P), .pg(c_pg), .ct(c_ct), .at(c_at), .me(c_me),
        .mm(c_mm), .ve_i(c_ve_i), .vm_i(c_vm_i), .g(c_g), .ws(c_ws), .wc(c_wc), .seed_bus('0),
        .mm_o(c_mm_o), .me_o(c_me_o), .ve_o(c_ve_o), .vm_o(c_vm_o), .ws_o(c_ws_o),
        .wc_o(c_wc_o), .dw_o(c_dw_o), .err_o(c_err_o),
        .hot_o(c_hot_o), .clip_o(c_clip_o), .inj_o(c_inj_o), .enc_clip_o(c_eclip_o),
        .busy(c_busy), .done(c_done));

    // ---------------- opt_stream DUT (weight) ----------------
    logic                 w_in_valid = 1'b0;
    logic [PHW-1:0]       w_in_ph = '0;
    logic [PW-1:0]        w_P = '0, w_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic signed [EW-1:0] w_me = '0;
    logic signed [15:0]   w_mm [N8];
    logic signed [EW-1:0] w_ve_i [N8];
    logic [VW-1:0]        w_vm_i [N8];
    logic signed [GW-1:0] w_g [N8];
    logic [WW-1:0]        w_ws = '0;
    logic [3:0]           w_wc [N8];
    logic                 w_out_valid;
    logic [PHW-1:0]       w_out_ph;
    logic signed [15:0]   w_mm_o [N8];
    logic signed [EW-1:0] w_me_o, w_ve_o [N8];
    logic [VW-1:0]        w_vm_o [N8];
    logic [WW-1:0]        w_ws_o;
    logic [3:0]           w_wc_o [N8];
    logic signed [63:0]   w_dw_o [N8], w_err_o [N8];
    logic [4:0]           w_hot_o, w_inj_o;
    logic [5:0]           w_clip_o;
    logic                 w_eclip_o;

    opt_stream #(.MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .N8(N8), .PHW(PHW), .R6(1'b1), .BIAS(1'b0)) u_dut (
        .clk(clk), .clr(clr),
        .in_valid(w_in_valid), .in_ph(w_in_ph),
        .P(w_P), .pg(w_pg), .ct(w_ct), .at(w_at), .me(w_me),
        .mm(w_mm), .ve_i(w_ve_i), .vm_i(w_vm_i), .g(w_g), .ws(w_ws), .wc(w_wc),
        .out_valid(w_out_valid), .out_ph(w_out_ph),
        .mm_o(w_mm_o), .me_o(w_me_o), .ve_o(w_ve_o), .vm_o(w_vm_o), .ws_o(w_ws_o),
        .wc_o(w_wc_o), .dw_o(w_dw_o), .err_o(w_err_o),
        .hot_o(w_hot_o), .clip_o(w_clip_o), .inj_o(w_inj_o), .enc_clip_o(w_eclip_o));

    // ---------------- fixture rows ----------------
    int          nrow;
    longint      t_P [0:MAXR-1], t_eg [0:MAXR-1], t_ct [0:MAXR-1], t_at [0:MAXR-1], t_me [0:MAXR-1];
    longint      t_ws [0:MAXR-1];
    longint      t_mm [0:MAXR-1][0:N-1], t_vm [0:MAXR-1][0:N-1], t_ve [0:MAXR-1][0:N-1];
    longint      t_g  [0:MAXR-1][0:N-1], t_wc [0:MAXR-1][0:N-1];
    longint      e_mm [0:MAXR-1][0:N-1], e_me [0:MAXR-1], e_ve [0:MAXR-1][0:N-1];
    longint      e_vm [0:MAXR-1][0:N-1], e_wc [0:MAXR-1][0:N-1];
    longint      e_ws [0:MAXR-1];
    longint      e_dw [0:MAXR-1][0:N-1], e_err [0:MAXR-1][0:N-1];
    longint      e_hot [0:MAXR-1], e_clip [0:MAXR-1], e_inj [0:MAXR-1];

    // captured stream outputs
    logic signed [15:0]    s_mm [N];
    logic signed [EW-1:0]  s_me, s_ve [N];
    logic [VW-1:0]         s_vm [N];
    logic [WW-1:0]         s_ws;
    logic [3:0]            s_wc [N];
    logic signed [63:0]    s_dw [N], s_err [N];
    logic [4:0]            s_hot, s_inj;
    logic [5:0]            s_clip;
    logic                  s_eclip;

    int checks = 0, fails = 0;
    int hot_rows = 0, clip_rows = 0, inj_rows = 0;

    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 40) $display("FAIL: %s", msg);
        end
    endtask

    task automatic chk64(input longint got, input longint want, input string msg);
        checks++;
        if (got !== want) begin
            fails++;
            if (fails <= 40)
                $display("FAIL: %s got %0d want %0d", msg, got, want);
        end
    endtask

    // Load the input and Python expected values of one row into the live signals.
    task automatic load_row(input int r);
        c_P = PW'(t_P[r]); c_pg = PW'(t_eg[r] + 68);
        c_ct = AW'(t_ct[r]); c_at = AW'(t_at[r]); c_me = EW'(t_me[r]);
        w_P = PW'(t_P[r]); w_pg = PW'(t_eg[r] + 68);
        w_ct = AW'(t_ct[r]); w_at = AW'(t_at[r]); w_me = EW'(t_me[r]);
        c_ws = WW'(t_ws[r]); w_ws = WW'(t_ws[r]);
        for (int i = 0; i < N; i++) begin
            c_mm[i] = 16'(t_mm[r][i]); c_ve_i[i] = EW'(t_ve[r][i]);
            c_vm_i[i] = VW'(t_vm[r][i]); c_g[i] = GW'(t_g[r][i]); c_wc[i] = 4'(t_wc[r][i]);
        end
    endtask

    task automatic run_row(input int r);
        int h, l, timeout, got_beats;

        @(negedge clk);
        load_row(r);
        // Pulse the golden reference start.
        c_start = 1'b1;
        @(negedge clk);
        c_start = 1'b0;

        // Feed the block as eight continuous beats.
        for (h = 0; h < NB; h++) begin
            w_in_valid = 1'b1;
            w_in_ph = PHW'(h);
            for (l = 0; l < N8; l++) begin
                w_mm[l]   = 16'(t_mm[r][h*N8 + l]);
                w_ve_i[l] = EW'(t_ve[r][h*N8 + l]);
                w_vm_i[l] = VW'(t_vm[r][h*N8 + l]);
                w_g[l]    = GW'(t_g[r][h*N8 + l]);
                w_wc[l]   = 4'(t_wc[r][h*N8 + l]);
            end
            @(negedge clk);
        end
        w_in_valid = 1'b0;

        // Capture the eight output beats.
        got_beats = 0;
        timeout = 0;
        while (got_beats < NB && timeout < 2000) begin
            if (w_out_valid) begin
                chk(w_out_ph === PHW'(got_beats),
                    $sformatf("row %0d output beat %0d phase %0d", r, got_beats, w_out_ph));
                if (got_beats == 0) begin
                    s_me = w_me_o; s_ws = w_ws_o; s_hot = w_hot_o;
                    s_clip = w_clip_o; s_inj = w_inj_o; s_eclip = w_eclip_o;
                end
                for (l = 0; l < N8; l++) begin
                    s_mm[got_beats*N8 + l] = w_mm_o[l];
                    s_ve[got_beats*N8 + l] = w_ve_o[l];
                    s_vm[got_beats*N8 + l] = w_vm_o[l];
                    s_wc[got_beats*N8 + l] = w_wc_o[l];
                    s_dw[got_beats*N8 + l] = w_dw_o[l];
                    s_err[got_beats*N8 + l] = w_err_o[l];
                end
                got_beats++;
            end
            @(negedge clk);
            timeout++;
        end
        chk(got_beats == NB, $sformatf("row %0d got %0d output beats", r, got_beats));

        // Wait for the reference to finish.
        timeout = 0;
        while (c_done !== 1'b1 && timeout < 400000) begin
            @(negedge clk);
            timeout++;
        end
        chk(c_done === 1'b1, $sformatf("row %0d reference timeout", r));

        // Compare both implementations against Python.
        chk64(longint'(s_me), e_me[r], $sformatf("row %0d stream me", r));
        chk64(longint'(c_me_o), e_me[r], $sformatf("row %0d ref me", r));
        chk64(longint'(s_ws), e_ws[r], $sformatf("row %0d stream ws", r));
        chk64(longint'(c_ws_o), e_ws[r], $sformatf("row %0d ref ws", r));
        chk64(longint'(s_hot), e_hot[r], $sformatf("row %0d stream hot", r));
        chk64(longint'(c_hot_o), e_hot[r], $sformatf("row %0d ref hot", r));
        chk64(longint'(s_clip), e_clip[r], $sformatf("row %0d stream clip", r));
        chk64(longint'(c_clip_o), e_clip[r], $sformatf("row %0d ref clip", r));
        chk64(longint'(s_inj), e_inj[r], $sformatf("row %0d stream inj", r));
        chk64(longint'(c_inj_o), e_inj[r], $sformatf("row %0d ref inj", r));
        chk(s_eclip === c_eclip_o, $sformatf("row %0d enc_clip stream %0b ref %0b", r, s_eclip, c_eclip_o));

        if (e_hot[r] != 0) hot_rows++;
        if (e_clip[r] != 0) clip_rows++;
        if (e_inj[r] != 0) inj_rows++;

        for (int i = 0; i < N; i++) begin
            chk64(longint'(s_mm[i]), e_mm[r][i], $sformatf("row %0d lane %0d stream mm", r, i));
            chk64(longint'(c_mm_o[i]), e_mm[r][i], $sformatf("row %0d lane %0d ref mm", r, i));
            chk64(longint'(s_ve[i]), e_ve[r][i], $sformatf("row %0d lane %0d stream ve", r, i));
            chk64(longint'(c_ve_o[i]), e_ve[r][i], $sformatf("row %0d lane %0d ref ve", r, i));
            chk64(longint'(s_vm[i]), e_vm[r][i], $sformatf("row %0d lane %0d stream vm", r, i));
            chk64(longint'(c_vm_o[i]), e_vm[r][i], $sformatf("row %0d lane %0d ref vm", r, i));
            chk64(longint'(s_wc[i]), e_wc[r][i], $sformatf("row %0d lane %0d stream wc", r, i));
            chk64(longint'(c_wc_o[i]), e_wc[r][i], $sformatf("row %0d lane %0d ref wc", r, i));
            chk64(longint'(s_dw[i]), e_dw[r][i], $sformatf("row %0d lane %0d stream dw", r, i));
            chk64(longint'(c_dw_o[i]), e_dw[r][i], $sformatf("row %0d lane %0d ref dw", r, i));
            chk64(longint'(s_err[i]), e_err[r][i], $sformatf("row %0d lane %0d stream err", r, i));
            chk64(longint'(c_err_o[i]), e_err[r][i], $sformatf("row %0d lane %0d ref err", r, i));
        end
        @(negedge clk);
    endtask

    initial begin : p_main
        int fd, k, r, i, isb;
        int Pv, egv, mev, wsv, meo, wso, hv, cv, iv;
        longint ctv, atv;

        fd = $fopen("tb/vec_opt_diff.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_opt_diff.txt");
            $fatal;
        end
        k = $fscanf(fd, "%d\n", nrow);
        if (nrow > MAXR) begin
            $display("FAIL: fixture has %0d rows, more than %0d", nrow, MAXR);
            $fatal;
        end
        for (r = 0; r < nrow; r++) begin
            k = $fscanf(fd, "%d %d %d %d %d %d\n", isb, Pv, egv, ctv, atv, mev);
            k = $fscanf(fd, "%d\n", wsv);
            t_P[r] = Pv; t_eg[r] = egv; t_ct[r] = ctv; t_at[r] = atv;
            t_me[r] = mev; t_ws[r] = wsv;
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", t_mm[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", t_vm[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", t_ve[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", t_g[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", t_wc[r][i]);
            k = $fscanf(fd, "%d\n", meo);
            k = $fscanf(fd, "%d\n", wso);
            e_me[r] = meo; e_ws[r] = wso;
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_mm[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_vm[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_ve[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_wc[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_dw[r][i]);
            for (i = 0; i < N; i++) k = $fscanf(fd, "%h", e_err[r][i]);
            k = $fscanf(fd, "%d %d %d\n", hv, cv, iv);
            e_hot[r] = hv; e_clip[r] = cv; e_inj[r] = iv;
        end
        $fclose(fd);

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        for (r = 0; r < nrow; r++) run_row(r);

        $display("NOTE opt_stream_diff rows %0d, hot rows %0d, clip rows %0d, inj rows %0d",
                 nrow, hot_rows, clip_rows, inj_rows);
        if (fails == 0)
            $display(" PASS: opt_stream_diff %0d checks, %0d rows, 0 failures",
                     checks, nrow);
        else
            $display("FAIL: opt_stream_diff %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
