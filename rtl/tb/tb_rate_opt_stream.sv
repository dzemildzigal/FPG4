`timescale 1ns/1ps

// tb_rate_opt_stream: continuous beat-rate and value check of the streaming optimizer.
// One beat per clock, two elements per beat, eight beats per 16-element block.
// Both the weight (MW=16, BIAS=0) and bias (MW=40, BIAS=1) instances run at the same time.
// The input is the 24-row optimizer fixture repeated continuously, so every output beat is
// checked against the fixture while the port stays at one beat per clock.
// For BIAS=0 (weight) ws_o/wc_o are the store encoder scale and codes.
// For BIAS=1 (bias) ws_o/wc_o echo the input scale and codes.

module tb_rate_opt_stream
  import fpg4_pkg::*;
();

    localparam int N8 = 2;
    localparam int NB = 8;
    localparam int PHW = 3;
    localparam int VW = 40;
    localparam int EW = 11;
    localparam int GW = 48;
    localparam int PW = 7;
    localparam int WW = 8;
    localparam int AW = 48;
    localparam int N  = 10000;
    localparam int B  = 16;
    localparam int MAXR = 64;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;

    logic                 w_in_valid = 1'b0;
    logic [PHW-1:0]       w_in_ph = '0;
    logic [PW-1:0]        w_P = 7'd32, w_pg = 7'd68;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic signed [EW-1:0] w_me = '0;
    logic signed [15:0]   w_mm [N8];
    logic signed [EW-1:0] w_ve_i [N8];
    logic [VW-1:0]        w_vm_i [N8];
    logic signed [GW-1:0] w_g [N8];
    logic [WW-1:0]        w_ws = 8'd100;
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
                 .N8(N8), .PHW(PHW), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr),
        .in_valid(w_in_valid), .in_ph(w_in_ph),
        .P(w_P), .pg(w_pg), .ct(w_ct), .at(w_at), .me(w_me),
        .mm(w_mm), .ve_i(w_ve_i), .vm_i(w_vm_i), .g(w_g), .ws(w_ws), .wc(w_wc),
        .out_valid(w_out_valid), .out_ph(w_out_ph),
        .mm_o(w_mm_o), .me_o(w_me_o), .ve_o(w_ve_o), .vm_o(w_vm_o), .ws_o(w_ws_o),
        .wc_o(w_wc_o), .dw_o(w_dw_o), .err_o(w_err_o),
        .hot_o(w_hot_o), .clip_o(w_clip_o), .inj_o(w_inj_o), .enc_clip_o(w_eclip_o));

    logic                 b_in_valid = 1'b0;
    logic [PHW-1:0]       b_in_ph = '0;
    logic [PW-1:0]        b_P = 7'd32, b_pg = 7'd68;
    logic signed [AW-1:0] b_ct = '0, b_at = '0;
    logic signed [EW-1:0] b_me = '0;
    logic signed [39:0]   b_mm [N8];
    logic signed [EW-1:0] b_ve_i [N8];
    logic [VW-1:0]        b_vm_i [N8];
    logic signed [GW-1:0] b_g [N8];
    logic [WW-1:0]        b_ws = 8'd100;
    logic [3:0]           b_wc [N8];
    logic                 b_out_valid;
    logic [PHW-1:0]       b_out_ph;
    logic signed [39:0]   b_mm_o [N8];
    logic signed [EW-1:0] b_me_o, b_ve_o [N8];
    logic [VW-1:0]        b_vm_o [N8];
    logic [WW-1:0]        b_ws_o;
    logic [3:0]           b_wc_o [N8];
    logic signed [63:0]   b_dw_o [N8], b_err_o [N8];
    logic [4:0]           b_hot_o, b_inj_o;
    logic [5:0]           b_clip_o;
    logic                 b_eclip_o;

    opt_stream #(.MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .N8(N8), .PHW(PHW), .R6(1'b1), .BIAS(1'b1)) u_b (
        .clk(clk), .clr(clr),
        .in_valid(b_in_valid), .in_ph(b_in_ph),
        .P(b_P), .pg(b_pg), .ct(b_ct), .at(b_at), .me(b_me),
        .mm(b_mm), .ve_i(b_ve_i), .vm_i(b_vm_i), .g(b_g), .ws(b_ws), .wc(b_wc),
        .out_valid(b_out_valid), .out_ph(b_out_ph),
        .mm_o(b_mm_o), .me_o(b_me_o), .ve_o(b_ve_o), .vm_o(b_vm_o), .ws_o(b_ws_o),
        .wc_o(b_wc_o), .dw_o(b_dw_o), .err_o(b_err_o),
        .hot_o(b_hot_o), .clip_o(b_clip_o), .inj_o(b_inj_o), .enc_clip_o(b_eclip_o));

    // Fixture rows, same format as tb_opt_stream.
    int r_isb [0:MAXR-1], r_P [0:MAXR-1], r_eg [0:MAXR-1], r_ct [0:MAXR-1];
    int r_at [0:MAXR-1], r_me [0:MAXR-1], r_ws [0:MAXR-1];
    int r_me_o [0:MAXR-1], r_ws_o [0:MAXR-1];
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
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            if (fails <= 12) $display("FAIL: %s", msg);
        end
    endtask

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int w_beats = 0, b_beats = 0;
    int w_first = -1, w_last = -1, b_first = -1, b_last = -1;
    int w_val_err = 0, b_val_err = 0;
    int w_cnt_err = 0, b_cnt_err = 0;
    int w_ph_err = 0, b_ph_err = 0;
    int w_clips = 0, b_clips = 0;

    task automatic w_bad(input string what, input longint got, input longint want);
        w_val_err++;
        if (w_val_err <= 8) $display("FAIL: weight beat %0d %s got %0d want %0d",
                                     w_beats, what, got, want);
    endtask
    task automatic b_bad(input string what, input longint got, input longint want);
        b_val_err++;
        if (b_val_err <= 8) $display("FAIL: bias beat %0d %s got %0d want %0d",
                                     b_beats, what, got, want);
    endtask

    always @(posedge clk) begin : p_w_rate
        int r, h, base, l;
        longint v;
        if (!clr && w_out_valid) begin
            if (w_beats == 0) w_first <= cyc;
            w_last <= cyc;
            if (w_out_ph !== PHW'(w_beats & (NB - 1))) w_ph_err <= w_ph_err + 1;
            r = w_row_idx[(w_beats / NB) % nw];
            h = w_beats % NB;
            base = h * N8;
            if (longint'(w_me_o) !== longint'(r_me_o[r]))
                w_bad("me", longint'(w_me_o), longint'(r_me_o[r]));
            if (longint'(w_ws_o) !== longint'(r_ws_o[r]))
                w_bad("ws", longint'(w_ws_o), longint'(r_ws_o[r]));
            if (w_hot_o !== 0 || w_clip_o !== 0 || w_inj_o !== 0)
                w_cnt_err <= w_cnt_err + 1;
            if (h == 0) w_clips <= w_clips + int'(w_eclip_o);
            for (l = 0; l < N8; l++) begin
                v = longint'(w_mm_o[l]);
                if (v !== r_mm_o[r][base+l]) w_bad("mm", v, r_mm_o[r][base+l]);
                v = longint'(w_vm_o[l]);
                if (v !== r_vm_o[r][base+l]) w_bad("vm", v, r_vm_o[r][base+l]);
                v = longint'(w_ve_o[l]);
                if (v !== r_ve_o[r][base+l]) w_bad("ve", v, r_ve_o[r][base+l]);
                v = longint'(w_wc_o[l]);
                if (v !== r_wc_o[r][base+l]) w_bad("wc", v, r_wc_o[r][base+l]);
                v = longint'(w_dw_o[l]);
                if (v !== r_dw[r][base+l]) w_bad("dw", v, r_dw[r][base+l]);
                v = longint'(w_err_o[l]);
                if (v !== r_err[r][base+l]) w_bad("err", v, r_err[r][base+l]);
            end
            w_beats <= w_beats + 1;
        end
    end

    always @(posedge clk) begin : p_b_rate
        int r, h, base, l;
        longint v;
        if (!clr && b_out_valid) begin
            if (b_beats == 0) b_first <= cyc;
            b_last <= cyc;
            if (b_out_ph !== PHW'(b_beats & (NB - 1))) b_ph_err <= b_ph_err + 1;
            r = b_row_idx[(b_beats / NB) % nb];
            h = b_beats % NB;
            base = h * N8;
            if (longint'(b_me_o) !== longint'(r_me_o[r]))
                b_bad("me", longint'(b_me_o), longint'(r_me_o[r]));
            if (longint'(b_ws_o) !== longint'(r_ws_o[r]))
                b_bad("ws", longint'(b_ws_o), longint'(r_ws_o[r]));
            if (b_hot_o !== 0 || b_clip_o !== 0 || b_inj_o !== 0)
                b_cnt_err <= b_cnt_err + 1;
            if (h == 0) b_clips <= b_clips + int'(b_eclip_o);
            for (l = 0; l < N8; l++) begin
                v = longint'(b_mm_o[l]);
                if (v !== r_mm_o[r][base+l]) b_bad("mm", v, r_mm_o[r][base+l]);
                v = longint'(b_vm_o[l]);
                if (v !== r_vm_o[r][base+l]) b_bad("vm", v, r_vm_o[r][base+l]);
                v = longint'(b_ve_o[l]);
                if (v !== r_ve_o[r][base+l]) b_bad("ve", v, r_ve_o[r][base+l]);
                v = longint'(b_wc_o[l]);
                if (v !== r_wc_o[r][base+l]) b_bad("wc", v, r_wc_o[r][base+l]);
                v = longint'(b_dw_o[l]);
                if (v !== r_dw[r][base+l]) b_bad("dw", v, r_dw[r][base+l]);
            end
            b_beats <= b_beats + 1;
        end
    end

    initial begin : p_main
        int fd, k, nrow, r, l;
        int sent;
        int span_w, span_b, gaps_w, gaps_b;
        real bw_w, bw_b, bpc_w, bpc_b, gbps_w, gbps_b;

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

        repeat (3) @(posedge clk);
        @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        sent = 0;
        while (sent < N) begin
            int rw, rb, hw, hb, bw, bb;
            rw = w_row_idx[(sent / NB) % nw];
            rb = b_row_idx[(sent / NB) % nb];
            hw = sent % NB;
            hb = sent % NB;
            bw = hw * N8;
            bb = hb * N8;
            w_P  = PW'(r_P[rw]);
            w_pg = PW'(r_eg[rw] + 68);
            w_ct = AW'(r_ct[rw]);
            w_at = AW'(r_at[rw]);
            w_me = EW'(r_me[rw]);
            w_ws = WW'(r_ws[rw]);
            b_P  = PW'(r_P[rb]);
            b_pg = PW'(r_eg[rb] + 68);
            b_ct = AW'(r_ct[rb]);
            b_at = AW'(r_at[rb]);
            b_me = EW'(r_me[rb]);
            b_ws = WW'(r_ws[rb]);
            for (l = 0; l < N8; l++) begin
                w_mm[l]   = 16'(r_mm[rw][bw+l]);
                w_vm_i[l] = VW'(r_vm[rw][bw+l]);
                w_ve_i[l] = EW'(r_ve[rw][bw+l]);
                w_g[l]    = GW'(r_g[rw][bw+l]);
                w_wc[l]   = 4'(r_wc[rw][bw+l]);
                b_mm[l]   = 40'(r_mm[rb][bb+l]);
                b_vm_i[l] = VW'(r_vm[rb][bb+l]);
                b_ve_i[l] = EW'(r_ve[rb][bb+l]);
                b_g[l]    = GW'(r_g[rb][bb+l]);
                b_wc[l]   = 4'(r_wc[rb][bb+l]);
            end
            w_in_valid = 1'b1;
            b_in_valid = 1'b1;
            w_in_ph = PHW'(hw);
            b_in_ph = PHW'(hb);
            @(negedge clk);
            sent++;
        end
        w_in_valid = 1'b0;
        b_in_valid = 1'b0;

        begin : wait_out
            int w;
            w = 0;
            while (((w_beats < N) || (b_beats < N)) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end
        @(negedge clk);

        chk(w_beats == N, $sformatf("weight output beats %0d want %0d", w_beats, N));
        chk(b_beats == N, $sformatf("bias output beats %0d want %0d", b_beats, N));
        chk(w_ph_err == 0, $sformatf("weight phase errors %0d", w_ph_err));
        chk(b_ph_err == 0, $sformatf("bias phase errors %0d", b_ph_err));
        chk(w_val_err == 0, $sformatf("weight value errors %0d (ws, wc, outputs)", w_val_err));
        chk(b_val_err == 0, $sformatf("bias value errors %0d (ws, wc, outputs)", b_val_err));
        chk(w_cnt_err == 0, $sformatf("weight hot/clip/inj counter errors %0d", w_cnt_err));
        chk(b_cnt_err == 0, $sformatf("bias hot/clip/inj counter errors %0d", b_cnt_err));

        span_w = w_last - w_first + 1;
        span_b = b_last - b_first + 1;
        gaps_w = span_w - w_beats;
        gaps_b = span_b - b_beats;
        chk(gaps_w == 0, $sformatf("weight output gaps %0d", gaps_w));
        chk(gaps_b == 0, $sformatf("bias output gaps %0d", gaps_b));

        // weight output record: mm_o 8*16, me_o 11, ve_o 8*11, vm_o 8*40, ws_o 8,
        // wc_o 8*4, dw_o 8*64, err_o 8*64, hot 5, clip 6, inj 5, enc_clip 1, ph 1
        bw_w = 437.0;
        // bias output record: mm_o 8*40 instead of 8*16
        bw_b = 485.0;
        bpc_w = (span_w > 0) ? (bw_w / 8.0) * (real'(w_beats) / real'(span_w)) : 0.0;
        bpc_b = (span_b > 0) ? (bw_b / 8.0) * (real'(b_beats) / real'(span_b)) : 0.0;
        gbps_w = bpc_w * 0.25;
        gbps_b = bpc_b * 0.25;

        $display("RATE opt_stream weight width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 437, w_beats, span_w, gaps_w, bpc_w, gbps_w);
        $display("RATE opt_stream bias width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 485, b_beats, span_b, gaps_b, bpc_b, gbps_b);
        $display("NOTE opt_stream: one beat per clock, %0d elements per beat, eight beats per block; weight latency %0d clocks, bias latency %0d clocks",
                 N8, w_first - 5, b_first - 5);

        if (fails == 0)
            $display(" PASS: rate_opt_stream %0d checks, weight %0d beats, bias %0d beats, clips %0d",
                     checks, w_beats, b_beats, w_clips + b_clips);
        else
            $display("FAIL: rate_opt_stream %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
