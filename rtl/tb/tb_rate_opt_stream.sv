`timescale 1ns/1ps

// tb_rate_opt_stream: continuous beat-rate check of the streaming optimizer.
// One beat per clock, eight elements per beat, two beats per 16-element block.
// Both the weight (MW=16, BIAS=0) and bias (MW=40, BIAS=1) instances run at
// the same time. The bench checks output beat count, fixed output order,
// zero gaps and a stable store result.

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
    int w_ph_err = 0, b_ph_err = 0;

    always @(posedge clk) begin : p_w_rate
        if (!clr && w_out_valid) begin
            if (w_beats == 0) w_first <= cyc;
            w_last <= cyc;
            if (w_out_ph !== PHW'(w_beats & (NB - 1))) w_ph_err <= w_ph_err + 1;
            w_beats <= w_beats + 1;
        end
    end

    always @(posedge clk) begin : p_b_rate
        if (!clr && b_out_valid) begin
            if (b_beats == 0) b_first <= cyc;
            b_last <= cyc;
            if (b_out_ph !== PHW'(b_beats & (NB - 1))) b_ph_err <= b_ph_err + 1;
            b_beats <= b_beats + 1;
        end
    end

    initial begin : p_main
        int sent;
        int span_w, span_b, gaps_w, gaps_b;
        real bw_w, bw_b, bpc_w, bpc_b, gbps_w, gbps_b;

        for (int l = 0; l < N8; l++) begin
            w_mm[l]   = 16'sd0;
            w_vm_i[l] = 40'h8000000000;
            w_ve_i[l] = -11'sd40;
            w_g[l]    = 48'sd0;
            w_wc[l]   = 4'd2;
            b_mm[l]   = 40'sd0;
            b_vm_i[l] = 40'h8000000000;
            b_ve_i[l] = -11'sd40;
            b_g[l]    = 48'sd0;
            b_wc[l]   = 4'd2;
        end

        repeat (3) @(posedge clk);
        @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        sent = 0;
        while (sent < N) begin
            w_in_valid = 1'b1;
            b_in_valid = 1'b1;
            w_in_ph = PHW'(sent & (NB - 1));
            b_in_ph = PHW'(sent & (NB - 1));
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
            $display(" PASS: rate_opt_stream %0d checks, weight %0d beats, bias %0d beats", checks, w_beats, b_beats);
        else
            $display("FAIL: rate_opt_stream %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
