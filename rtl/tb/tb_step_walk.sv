`timescale 1ns/1ps

// tb_step_walk: a WHOLE TENSOR, walked, and the memory after the walk compared against Python's tensor.
//
// The difference from `tb_optim_loop` is the question. That bench asked whether one block's chain is right. This one
// asks whether the WALK is right: every block visited once, at its own address, and the state memory afterwards equal to
// the tensor `train_step` produced. A walk that skipped a block, wrote one twice, or wrote the wrong record to the wrong
// address would pass every per-block check and be wrong here.
//
// THE MEMORY IS BEHAVIOURAL AND IT ANSWERS ONE CLOCK LATE, like a block RAM. The walk puts out an address, the bench
// returns that record registered, so the walk never holds a combinational path from a memory output.
//
// EVERY ELEMENT IS HELD AS A WORD AND COMPARED UNDER A MASK. A record's elements have the design's own width - sixteen
// bits of momentum for a weight, forty for a bias, eleven of exponent, four of code - and a word is wider than all of
// them. The mask says which bits the record owns, so nothing depends on how a narrow value was extended.
//
// TWO TENSORS. Layer one's 64 x 64 weight is four blocks by sixty-four columns, two hundred and fifty-six blocks; its
// bias column is four. The bias runs the same walk with `BIAS=1` and its momentum at forty bits.

module tb_step_walk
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
    localparam int NW = 256;
    localparam int NB = 4;

    // record index inside a block's memory
    localparam int R_MM = 0, R_VM = 1, R_VE = 2, R_WC = 3, R_G = 4, R_DW = 5, R_ERR = 6;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] t16[N];

    logic [63:0] wmem[NW][7][N], wexp[NW][6][N];
    logic signed [EW-1:0] wme[NW], wme_e[NW];
    logic [WW-1:0] wws[NW], wws_e[NW];

    logic [63:0] bmem[NB][7][N], bexp[NB][6][N];
    logic signed [EW-1:0] bme[NB], bme_e[NB];
    logic [WW-1:0] bws[NB], bws_e[NB];

    // ---------------------------------------------------------------- the weight walk
    logic         w_start = 1'b0, w_busy, w_done;
    logic [31:0]  w_nblk = 32'd256, w_nwalk;
    logic [PW-1:0] w_P = '0, w_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic         w_rd_en, w_wr_en;
    logic [31:0]  w_rd_addr, w_wr_addr;
    logic signed [EW-1:0] w_wr_me;
    logic [WW-1:0] w_wr_ws;
    logic [N*16-1:0] w_wr_mm;
    logic [N*VW-1:0] w_wr_vm;
    logic [N*EW-1:0] w_wr_ve;
    logic [N*4-1:0]  w_wr_wc;
    logic [N*64-1:0] w_dw, w_err;
    logic [15:0]     w_hot, w_clip, w_inj;

    logic [N*16-1:0] w_rd_mm, w_rd_mm_q;
    logic [N*VW-1:0] w_rd_vm, w_rd_vm_q;
    logic [N*EW-1:0] w_rd_ve, w_rd_ve_q;
    logic [N*4-1:0]  w_rd_wc, w_rd_wc_q;
    logic [N*GW-1:0] w_rd_g, w_rd_g_q;
    logic signed [EW-1:0] w_rd_me, w_rd_me_q;
    logic [WW-1:0]   w_rd_ws, w_rd_ws_q;

    always_comb begin
        w_rd_mm = '0;
        w_rd_vm = '0;
        w_rd_ve = '0;
        w_rd_wc = '0;
        w_rd_g  = '0;
        w_rd_me = '0;
        w_rd_ws = '0;
        if (w_rd_addr < 32'(NW)) begin
            for (int i = 0; i < N; i++) begin
                w_rd_mm[i*16 +: 16] = wmem[w_rd_addr][R_MM][i][15:0];
                w_rd_vm[i*VW +: VW] = wmem[w_rd_addr][R_VM][i][VW-1:0];
                w_rd_ve[i*EW +: EW] = wmem[w_rd_addr][R_VE][i][EW-1:0];
                w_rd_wc[i*4  +: 4]  = wmem[w_rd_addr][R_WC][i][3:0];
                w_rd_g[i*GW +: GW]  = wmem[w_rd_addr][R_G][i][GW-1:0];
            end
            w_rd_me = wme[w_rd_addr];
            w_rd_ws = wws[w_rd_addr];
        end
    end

    always_ff @(posedge clk) begin
        w_rd_mm_q <= w_rd_mm;
        w_rd_vm_q <= w_rd_vm;
        w_rd_ve_q <= w_rd_ve;
        w_rd_wc_q <= w_rd_wc;
        w_rd_g_q  <= w_rd_g;
        w_rd_me_q <= w_rd_me;
        w_rd_ws_q <= w_rd_ws;
        if (w_wr_en && w_wr_addr < 32'(NW)) begin
            for (int i = 0; i < N; i++) begin
                wmem[w_wr_addr][R_MM][i]  <= {48'd0, w_wr_mm[i*16 +: 16]};
                wmem[w_wr_addr][R_VM][i]  <= {24'd0, w_wr_vm[i*VW +: VW]};
                wmem[w_wr_addr][R_VE][i]  <= {53'd0, w_wr_ve[i*EW +: EW]};
                wmem[w_wr_addr][R_WC][i]  <= {60'd0, w_wr_wc[i*4 +: 4]};
                wmem[w_wr_addr][R_DW][i]  <= w_dw[i*64 +: 64];
                wmem[w_wr_addr][R_ERR][i] <= w_err[i*64 +: 64];
            end
            wme[w_wr_addr] <= w_wr_me;
            wws[w_wr_addr] <= w_wr_ws;
        end
    end

    step_walk #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
                .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr), .start(w_start), .nblk(w_nblk), .P(w_P), .pg(w_pg), .ct(w_ct), .at_in(w_at),
        .seed_bus('0),
        .rd_en(w_rd_en), .rd_addr(w_rd_addr), .rd_mm(w_rd_mm_q), .rd_me(w_rd_me_q), .rd_vm(w_rd_vm_q),
        .rd_ve(w_rd_ve_q), .rd_ws(w_rd_ws_q), .rd_wc(w_rd_wc_q), .rd_g(w_rd_g_q),
        .wr_en(w_wr_en), .wr_addr(w_wr_addr), .wr_mm(w_wr_mm), .wr_me(w_wr_me), .wr_vm(w_wr_vm),
        .wr_ve(w_wr_ve), .wr_ws(w_wr_ws), .wr_wc(w_wr_wc), .dw_o(w_dw), .err_o(w_err),
        .nwalk(w_nwalk), .hot_o(w_hot), .clip_o(w_clip), .inj_o(w_inj), .busy(w_busy), .done(w_done));

    // ---------------------------------------------------------------- the bias walk
    logic         b_start = 1'b0, b_busy, b_done;
    logic [31:0]  b_nblk = 32'd4, b_nwalk;
    logic [PW-1:0] b_P = '0, b_pg = '0;
    logic signed [AW-1:0] b_ct = '0, b_at = '0;
    logic         b_rd_en, b_wr_en;
    logic [31:0]  b_rd_addr, b_wr_addr;
    logic signed [EW-1:0] b_wr_me;
    logic [WW-1:0] b_wr_ws;
    logic [N*40-1:0] b_wr_mm;
    logic [N*VW-1:0] b_wr_vm;
    logic [N*EW-1:0] b_wr_ve;
    logic [N*4-1:0]  b_wr_wc;
    logic [N*64-1:0] b_dw, b_err;
    logic [15:0]     b_hot, b_clip, b_inj;

    logic [N*40-1:0] b_rd_mm, b_rd_mm_q;
    logic [N*VW-1:0] b_rd_vm, b_rd_vm_q;
    logic [N*EW-1:0] b_rd_ve, b_rd_ve_q;
    logic [N*4-1:0]  b_rd_wc, b_rd_wc_q;
    logic [N*GW-1:0] b_rd_g, b_rd_g_q;
    logic signed [EW-1:0] b_rd_me, b_rd_me_q;
    logic [WW-1:0]   b_rd_ws, b_rd_ws_q;

    always_comb begin
        b_rd_mm = '0;
        b_rd_vm = '0;
        b_rd_ve = '0;
        b_rd_wc = '0;
        b_rd_g  = '0;
        b_rd_me = '0;
        b_rd_ws = '0;
        if (b_rd_addr < 32'(NB)) begin
            for (int i = 0; i < N; i++) begin
                b_rd_mm[i*40 +: 40] = bmem[b_rd_addr][R_MM][i][39:0];
                b_rd_vm[i*VW +: VW] = bmem[b_rd_addr][R_VM][i][VW-1:0];
                b_rd_ve[i*EW +: EW] = bmem[b_rd_addr][R_VE][i][EW-1:0];
                b_rd_wc[i*4  +: 4]  = bmem[b_rd_addr][R_WC][i][3:0];
                b_rd_g[i*GW +: GW]  = bmem[b_rd_addr][R_G][i][GW-1:0];
            end
            b_rd_me = bme[b_rd_addr];
            b_rd_ws = bws[b_rd_addr];
        end
    end

    always_ff @(posedge clk) begin
        b_rd_mm_q <= b_rd_mm;
        b_rd_vm_q <= b_rd_vm;
        b_rd_ve_q <= b_rd_ve;
        b_rd_wc_q <= b_rd_wc;
        b_rd_g_q  <= b_rd_g;
        b_rd_me_q <= b_rd_me;
        b_rd_ws_q <= b_rd_ws;
        if (b_wr_en && b_wr_addr < 32'(NB)) begin
            for (int i = 0; i < N; i++) begin
                bmem[b_wr_addr][R_MM][i]  <= {24'd0, b_wr_mm[i*40 +: 40]};
                bmem[b_wr_addr][R_VM][i]  <= {24'd0, b_wr_vm[i*VW +: VW]};
                bmem[b_wr_addr][R_VE][i]  <= {53'd0, b_wr_ve[i*EW +: EW]};
                bmem[b_wr_addr][R_WC][i]  <= {60'd0, b_wr_wc[i*4 +: 4]};
                bmem[b_wr_addr][R_DW][i]  <= b_dw[i*64 +: 64];
                bmem[b_wr_addr][R_ERR][i] <= b_err[i*64 +: 64];
            end
            bme[b_wr_addr] <= b_wr_me;
            bws[b_wr_addr] <= b_wr_ws;
        end
    end

    step_walk #(.N(N), .MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
                .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1)) u_b (
        .clk(clk), .clr(clr), .start(b_start), .nblk(b_nblk), .P(b_P), .pg(b_pg), .ct(b_ct), .at_in(b_at),
        .seed_bus('0),
        .rd_en(b_rd_en), .rd_addr(b_rd_addr), .rd_mm(b_rd_mm_q), .rd_me(b_rd_me_q), .rd_vm(b_rd_vm_q),
        .rd_ve(b_rd_ve_q), .rd_ws(b_rd_ws_q), .rd_wc(b_rd_wc_q), .rd_g(b_rd_g_q),
        .wr_en(b_wr_en), .wr_addr(b_wr_addr), .wr_mm(b_wr_mm), .wr_me(b_wr_me), .wr_vm(b_wr_vm),
        .wr_ve(b_wr_ve), .wr_ws(b_wr_ws), .wr_wc(b_wr_wc), .dw_o(b_dw), .err_o(b_err),
        .nwalk(b_nwalk), .hot_o(b_hot), .clip_o(b_clip), .inj_o(b_inj), .busy(b_busy), .done(b_done));

    int checks = 0, fails = 0;
    logic probed = 1'b0;

    // one probe at the first write: the port, the address, the data, and the record it came from
    always_ff @(posedge clk) begin
        if (w_wr_en && !probed) begin
            probed <= 1'b1;
            $display("NOTE first write: addr %0d mm0 %h mm1 %h, record mm0 %h mm1 %h from addr %0d",
                     w_wr_addr, w_wr_mm[15:0], w_wr_mm[16 +: 16], w_rd_mm_q[15:0], w_rd_mm_q[16 +: 16], w_rd_addr);
        end
    end

    function automatic bit same(logic [63:0] a, logic [63:0] b, int w);
        logic [63:0] m;
        m = (w >= 64) ? '1 : ((64'd1 << w) - 64'd1);
        // `===` AND NOT `==`: an unknown reads as a PASSING comparison under `==`, which hid the first run of
        // this bench behind a comparison that never ran.
        return ((a ^ b) & m) === '0;
    endfunction

    initial begin
        int fd, k;
        int nw = 0, nb = 0, mkw = 16;

        fd = $fopen("tb/vec_step_walk.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_step_walk.txt");
            $fatal;
        end
        for (int t = 0; t < 2; t++) begin
            int isb, nblk, Pv, pgv, ctv, atv;
            k = $fscanf(fd, "%d %d %d %d %d %d\n", isb, nblk, Pv, pgv, ctv, atv);
            for (int b = 0; b < nblk; b++) begin
                int wsv, nws, mei, meo;
                k = $fscanf(fd, "%d %d\n", wsv, nws);
                // THE FIXTURE'S ORDER IS NOT THE RECORD LAYOUT: the generator writes the gradient before the store
                // codes, and the memory keeps the codes before the gradient. Reading them in file order put the codes
                // in the gradient's slot and the gradient in the codes' slot, so the loop ran on a gradient of zeros
                // and ones and the eps clamp fired on half the tensor.
                for (int r = 0; r < 5; r++) begin
                    int slot;
                    slot = (r == 3) ? R_G : (r == 4) ? R_WC : r;
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (isb == 1) bmem[b][slot][i] = t16[i]; else wmem[b][slot][i] = t16[i];
                    end
                end
                k = $fscanf(fd, "%d %d\n", mei, meo);
                for (int r = 0; r < 4; r++)
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (isb == 1) bexp[b][r][i] = t16[i]; else wexp[b][r][i] = t16[i];
                    end
                for (int r = 5; r < 7; r++)
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (isb == 1) bexp[b][r-1][i] = t16[i]; else wexp[b][r-1][i] = t16[i];
                    end
                if (isb == 1) begin
                    bme[b] = EW'(mei); bme_e[b] = EW'(meo); bws[b] = WW'(wsv); bws_e[b] = WW'(nws);
                end else begin
                    wme[b] = EW'(mei); wme_e[b] = EW'(meo); wws[b] = WW'(wsv); wws_e[b] = WW'(nws);
                end
            end
            if (isb == 1) begin
                nb = nblk; b_P = PW'(Pv); b_pg = PW'(pgv); b_ct = AW'(ctv); b_at = AW'(atv);
            end else begin
                nw = nblk; mkw = 16; w_P = PW'(Pv); w_pg = PW'(pgv); w_ct = AW'(ctv); w_at = AW'(atv);
            end
        end
        $fclose(fd);

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        // ------------------------------------------------------------ the weight tensor
        w_nblk = 32'(nw);
        w_start = 1'b1;
        @(negedge clk);
        w_start = 1'b0;
        begin
            int c;
            c = 0;
            while (w_done !== 1'b1 && c < 60000) begin @(negedge clk); c++; end
            $display("NOTE step_walk weight: %0d blocks, %0d clocks, %0d clocks a block", nw, c + 2, (c + 2) / nw);
        end
        checks += 3;
        if (w_done !== 1'b1) begin fails++; $display("FAIL: the weight walk never finished"); end
        if (w_nwalk !== 32'(nw)) begin fails++; $display("FAIL: the weight walk walked %0d blocks, the tensor has %0d", w_nwalk, nw); end
        if (w_hot !== 16'd0 || w_clip !== 16'd0 || w_inj !== 16'd0)
            begin fails++; $display("FAIL: weight counters hot %0d clip %0d inj %0d", w_hot, w_clip, w_inj); end
        for (int b = 0; b < nw; b++) begin
            for (int i = 0; i < N; i++) begin
                checks += 6;
                if (!same(wmem[b][R_MM][i],  wexp[b][0][i], 16)) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: mm %h, python %h", b, i, wmem[b][R_MM][i][15:0], wexp[b][0][i][15:0]); end
                if (!same(wmem[b][R_VM][i],  wexp[b][1][i], VW)) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: vm %h, python %h", b, i, wmem[b][R_VM][i][VW-1:0], wexp[b][1][i][VW-1:0]); end
                if (!same(wmem[b][R_VE][i],  wexp[b][2][i], EW)) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: ve %h, python %h", b, i, wmem[b][R_VE][i][EW-1:0], wexp[b][2][i][EW-1:0]); end
                if (!same(wmem[b][R_WC][i],  wexp[b][3][i], 4))  begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: wc %h, python %h", b, i, wmem[b][R_WC][i][3:0], wexp[b][3][i][3:0]); end
                if (!same(wmem[b][R_DW][i],  wexp[b][4][i], 64)) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: dw %h, python %h", b, i, wmem[b][R_DW][i], wexp[b][4][i]); end
                if (!same(wmem[b][R_ERR][i], wexp[b][5][i], 64)) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d element %0d: err %h, python %h", b, i, wmem[b][R_ERR][i], wexp[b][5][i]); end
            end
            checks += 2;
            if (longint'(wme[b]) !== longint'(wme_e[b])) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d: me %0d, python %0d", b, longint'(wme[b]), longint'(wme_e[b])); end
            if (longint'(wws[b]) !== longint'(wws_e[b])) begin fails++; if (fails <= 12) $display("FAIL: weight block %0d: ws %0d, python %0d", b, longint'(wws[b]), longint'(wws_e[b])); end
        end

        // ------------------------------------------------------------ the bias column
        b_nblk = 32'(nb);
        b_start = 1'b1;
        @(negedge clk);
        b_start = 1'b0;
        begin
            int c;
            c = 0;
            while (b_done !== 1'b1 && c < 60000) begin @(negedge clk); c++; end
            $display("NOTE step_walk bias: %0d blocks, %0d clocks, %0d clocks a block", nb, c + 2, (c + 2) / nb);
        end
        checks += 3;
        if (b_done !== 1'b1) begin fails++; $display("FAIL: the bias walk never finished"); end
        if (b_nwalk !== 32'(nb)) begin fails++; $display("FAIL: the bias walk walked %0d blocks, the tensor has %0d", b_nwalk, nb); end
        if (b_hot !== 16'd0 || b_clip !== 16'd0 || b_inj !== 16'd0)
            begin fails++; $display("FAIL: bias counters hot %0d clip %0d inj %0d", b_hot, b_clip, b_inj); end
        for (int b = 0; b < nb; b++) begin
            for (int i = 0; i < N; i++) begin
                checks += 6;
                if (!same(bmem[b][R_MM][i],  bexp[b][0][i], 40)) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: mm %h, python %h", b, i, bmem[b][R_MM][i][39:0], bexp[b][0][i][39:0]); end
                if (!same(bmem[b][R_VM][i],  bexp[b][1][i], VW)) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: vm %h, python %h", b, i, bmem[b][R_VM][i][VW-1:0], bexp[b][1][i][VW-1:0]); end
                if (!same(bmem[b][R_VE][i],  bexp[b][2][i], EW)) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: ve %h, python %h", b, i, bmem[b][R_VE][i][EW-1:0], bexp[b][2][i][EW-1:0]); end
                if (!same(bmem[b][R_WC][i],  bexp[b][3][i], 4))  begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: wc %h, python %h", b, i, bmem[b][R_WC][i][3:0], bexp[b][3][i][3:0]); end
                if (!same(bmem[b][R_DW][i],  bexp[b][4][i], 64)) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: dw %h, python %h", b, i, bmem[b][R_DW][i], bexp[b][4][i]); end
                if (!same(bmem[b][R_ERR][i], bexp[b][5][i], 64)) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d element %0d: err %h, python %h", b, i, bmem[b][R_ERR][i], bexp[b][5][i]); end
            end
            checks += 2;
            if (longint'(bme[b]) !== longint'(bme_e[b])) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d: me %0d, python %0d", b, longint'(bme[b]), longint'(bme_e[b])); end
            if (longint'(bws[b]) !== longint'(bws_e[b])) begin fails++; if (fails <= 12) $display("FAIL: bias block %0d: ws %0d, python %0d", b, longint'(bws[b]), longint'(bws_e[b])); end
        end

        if (fails == 0)
            $display(" PASS: step_walk %0d weight blocks and %0d bias blocks, %0d checks, 0 failures", nw, nb, checks);
        else
            $display("FAIL: step_walk %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
