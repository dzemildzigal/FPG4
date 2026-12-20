`timescale 1ns/1ps

// tb_engine_aux: host staging through engine_top for the optimizer record blocks and the softmax row block.
//
// The optimizer fixture is tb/vec_optim_loop.txt (the same rows tb_opt_serial checks). Each row is packed into
// the ADR-049 record, loaded through 0x330..0x374, moved by the fabric weight or bias block, read back through
// 0x33C..0x344, and compared field for field. The softmax fixture is tb/softmax16_vectors.txt, driven through
// 0x380..0x3A4.

module tb_engine_aux
  import fpg4_pkg::*;
  ();
    localparam int N = 16;
    localparam int PW = 7;
    localparam int NWW = 32;
    localparam int NWB = 38;
    localparam int OFF_ME_W = 256, OFF_VM_W = 320, OFF_VE_W = 960, OFF_WC_W = 1152, OFF_WS_W = 1216, OFF_G_W = 1280;
    localparam int OFF_ME_B = 640, OFF_VM_B = 704, OFF_VE_B = 1344, OFF_WC_B = 1536, OFF_WS_B = 1600, OFF_G_B = 1664;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [11:0] awaddr = '0, araddr = '0;
    logic [2:0]  awprot = '0, arprot = '0;
    logic awvalid = 1'b0, wvalid = 1'b0, bready = 1'b1;
    logic [31:0] wdata = '0;
    logic [3:0] wstrb = 4'hf;
    logic arvalid = 1'b0, rready = 1'b1;
    logic awready, wready, bvalid, arready, rvalid;
    logic [1:0] bresp, rresp;
    logic [31:0] rdata;

    logic s_tvalid = 1'b0, s_tlast = 1'b0, s_tready;
    logic [63:0] s_tdata = '0;
    logic [7:0] s_tkeep = 8'hff;
    logic [31:0] axis_beats;
    logic axis_last_seen;
    logic [63:0] m_tdata;
    logic m_tvalid, m_tlast;
    logic m_tready = 1'b1;

    logic [31:0] r_awaddr; logic [7:0] r_awlen; logic [2:0] r_awsize; logic [1:0] r_awburst;
    logic r_awlock; logic [3:0] r_awcache; logic [2:0] r_awprot; logic [3:0] r_awqos, r_awregion;
    logic r_awvalid; logic [63:0] r_wdata; logic [7:0] r_wstrb; logic r_wlast, r_wvalid;
    logic r_bvalid;

    engine_top #(.NLAYER(2), .NLW(1), .PW(PW), .RAW(32), .AW(12), .LANES(4)) dut (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(awaddr), .s_axil_awprot(awprot), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
        .s_axil_wdata(wdata), .s_axil_wstrb(wstrb), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
        .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
        .s_axil_araddr(araddr), .s_axil_arprot(arprot), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
        .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
        .s_axis_tlast(s_tlast), .s_axis_tkeep(s_tkeep), .axis_beats(axis_beats), .axis_last_seen(axis_last_seen),
        .m_axis_result_tdata(m_tdata), .m_axis_result_tvalid(m_tvalid), .m_axis_result_tready(m_tready),
        .m_axis_result_tlast(m_tlast),
        .m_axi_rec_awaddr(r_awaddr), .m_axi_rec_awlen(r_awlen), .m_axi_rec_awsize(r_awsize),
        .m_axi_rec_awburst(r_awburst), .m_axi_rec_awlock(r_awlock), .m_axi_rec_awcache(r_awcache),
        .m_axi_rec_awprot(r_awprot), .m_axi_rec_awqos(r_awqos), .m_axi_rec_awregion(r_awregion),
        .m_axi_rec_awvalid(r_awvalid), .m_axi_rec_awready(1'b0),
        .m_axi_rec_wdata(r_wdata), .m_axi_rec_wstrb(r_wstrb), .m_axi_rec_wlast(r_wlast),
        .m_axi_rec_wvalid(r_wvalid), .m_axi_rec_wready(1'b0),
        .m_axi_rec_bresp(2'b00), .m_axi_rec_bvalid(1'b0), .m_axi_rec_bready(),
        .m_axi_w_araddr(), .m_axi_w_arlen(), .m_axi_w_arsize(), .m_axi_w_arburst(), .m_axi_w_arlock(),
        .m_axi_w_arcache(), .m_axi_w_arprot(), .m_axi_w_arqos(), .m_axi_w_arregion(), .m_axi_w_arvalid(),
        .m_axi_w_arready(1'b0), .m_axi_w_rdata(64'd0), .m_axi_w_rresp(2'b00), .m_axi_w_rlast(1'b0),
        .m_axi_w_rvalid(1'b0), .m_axi_w_rready(),
        .m_axi_w1_araddr(), .m_axi_w1_arlen(), .m_axi_w1_arsize(), .m_axi_w1_arburst(), .m_axi_w1_arlock(),
        .m_axi_w1_arcache(), .m_axi_w1_arprot(), .m_axi_w1_arqos(), .m_axi_w1_arregion(), .m_axi_w1_arvalid(),
        .m_axi_w1_arready(1'b0), .m_axi_w1_rdata(64'd0), .m_axi_w1_rresp(2'b00), .m_axi_w1_rlast(1'b0),
        .m_axi_w1_rvalid(1'b0), .m_axi_w1_rready(),
        .m_axi_w2_araddr(), .m_axi_w2_arlen(), .m_axi_w2_arsize(), .m_axi_w2_arburst(), .m_axi_w2_arlock(),
        .m_axi_w2_arcache(), .m_axi_w2_arprot(), .m_axi_w2_arqos(), .m_axi_w2_arregion(), .m_axi_w2_arvalid(),
        .m_axi_w2_arready(1'b0), .m_axi_w2_rdata(64'd0), .m_axi_w2_rresp(2'b00), .m_axi_w2_rlast(1'b0),
        .m_axi_w2_rvalid(1'b0), .m_axi_w2_rready());

    task automatic axi_wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        while (bvalid) @(negedge clk);
        awaddr = a; awvalid = 1'b1; wdata = d; wvalid = 1'b1;
        @(negedge clk);
        awvalid = 1'b0; wvalid = 1'b0;
        @(negedge clk);
        while (!bvalid) @(negedge clk);
        @(negedge clk);
    endtask

    task automatic axi_rd(input logic [11:0] a, output logic [31:0] d);
        @(negedge clk);
        while (rvalid) @(negedge clk);
        araddr = a; arvalid = 1'b1;
        @(negedge clk);
        arvalid = 1'b0;
        while (!rvalid) @(negedge clk);
        d = rdata;
        @(negedge clk);
    endtask

    longint f_mm[N], f_vm[N], f_ve[N], f_g[N], f_wc[N], f_dw[N], f_dummy[N];
    int mev_row, wsv_row, meo_row, wso_row;
    longint Pv, egv, ctv, atv;
    int isb_row;
    longint f_mm_o[N], f_vm_o[N], f_ve_o[N], f_wc_o[N];
    int checks = 0, fails = 0;

    task automatic make_rec(input int isb, input int out_sel, output logic [2431:0] rv);
        int nw;
        rv = '0;
        nw = isb ? NWB : NWW;
        if (!isb) begin
            for (int i = 0; i < N; i++) begin
                rv[0 + i*16 +: 16]       = out_sel ? f_mm_o[i][15:0] : f_mm[i][15:0];
                rv[OFF_VM_W + i*40 +: 40] = out_sel ? f_vm_o[i][39:0] : f_vm[i][39:0];
                rv[OFF_VE_W + i*11 +: 11] = out_sel ? f_ve_o[i][10:0] : f_ve[i][10:0];
                rv[OFF_WC_W + i*4 +: 4]   = out_sel ? f_wc_o[i][3:0] : f_wc[i][3:0];
                rv[OFF_G_W + i*48 +: 48]  = f_g[i][47:0];
            end
            rv[OFF_ME_W +: 11] = out_sel ? 11'(meo_row) : 11'(mev_row);
            rv[OFF_WS_W +: 8]  = out_sel ? 8'(wso_row) : 8'(wsv_row);
        end else begin
            for (int i = 0; i < N; i++) begin
                rv[0 + i*40 +: 40]       = out_sel ? f_mm_o[i][39:0] : f_mm[i][39:0];
                rv[OFF_VM_B + i*40 +: 40] = out_sel ? f_vm_o[i][39:0] : f_vm[i][39:0];
                rv[OFF_VE_B + i*11 +: 11] = out_sel ? f_ve_o[i][10:0] : f_ve[i][10:0];
                rv[OFF_WC_B + i*4 +: 4]   = out_sel ? f_wc_o[i][3:0] : f_wc[i][3:0];
                rv[OFF_G_B + i*48 +: 48]  = f_g[i][47:0];
            end
            rv[OFF_ME_B +: 11] = out_sel ? 11'(meo_row) : 11'(mev_row);
            rv[OFF_WS_B +: 8]  = out_sel ? 8'(wso_row) : 8'(wsv_row);
        end
    endtask


    task automatic run_opt_row(input int r);
        logic [2431:0] rin, rout;
        logic [31:0] d, lo, hi;
        logic [31:0] st;
        int nw, gaddr, gbias;
        nw = isb_row ? NWB : NWW;
        gaddr = isb_row ? 12'h34C : 12'h348;
        gbias = isb_row;
        // configure P/pg/ct/at
        axi_wr(12'h360, 32'(Pv));
        axi_wr(12'h364, 32'(egv + 68));
        axi_wr(12'h368, 32'(ctv & 32'hffff_ffff));
        axi_wr(12'h36C, 32'((ctv >> 32) & 32'hffff));
        axi_wr(12'h370, 32'(atv & 32'hffff_ffff));
        axi_wr(12'h374, 32'((atv >> 32) & 32'hffff));
        make_rec(isb_row, 0, rin);
        make_rec(isb_row, 1, rout);
        axi_wr(12'h330, 32'd0);
        for (int k = 0; k < nw; k++) begin
            axi_wr(12'h334, rin[k*64 +: 32]);
            axi_wr(12'h338, rin[k*64+32 +: 32]);
        end
        axi_wr(gaddr, 32'd1);
        // wait done_any bit2 and neither busy
        for (int t = 0; t < 200000; t++) begin
            axi_rd(12'h350, st);
            if (st[2] && !st[0] && !st[1]) break;
            if (t == 199999) begin fails++; $display("FAIL: opt row %0d never done status %08x", r, st); return; end
        end
        checks += 2;
        if (st[3] !== gbias) begin fails++; $display("FAIL: opt row %0d done_bias %b want %b", r, st[3], gbias); end
        if (st[12:8] !== 5'd0 || st[17:13] !== 5'd0 || st[23:18] !== 6'd0) begin
            // counters from status packing: hot bits [12:8], inj [17:13], clip [23:18]
            fails++; $display("FAIL: opt row %0d nonzero counters status %08x", r, st);
        end
        for (int k = 0; k < nw; k++) begin
            axi_wr(12'h33C, 32'(k));
            axi_rd(12'h340, lo);
            axi_rd(12'h344, hi);
            d = lo;
            checks += 2;
            if (lo !== rout[k*64 +: 32]) begin
                fails++;
                if (fails <= 12) $display("FAIL: opt row %0d word %0d lo %08x want %08x", r, k, lo, rout[k*64 +: 32]);
            end
            if (hi !== rout[k*64+32 +: 32]) begin
                fails++;
                if (fails <= 12) $display("FAIL: opt row %0d word %0d hi %08x want %08x", r, k, hi, rout[k*64+32 +: 32]);
            end
        end
        for (int i = 0; i < N; i++) begin
            logic [63:0] got64;
            axi_wr(12'h3A8, 32'(i));
            axi_rd(12'h3AC, lo);
            axi_rd(12'h3B0, hi);
            got64 = {hi, lo};
            checks += 2;
            if (got64 !== f_dw[i][63:0]) begin
                fails++;
                if (fails <= 12) $display("FAIL: opt row %0d step %0d got %016x want %016x", r, i, got64, f_dw[i][63:0]);
            end
        end
    endtask

    task automatic run_sm_row(input int r, input int shiftv, input int fracv, input int tgtv, input int bsv,
                              input longint raw[N], input longint wp[N], input longint wdz[N],
                              input int wdead, input int wtiny, input longint wloss);
        logic [31:0] d, st;
        longint v;
        axi_wr(12'h380, {8'(bsv), 8'(tgtv), 8'(fracv), 8'(shiftv)});
        axi_wr(12'h384, 32'd0);
        for (int i = 0; i < N; i++) begin
            v = raw[i];
            axi_wr(12'h388, 32'(v & 32'hffff_ffff));
            axi_wr(12'h38C, 32'((v >> 32) & 16'hffff));
        end
        axi_wr(12'h390, 32'd1);
        for (int t = 0; t < 200000; t++) begin
            axi_rd(12'h394, st);
            if (st[1] && !st[0]) break;
            if (t == 199999) begin fails++; $display("FAIL: sm row %0d never done status %08x", r, st); return; end
        end
        checks += 3;
        if (st[2] !== 1'(wdead)) begin fails++; $display("FAIL: sm row %0d dead %b want %0d", r, st[2], wdead); end
        if (st[3] !== 1'(wtiny)) begin fails++; $display("FAIL: sm row %0d tiny %b want %0d", r, st[3], wtiny); end
        axi_rd(12'h3A4, d);
        if (d !== 32'(wloss)) begin fails++; $display("FAIL: sm row %0d loss %08x want %08x", r, d, 32'(wloss)); end
        for (int i = 0; i < 16; i++) begin
            axi_wr(12'h398, 32'(i));
            axi_rd(12'h39C, d);
            checks++;
            if (d !== 32'(wp[i])) begin fails++; if (fails <= 12) $display("FAIL: sm row %0d p[%0d] %08x want %08x", r, i, d, 32'(wp[i])); end
        end
        for (int i = 0; i < 16; i++) begin
            axi_wr(12'h398, 32'(16 + i));
            axi_rd(12'h39C, d);
            checks++;
            if (d !== 32'(wdz[i])) begin fails++; if (fails <= 12) $display("FAIL: sm row %0d dz[%0d] %08x want %08x", r, i, d, 32'(wdz[i])); end
        end
    endtask

    initial begin
        int fd, k, nrow;
        int rows_w = 0, rows_b = 0;
        longint raw[N], wp[N], wdz[N];
        int sh, fr, tg, bs, wd, wt, wl;
        repeat (5) @(negedge clk);
        clr = 1'b0;
        repeat (5) @(negedge clk);

        // ---- host seed registers 0x3B4 / 0x3B8
        begin
            logic [31:0] sd;
            axi_wr(12'h3B4, 32'h0000_1234);
            axi_wr(12'h3B8, 32'h0000_5678);
            axi_rd(12'h3B4, sd);
            checks++;
            if (sd !== 32'h0000_1234) begin fails++; $display("FAIL: seed_back read %08x want 1234", sd); end
            axi_rd(12'h3B8, sd);
            checks++;
            if (sd !== 32'h0000_5678) begin fails++; $display("FAIL: seed_store read %08x want 5678", sd); end
        end

        // ---- optimizer rows
        fd = $fopen("tb/vec_optim_loop.txt", "r");
        if (fd == 0) begin fails++; $display("FAIL: cannot open vec_optim_loop.txt"); end
        else begin
            k = $fscanf(fd, "%d\n", nrow);
            for (int r = 0; r < nrow; r++) begin
                k = $fscanf(fd, "%d %d %d %d %d %d\n", isb_row, Pv, egv, ctv, atv, mev_row);
                k = $fscanf(fd, "%d\n", wsv_row);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_g[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc[i]);
                k = $fscanf(fd, "%d\n", meo_row);
                k = $fscanf(fd, "%d\n", wso_row);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_mm_o[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_vm_o[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_ve_o[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_wc_o[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_dw[i]); // step, read from A_DW
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", f_dummy[i]); // err (not in record)
                // in the file the dw and err lines are 64-bit hex values; parse them into unused arrays instead
                run_opt_row(r);
                if (isb_row) rows_b++; else rows_w++;
            end
            $fclose(fd);
        end

        // ---- softmax rows
        fd = $fopen("tb/softmax16_vectors.txt", "r");
        if (fd == 0) begin fails++; $display("FAIL: cannot open softmax16_vectors.txt"); end
        else begin
            k = $fscanf(fd, "%d\n", nrow);
            for (int r = 0; r < nrow; r++) begin
                k = $fscanf(fd, "%d %d %d %d\n", sh, fr, tg, bs);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", raw[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", wp[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%d", wdz[i]);
                k = $fscanf(fd, "%d %d %d\n", wd, wt, wl);
                run_sm_row(r, sh, fr, tg, bs, raw, wp, wdz, wd, wt, wl);
            end
            $fclose(fd);
        end

        if (fails == 0)
            $display(" PASS: engine_aux optimizer %0d weight + %0d bias rows, softmax rows, %0d checks, 0 failures", rows_w, rows_b, checks);
        else
            $display("FAIL: engine_aux %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
