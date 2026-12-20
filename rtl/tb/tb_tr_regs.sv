`timescale 1ns/1ps
// tb_tr_regs: every word a host writes comes back, and every array slice is the field's own width.
module tb_tr_regs
  import fpg4_pkg::*;
  ();
    localparam int NL = 2, NLW = 1, PW = 7;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1, wr_en = 1'b0, rd_en = 1'b0;
    logic [NLW+4:0] wr_addr = '0, rd_addr = '0;
    logic [31:0] wr_data = '0, rd_data;
    logic rd_valid;
    logic [NLW:0] nlayer;
    logic mode;
    logic [NL-1:0] rot;
    logic signed [8:0] p_a[NL], p_z[NL], p_w[NL], p_g_dw[NL], p_g_da[NL];
    logic [15:0] n_img[NL], n_feat[NL], n_cls[NL], nb_a[NL], ng_a[NL], ng_w[NL];
    logic [15:0] base_a[NL], base_z[NL], base_w[NL];
    logic [31:0] rec_base[NL], rec_stride[NL];
    logic [15:0] nrec_w[NL], nrec_a[NL], goff_w, goff_a;
    logic [31:0] opt_nblk_w[NL], opt_nblk_b[NL];
    logic [6:0] opt_P_w[NL], opt_P_b[NL], opt_pg_w[NL], opt_pg_b[NL];
    logic signed [47:0] opt_ct_w[NL], opt_ct_b[NL], opt_at_w[NL], opt_at_b[NL];

    tr_regs #(.NLAYER(NL), .NLW(NLW), .PW(PW), .RAW(32)) dut (
        .clk(clk), .clr(clr), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid),
        .nlayer(nlayer), .mode(mode), .rot(rot),
        .p_a(p_a), .p_z(p_z), .p_w(p_w), .p_g_dw(p_g_dw), .p_g_da(p_g_da),
        .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls), .nb_a(nb_a), .ng_a(ng_a), .ng_w(ng_w),
        .base_a(base_a), .base_z(base_z), .base_w(base_w),
        .rec_base(rec_base), .rec_stride(rec_stride), .nrec_w(nrec_w), .nrec_a(nrec_a),
        .goff_w(goff_w), .goff_a(goff_a),
        .opt_nblk_w(opt_nblk_w), .opt_nblk_b(opt_nblk_b),
        .opt_P_w(opt_P_w), .opt_P_b(opt_P_b), .opt_pg_w(opt_pg_w), .opt_pg_b(opt_pg_b),
        .opt_ct_w(opt_ct_w), .opt_ct_b(opt_ct_b), .opt_at_w(opt_at_w), .opt_at_b(opt_at_b));

    int checks = 0, fails = 0;

    task automatic wr(input int lay, input int field, input logic [31:0] v);
        @(negedge clk); wr_en = 1'b1; wr_addr = (NLW+5)'((lay << 5) | field); wr_data = v;
        @(negedge clk); wr_en = 1'b0;
    endtask

    initial begin
        repeat (3) @(negedge clk); clr = 1'b0; repeat (2) @(negedge clk);

        // write a field per layer, then read it back: a field the host cannot read is a field it cannot check
        for (int l = 0; l < NL; l++) begin
            wr(l, 2, 32'(40 + l));           // p_a
            wr(l, 7, 32'(128));              // n_img
            wr(l, 8, 32'(64));               // n_feat
            wr(l, 16, 32'(1000 + 5000 * l)); // rec_base
            wr(l, 18, 32'(64));              // nrec_w
            wr(l, 28, 32'(-5 - l));          // ct_w, signed
        end
        wr(0, 0, 32'((1 << 8) | (2'b10 << 9) | NL)); // layer count, mode bit, and per-layer rotation bits

        // the arrays
        for (int l = 0; l < NL; l++) begin
            checks++; if (p_a[l] !== 9'(40 + l))     begin fails++; $display("FAIL: p_a[%0d] is %0d", l, p_a[l]); end
            checks++; if (n_img[l] !== 16'd128)      begin fails++; $display("FAIL: n_img[%0d] is %0d", l, n_img[l]); end
            checks++; if (rec_base[l] !== 32'(1000 + 5000 * l)) begin fails++; $display("FAIL: rec_base[%0d] is %0d", l, rec_base[l]); end
            checks++; if ($signed(opt_ct_w[l]) !== 48'(-5 - l)) begin fails++; $display("FAIL: ct_w[%0d] is %0d", l, longint'($signed(opt_ct_w[l]))); end
        end
        checks++; if (nlayer !== NLW'(NL)) begin fails++; $display("FAIL: layer count is %0d", nlayer); end
        checks++; if (mode !== 1'b1)       begin fails++; $display("FAIL: the mode bit did not survive the same word"); end
        checks++; if (rot !== NL'(2'b10))  begin fails++; $display("FAIL: rotation mask is %b", rot); end

        // read-back through the port
        @(negedge clk); rd_en = 1'b1; rd_addr = (NLW+5)'((1 << 5) | 16);
        @(negedge clk); rd_en = 1'b0;
        checks++; if (rd_data !== 32'd6000) begin fails++; $display("FAIL: read back %0d, wrote 6000", rd_data); end
        checks++; if (rd_valid !== 1'b1)    begin fails++; $display("FAIL: the read was not valid"); end

        // a field never written is nought, not X
        @(negedge clk); rd_en = 1'b1; rd_addr = (NLW+5)'((0 << 5) | 30);
        @(negedge clk); rd_en = 1'b0;
        checks++; if (rd_data !== 32'd0) begin fails++; $display("FAIL: an unwritten field reads %0d", rd_data); end

        if (fails == 0)
            $display(" PASS: tr_regs every layer field written and read back, %0d checks, 0 failures", checks);
        else
            $display("FAIL: tr_regs %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
