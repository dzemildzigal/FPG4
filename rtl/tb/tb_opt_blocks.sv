`timescale 1ns/1ps

// tb_opt_blocks: arithmetic blocks used by opt_compact.
//   * opt_mul_low4: signed low-64 product over all limb-count shapes.
//   * opt_shift_pipe: pipelined shift and tag alignment.
//   * opt_vpow: streamed v_pow_half against v_pow_half N=1.

module tb_opt_blocks
  import fpg4_pkg::*;
  ();

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---------------------------------------------------------------- multiplier
    logic               mul_req_valid = 1'b0;
    logic               mul_req_ready;
    logic signed [63:0] mul_req_a = 64'sd0, mul_req_b = 64'sd0;
    logic [3:0]         mul_req_tag = 4'd0;
    logic               mul_rsp_valid;
    logic signed [63:0] mul_rsp_p;
    logic [3:0]         mul_rsp_tag;

    opt_mul_low4 u_mul (
        .clk(clk), .clr(clr),
        .req_valid(mul_req_valid), .req_ready(mul_req_ready),
        .req_a(mul_req_a), .req_b(mul_req_b), .req_tag(mul_req_tag), .req_md(32'd0),
        .rsp_valid(mul_rsp_valid), .rsp_p(mul_rsp_p), .rsp_tag(mul_rsp_tag), .rsp_md());

    // ---------------------------------------------------------------- shift pipe
    logic               sh_in_valid = 1'b0;
    logic [1:0]         sh_in_mode = 2'd0;
    logic signed [63:0] sh_in_v = 64'sd0;
    logic signed [8:0]  sh_in_s = 9'sd0;
    logic [3:0]         sh_in_tag = 4'd0;
    logic               sh_out_valid;
    logic signed [63:0] sh_out_q;
    logic [3:0]         sh_out_tag;

    opt_shift_pipe u_sh (
        .clk(clk), .clr(clr),
        .in_valid(sh_in_valid), .in_mode(sh_in_mode), .in_v(sh_in_v), .in_s(sh_in_s), .in_tag(sh_in_tag),
        .out_valid(sh_out_valid), .out_q(sh_out_q), .out_tag(sh_out_tag));

    // ---------------------------------------------------------------- vpow
    logic               vp_in_valid = 1'b0, vp_in_sign = 1'b0;
    logic [39:0]        vp_in_vm = 40'd0;
    logic signed [10:0] vp_in_ve = 11'sd0;
    logic [3:0]         vp_in_tag = 4'd0;
    logic               vp_out_valid;
    logic [30:0]        vp_out_mant;
    logic signed [10:0] vp_out_re;
    logic [3:0]         vp_out_tag;

    opt_vpow u_vp (
        .clk(clk), .clr(clr),
        .in_valid(vp_in_valid), .in_sign(vp_in_sign), .in_vm(vp_in_vm), .in_ve(vp_in_ve), .in_tag(vp_in_tag),
        .out_valid(vp_out_valid), .out_mant(vp_out_mant), .out_re(vp_out_re), .out_tag(vp_out_tag));

    // reference v_pow_half with one lane
    logic               rv_en = 1'b0, rv_sign = 1'b0;
    logic [39:0]        rv_vm [1];
    logic signed [10:0] rv_ve [1];
    logic [30:0]        rv_mant [1];
    logic signed [10:0] rv_re [1];
    logic               rv_valid;

    v_pow_half #(.N(1), .VW(40), .EW(11)) u_vp_ref (
        .clk(clk), .clr(clr), .vec_en(rv_en), .sign(rv_sign),
        .vm(rv_vm), .ve(rv_ve), .mant(rv_mant), .re(rv_re), .valid(rv_valid));

    int checks = 0, fails = 0;

    task automatic fail(input string msg);
        fails++;
        if (fails <= 30) $display("FAIL: opt_blocks %s", msg);
    endtask

    task automatic mul_one(input logic signed [63:0] a, input logic signed [63:0] b,
                           input logic [3:0] tag, input logic signed [63:0] want);
        int w;
        w = 0;
        @(negedge clk);
        mul_req_a = a; mul_req_b = b; mul_req_tag = tag; mul_req_valid = 1'b1;
        while (!mul_req_ready && w < 100) begin @(negedge clk); w++; end
        if (!mul_req_ready) begin fail("mul request timeout"); return; end
        @(negedge clk);
        mul_req_valid = 1'b0;
        w = 0;
        while (!mul_rsp_valid && w < 100) begin @(negedge clk); w++; end
        checks++;
        if (!mul_rsp_valid) begin fail("mul response timeout"); return; end
        if (mul_rsp_p !== want) begin
            fail($sformatf("mul %0d * %0d got %0d want %0d", a, b, mul_rsp_p, want));
        end
        if (mul_rsp_tag !== tag) begin
            fail($sformatf("mul tag got %0d want %0d", mul_rsp_tag, tag));
        end
        @(negedge clk);
    endtask

    // ---------------------------------------------------------------- vpow reference storage
    logic [30:0] exp_mant [0:15];
    logic signed [10:0] exp_re [0:15];
    logic exp_sign [0:15];
    logic [39:0] exp_vm [0:15];
    logic signed [10:0] exp_ve [0:15];

    task automatic vpow_ref_one(input int idx, input logic sg, input logic [39:0] vm,
                                input logic signed [10:0] ve);
        int w;
        @(negedge clk);
        rv_sign = sg; rv_vm[0] = vm; rv_ve[0] = ve; rv_en = 1'b1;
        @(negedge clk);
        rv_en = 1'b0;
        w = 0;
        while (!rv_valid && w < 100) begin @(negedge clk); w++; end
        if (!rv_valid) begin fail($sformatf("vpow ref timeout idx %0d", idx)); end
        exp_mant[idx] = rv_mant[0];
        exp_re[idx]   = rv_re[0];
        exp_sign[idx] = sg;
        exp_vm[idx]   = vm;
        exp_ve[idx]   = ve;
        @(negedge clk);
    endtask

    initial begin
        logic signed [63:0] edge_v [0:7];
        logic [39:0] vms [0:15];
        logic signed [10:0] ves [0:15];
        logic signs [0:15];

        edge_v[0] = 64'sd0;
        edge_v[1] = 64'sd1;
        edge_v[2] = -64'sd1;
        edge_v[3] = 64'sd65535;
        edge_v[4] = -64'sh8000_0000_0000_0000;
        edge_v[5] = 64'sh7FFF_FFFF_FFFF_FFFF;
        edge_v[6] = 64'sd123456789012345;
        edge_v[7] = -64'sd98765432109876;

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // multiplier edges and varied limb shapes
        for (int i = 0; i < 8; i++) begin
            for (int j = 0; j < 8; j++) begin
                logic signed [63:0] want;
                want = edge_v[i] * edge_v[j];
                mul_one(edge_v[i], edge_v[j], 4'(i*8+j), want);
            end
        end
        for (int i = 0; i < 400; i++) begin
            logic signed [63:0] a, b, want;
            logic [63:0] ua, ub;
            int ma, mb;
            ua = {$urandom(), $urandom()};
            ub = {$urandom(), $urandom()};
            ma = i % 5;
            mb = (i / 5) % 5;
            // control magnitudes to exercise one-limb, two-limb and full products
            case (ma)
                0: ua = {48'd0, ua[15:0]};
                1: ua = {32'd0, ua[31:0]};
                2: ua = {16'd0, ua[47:0]};
                3: ua = ua & 64'h7FFF_FFFF_FFFF_FFFF;
                default: ua = ua;
            endcase
            case (mb)
                0: ub = {48'd0, ub[15:0]};
                1: ub = {32'd0, ub[31:0]};
                2: ub = {16'd0, ub[47:0]};
                3: ub = ub & 64'h7FFF_FFFF_FFFF_FFFF;
                default: ub = ub;
            endcase
            if ((i % 7) == 0) ua = -$signed(ua);
            if ((i % 11) == 0) ub = -$signed(ub);
            a = $signed(ua);
            b = $signed(ub);
            want = a * b;
            mul_one(a, b, 4'(i), want);
        end

        // shift pipe: back-to-back requests, check every tag and value
        begin
            logic signed [63:0] sh_vq [0:63];
            logic signed [8:0]  sh_sq [0:63];
            logic [1:0]         sh_mq [0:63];
            logic signed [63:0] sh_wq [0:63];
            int sent, got;
            sent = 0; got = 0;
            for (int i = 0; i < 64; i++) begin
                logic [63:0] rv;
                rv = {$urandom(), $urandom()};
                sh_vq[i] = $signed(rv);
                sh_mq[i] = 2'(i % 3);
                if (sh_mq[i] == 0) sh_sq[i] = 9'($signed($urandom_range(0, 126)) - 63);
                else if (sh_mq[i] == 1) sh_sq[i] = 9'($urandom_range(0, 62));
                else sh_sq[i] = 9'($urandom_range(0, 63));
                if ((i % 7) == 0) sh_vq[i] = 64'sd0;
                if (sh_mq[i] == 0) sh_wq[i] = shift_rn64(sh_vq[i], sh_sq[i]);
                else if (sh_mq[i] == 1) sh_wq[i] = rhe_shift64(sh_vq[i], sh_sq[i]);
                else sh_wq[i] = $signed($unsigned(sh_vq[i]) >> sh_sq[i][5:0]);
            end
            while (got < 64) begin
                @(negedge clk);
                if (sent < 64) begin
                    sh_in_valid = 1'b1;
                    sh_in_mode = sh_mq[sent];
                    sh_in_v = sh_vq[sent];
                    sh_in_s = sh_sq[sent];
                    sh_in_tag = 4'(sent);
                    sent++;
                end else begin
                    sh_in_valid = 1'b0;
                end
                #1;
                if (sh_out_valid) begin
                    checks++;
                    if (sh_out_tag !== 4'(got)) begin
                        fail($sformatf("shift tag got %0d want %0d", sh_out_tag, got));
                    end else if (sh_out_q !== sh_wq[got]) begin
                        fail($sformatf("shift case %0d mode %0d v %0d s %0d got %0d want %0d",
                                       got, sh_mq[got], sh_vq[got], sh_sq[got], sh_out_q, sh_wq[got]));
                    end
                    got++;
                end
            end
        end

        // vpow: build 16 reference results, then stream them through opt_vpow
        vms[0] = 40'd0;          ves[0] = 11'sd0;   signs[0] = 1'b0;
        vms[1] = 40'd1;          ves[1] = 11'sd0;   signs[1] = 1'b0;
        vms[2] = 40'h80_0000_0000; ves[2] = 11'sd0; signs[2] = 1'b0;
        vms[3] = 40'd1099511627775; ves[3] = -11'sd40; signs[3] = 1'b0;
        vms[4] = 40'd123456789012; ves[4] = -11'sd17; signs[4] = 1'b1;
        vms[5] = 40'd0;          ves[5] = 11'sd0;   signs[5] = 1'b1;
        for (int i = 6; i < 16; i++) begin
            vms[i] = 40'd1 + 40'($urandom_range(1, 1000000000));
            ves[i] = 11'($signed($urandom_range(0, 120)) - 80);
            signs[i] = i[0];
        end
        for (int i = 0; i < 16; i++) begin
            vpow_ref_one(i, signs[i], vms[i], ves[i]);
        end
        begin
            int sent, got, w;
            sent = 0; got = 0;
            while (got < 16 && sent < 100) begin
                @(negedge clk);
                if (sent < 16) begin
                    vp_in_valid = 1'b1;
                    vp_in_sign = signs[sent];
                    vp_in_vm = vms[sent];
                    vp_in_ve = ves[sent];
                    vp_in_tag = 4'(sent);
                    sent++;
                end else begin
                    vp_in_valid = 1'b0;
                end
                #1;
                if (vp_out_valid) begin
                    checks += 3;
                    if (vp_out_mant !== exp_mant[vp_out_tag]) begin
                        fail($sformatf("vpow tag %0d mant got %0d want %0d", vp_out_tag, vp_out_mant, exp_mant[vp_out_tag]));
                    end
                    if (vp_out_re !== exp_re[vp_out_tag]) begin
                        fail($sformatf("vpow tag %0d re got %0d want %0d", vp_out_tag, vp_out_re, exp_re[vp_out_tag]));
                    end
                    if (vp_out_tag !== 4'(got)) begin
                        fail($sformatf("vpow tag order got %0d want %0d", vp_out_tag, got));
                    end
                    got++;
                end
            end
            if (got != 16) fail($sformatf("vpow got %0d responses", got));
        end

        if (fails == 0)
            $display(" PASS: opt_blocks %0d checks, 0 failures", checks);
        else
            $display("FAIL: opt_blocks %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
