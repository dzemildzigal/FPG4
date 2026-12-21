`timescale 1ns/1ps
module tb_opt_fast;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic sh_start = 1'b0, bl_start = 1'b0;
    logic [1:0] mode = 2'd0;
    logic signed [63:0] v = 64'sd0;
    logic signed [8:0] s = 9'sd0;

    logic signed [63:0] q_ref, q_new;
    logic [6:0] len_ref, len_new;
    logic signed [63:0] mul_p; logic mul_busy, mul_done;
    logic signed [63:0] mul_a = 64'sd0, mul_b = 64'sd0; logic mul_start = 1'b0;
    logic sh_busy_ref, sh_done_ref, sh_busy_new, sh_done_new;
    logic bl_busy_ref, bl_done_ref, bl_busy_new, bl_done_new;

    opt_shift u_sh_ref (
        .clk(clk), .clr(clr), .start(sh_start), .mode(mode), .v(v), .s(s),
        .q(q_ref), .busy(sh_busy_ref), .done(sh_done_ref));
    opt_shift_fast u_sh_new (
        .clk(clk), .clr(clr), .start(sh_start), .mode(mode), .v(v), .s(s),
        .q(q_new), .busy(sh_busy_new), .done(sh_done_new));
    opt_bitlen u_bl_ref (
        .clk(clk), .clr(clr), .start(bl_start), .v(v),
        .len(len_ref), .busy(bl_busy_ref), .done(bl_done_ref));
    opt_bitlen_fast u_bl_new (
        .clk(clk), .clr(clr), .start(bl_start), .v(v),
        .len(len_new), .busy(bl_busy_new), .done(bl_done_new));

    opt_mul16 u_mul (
        .clk(clk), .clr(clr), .start(mul_start), .a(mul_a), .b(mul_b), .p(mul_p),
        .busy(mul_busy), .done(mul_done));

    int checks = 0, fails = 0;
    task automatic note_fail(input string msg);
        fails++;
        if (fails <= 20) $display("FAIL: opt_fast %s", msg);
    endtask

    task automatic run_case(input logic [1:0] m, input logic signed [63:0] vv,
                            input logic signed [8:0] ss);
        logic f_ref, f_new, fb_ref, fb_new;
        @(negedge clk);
        mode = m; v = vv; s = ss; sh_start = 1'b1; bl_start = 1'b1;
        @(negedge clk);
        sh_start = 1'b0; bl_start = 1'b0;
        f_ref = 0; f_new = 0; fb_ref = 0; fb_new = 0;
        forever begin
            if (sh_done_ref) f_ref = 1'b1;
            if (sh_done_new) f_new = 1'b1;
            if (bl_done_ref) fb_ref = 1'b1;
            if (bl_done_new) fb_new = 1'b1;
            if (f_ref && f_new && fb_ref && fb_new) break;
            @(negedge clk);
        end
        checks++;
        if (q_new !== q_ref) begin
            note_fail($sformatf("shift mode %0d v %0d s %0d got %0d want %0d",
                                m, vv, ss, q_new, q_ref));
        end
        checks++;
        if (len_new !== len_ref) begin
            note_fail($sformatf("bitlen v %0d got %0d want %0d", vv, len_new, len_ref));
        end
    endtask

    task automatic run_mul(input logic signed [63:0] aa, input logic signed [63:0] bb);
        logic signed [63:0] want;
        int w;
        want = aa * bb;
        @(negedge clk);
        mul_a = aa; mul_b = bb; mul_start = 1'b1;
        @(negedge clk);
        mul_start = 1'b0;
        w = 0;
        while (mul_done !== 1'b1 && w < 40) begin @(negedge clk); w++; end
        checks++;
        if (mul_done !== 1'b1) note_fail($sformatf("mul timeout a %0d b %0d", aa, bb));
        else if (mul_p !== want) note_fail($sformatf("mul a %0d b %0d got %0d want %0d", aa, bb, mul_p, want));
        @(negedge clk);
    endtask

    initial begin
        logic signed [63:0] edge_v[0:7];
        edge_v[0] = 64'sd0;
        edge_v[1] = 64'sd1;
        edge_v[2] = -64'sd1;
        edge_v[3] = 64'sd2;
        edge_v[4] = -64'sd2;
        edge_v[5] = 64'sh7FFF_FFFF_FFFF_FFFF;
        edge_v[6] = -64'sh8000_0000_0000_0000;
        edge_v[7] = 64'sd123456789012345;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        for (int i = 0; i < 8; i++) begin
            run_case(2'd0, edge_v[i], 9'sd0);
            run_case(2'd0, edge_v[i], 9'sd63);
            run_case(2'd0, edge_v[i], -9'sd63);
            run_case(2'd1, edge_v[i], 9'sd0);
            run_case(2'd1, edge_v[i], 9'sd1);
            run_case(2'd1, edge_v[i], 9'sd62);
            run_case(2'd2, edge_v[i], 9'sd0);
            run_case(2'd2, edge_v[i], 9'sd63);
        end
        for (int i = 0; i < 400; i++) begin
            logic [63:0] rv;
            logic [8:0] rs;
            logic [1:0] rm;
            rv = {$urandom(), $urandom()};
            rm = $urandom_range(0, 2);
            if (rm == 2'd0) rs = 9'($signed($urandom_range(0, 126)) - 63);
            else if (rm == 2'd1) rs = 9'($urandom_range(0, 62));
            else rs = 9'($urandom_range(0, 63));
            run_case(rm, $signed(rv), rs);
        end
        for (int i = 0; i < 8; i++) begin
            run_mul(edge_v[i], edge_v[i]);
            run_mul(edge_v[i], 64'sd58982);
            run_mul(edge_v[i], 64'sd6554);
        end
        for (int i = 0; i < 400; i++) begin
            logic [63:0] ra, rb;
            if (i % 4 == 0) begin ra = $urandom(); rb = $urandom_range(0, 255); end
            else if (i % 4 == 1) begin ra = $urandom_range(0, 65535); rb = $urandom_range(0, 65535); end
            else if (i % 4 == 2) begin ra = {16'd0, $urandom_range(0, 65535), $urandom_range(0, 65535)}; rb = {$urandom_range(0,15) == 0 ? 16'd0 : 16'd0, 8'd0, $urandom_range(0,255)}; end
            else begin ra = $urandom_range(0, 2097151); rb = $urandom_range(0, 2097151); end
            run_mul($signed(ra), $signed(rb));
        end
        if (fails == 0)
            $display(" PASS: opt_fast %0d checks, 0 failures", checks);
        else
            $display("FAIL: opt_fast %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
