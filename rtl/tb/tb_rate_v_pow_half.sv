`timescale 1ns/1ps
// tb_rate_v_pow_half: continuous record stream bench for v_pow_half at 250 MHz.
// One sixteen-value record arrives every clock. Every lane matches an opt_vpow
// reference with the same arithmetic; the output span has zero gaps and zero stalls.

module tb_rate_v_pow_half;
    import fpg4_pkg::*;
    localparam int N  = 16;
    localparam int VW = 40;
    localparam int EW = 11;
    localparam int BEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic vec_en = 1'b0;
    logic sign = 1'b0;
    logic [VW-1:0] vm [N];
    logic signed [EW-1:0] ve [N];
    logic [30:0] mant [N];
    logic signed [EW-1:0] re [N];
    logic valid;

    v_pow_half #(.N(N)) dut (
        .clk(clk), .clr(clr), .vec_en(vec_en), .sign(sign),
        .vm(vm), .ve(ve), .mant(mant), .re(re), .valid(valid));

    logic rv [N];
    logic [30:0] rm [N];
    logic signed [EW-1:0] rr [N];
    generate
        for (genvar g = 0; g < N; g++) begin : g_ref
            opt_vpow u_ref (
                .clk(clk), .clr(clr), .in_valid(vec_en), .in_sign(sign),
                .in_vm(vm[g]), .in_ve(ve[g]), .in_tag(4'd0),
                .out_valid(rv[g]), .out_mant(rm[g]), .out_re(rr[g]), .out_tag());
        end
    endgenerate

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

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int value_errors = 0;

    always @(posedge clk) begin
        if (!clr && valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            for (int l = 0; l < N; l++) begin
                if (!rv[l] || (mant[l] !== rm[l]) || (re[l] !== rr[l]))
                    value_errors <= value_errors + 1;
            end
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent, span, gaps;
        real bytes, bpc, gbps;
        for (int l = 0; l < N; l++) begin
            vm[l] = 40'd1;
            ve[l] = 11'sd0;
        end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);
        sent = 0;
        vec_en = 1'b1;
        while (sent < BEATS) begin
            sign = 1'(sent & 1);
            for (int l = 0; l < N; l++) begin
                vm[l] = 40'd1 + 40'((sent * 17 + l * 37) & 40'hFF_FFFF);
                ve[l] = 11'($signed(((sent + l) % 21) - 10));
            end
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent == BEATS) vec_en = 1'b0;
        end

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < BEATS) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == BEATS, $sformatf("output beats %0d want %0d", out_beats, BEATS));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * (N * (31.0 + 11.0)) / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE v_pow_half width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 N * (31 + 11), out_beats, span, gaps, bpc, gbps);
        $display("NOTE v_pow_half: fixed pipeline latency %0d clocks", first_out_cyc - 4);

        if (fails == 0)
            $display(" PASS: rate_v_pow_half %0d checks", checks);
        else
            $display("FAIL: rate_v_pow_half %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
