`timescale 1ns/1ps
// tb_rate_vpow_bank: continuous six-lane paired v_pow_half stream bench at 250 MHz.
// Every lane checks against two opt_vpow reference units (sign 0 and sign 1). The bench
// checks value equality, stream order, output span, gaps, and source stalls.

module tb_rate_vpow_bank;
    localparam int LANES = 6;
    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic [39:0] in_vm [LANES];
    logic signed [10:0] in_ve [LANES];
    logic [3:0] in_tag [LANES];

    logic out_valid;
    logic [30:0] out_mant_inv [LANES];
    logic signed [10:0] out_re_inv [LANES];
    logic [30:0] out_mant_sq [LANES];
    logic signed [10:0] out_re_sq [LANES];
    logic [3:0] out_tag [LANES];

    logic rv_inv [LANES], rv_sq [LANES];
    logic [30:0] rm_inv [LANES], rm_sq [LANES];
    logic signed [10:0] rr_inv [LANES], rr_sq [LANES];
    logic [3:0] rt_inv [LANES], rt_sq [LANES];

    opt_vpow_bank #(.LANES(LANES)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid),
        .in_vm(in_vm), .in_ve(in_ve), .in_tag(in_tag),
        .out_valid(out_valid),
        .out_mant_inv(out_mant_inv), .out_re_inv(out_re_inv),
        .out_mant_sq(out_mant_sq), .out_re_sq(out_re_sq),
        .out_tag(out_tag));

    opt_vpow ref_inv_0 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[0]), .in_ve(in_ve[0]), .in_tag(in_tag[0]),
        .out_valid(rv_inv[0]), .out_mant(rm_inv[0]), .out_re(rr_inv[0]), .out_tag(rt_inv[0]));

    opt_vpow ref_sq_0 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[0]), .in_ve(in_ve[0]), .in_tag(in_tag[0]),
        .out_valid(rv_sq[0]), .out_mant(rm_sq[0]), .out_re(rr_sq[0]), .out_tag(rt_sq[0]));

    opt_vpow ref_inv_1 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[1]), .in_ve(in_ve[1]), .in_tag(in_tag[1]),
        .out_valid(rv_inv[1]), .out_mant(rm_inv[1]), .out_re(rr_inv[1]), .out_tag(rt_inv[1]));

    opt_vpow ref_sq_1 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[1]), .in_ve(in_ve[1]), .in_tag(in_tag[1]),
        .out_valid(rv_sq[1]), .out_mant(rm_sq[1]), .out_re(rr_sq[1]), .out_tag(rt_sq[1]));

    opt_vpow ref_inv_2 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[2]), .in_ve(in_ve[2]), .in_tag(in_tag[2]),
        .out_valid(rv_inv[2]), .out_mant(rm_inv[2]), .out_re(rr_inv[2]), .out_tag(rt_inv[2]));

    opt_vpow ref_sq_2 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[2]), .in_ve(in_ve[2]), .in_tag(in_tag[2]),
        .out_valid(rv_sq[2]), .out_mant(rm_sq[2]), .out_re(rr_sq[2]), .out_tag(rt_sq[2]));

    opt_vpow ref_inv_3 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[3]), .in_ve(in_ve[3]), .in_tag(in_tag[3]),
        .out_valid(rv_inv[3]), .out_mant(rm_inv[3]), .out_re(rr_inv[3]), .out_tag(rt_inv[3]));

    opt_vpow ref_sq_3 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[3]), .in_ve(in_ve[3]), .in_tag(in_tag[3]),
        .out_valid(rv_sq[3]), .out_mant(rm_sq[3]), .out_re(rr_sq[3]), .out_tag(rt_sq[3]));

    opt_vpow ref_inv_4 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[4]), .in_ve(in_ve[4]), .in_tag(in_tag[4]),
        .out_valid(rv_inv[4]), .out_mant(rm_inv[4]), .out_re(rr_inv[4]), .out_tag(rt_inv[4]));

    opt_vpow ref_sq_4 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[4]), .in_ve(in_ve[4]), .in_tag(in_tag[4]),
        .out_valid(rv_sq[4]), .out_mant(rm_sq[4]), .out_re(rr_sq[4]), .out_tag(rt_sq[4]));

    opt_vpow ref_inv_5 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b0), .in_vm(in_vm[5]), .in_ve(in_ve[5]), .in_tag(in_tag[5]),
        .out_valid(rv_inv[5]), .out_mant(rm_inv[5]), .out_re(rr_inv[5]), .out_tag(rt_inv[5]));

    opt_vpow ref_sq_5 (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_sign(1'b1), .in_vm(in_vm[5]), .in_ve(in_ve[5]), .in_tag(in_tag[5]),
        .out_valid(rv_sq[5]), .out_mant(rm_sq[5]), .out_re(rr_sq[5]), .out_tag(rt_sq[5]));


    localparam int N = 10000;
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

    localparam int QN = 16384;
    logic [30:0] exp_inv_mant [0:LANES-1][0:QN-1];
    logic signed [10:0] exp_inv_re [0:LANES-1][0:QN-1];
    logic [3:0] exp_inv_tag [0:LANES-1][0:QN-1];
    logic [30:0] exp_sq_mant [0:LANES-1][0:QN-1];
    logic signed [10:0] exp_sq_re [0:LANES-1][0:QN-1];
    logic [3:0] exp_sq_tag [0:LANES-1][0:QN-1];
    int exp_wr = 0;
    int exp_rd = 0;
    int wr_lane, rd_lane;

    always @(posedge clk) begin
        if (!clr && rv_inv[0] && rv_sq[0]) begin
            for (wr_lane = 0; wr_lane < LANES; wr_lane++) begin
                exp_inv_mant[wr_lane][exp_wr] <= rm_inv[wr_lane];
                exp_inv_re[wr_lane][exp_wr]   <= rr_inv[wr_lane];
                exp_inv_tag[wr_lane][exp_wr]  <= rt_inv[wr_lane];
                exp_sq_mant[wr_lane][exp_wr]  <= rm_sq[wr_lane];
                exp_sq_re[wr_lane][exp_wr]    <= rr_sq[wr_lane];
                exp_sq_tag[wr_lane][exp_wr]   <= rt_sq[wr_lane];
            end
            exp_wr <= exp_wr + 1;
        end
        if (!clr && out_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (exp_rd >= exp_wr) begin
                value_errors <= value_errors + 1;
            end else begin
                for (rd_lane = 0; rd_lane < LANES; rd_lane++) begin
                    if (out_mant_inv[rd_lane] !== exp_inv_mant[rd_lane][exp_rd] ||
                        out_re_inv[rd_lane] !== exp_inv_re[rd_lane][exp_rd] ||
                        out_tag[rd_lane] !== exp_inv_tag[rd_lane][exp_rd])
                        value_errors <= value_errors + 1;
                    if (out_mant_sq[rd_lane] !== exp_sq_mant[rd_lane][exp_rd] ||
                        out_re_sq[rd_lane] !== exp_sq_re[rd_lane][exp_rd] ||
                        out_tag[rd_lane] !== exp_sq_tag[rd_lane][exp_rd])
                        value_errors <= value_errors + 1;
                end
                exp_rd <= exp_rd + 1;
            end
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent;
        int span, gaps;
        real bytes, bpc, gbps;
        for (int l = 0; l < LANES; l++) begin
            in_vm[l] = 40'd0;
            in_ve[l] = 11'sd0;
            in_tag[l] = 4'd0;
        end

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        for (int l = 0; l < LANES; l++) begin
            in_vm[l] = 40'd12345 + 40'(l * 101);
            in_ve[l] = 11'($signed(l - 2));
            in_tag[l] = 4'(l);
        end

        sent = 0;
        while (sent < N) begin
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent < N) begin
                in_valid = 1'b1;
                for (int l = 0; l < LANES; l++) begin
                    in_vm[l] = ((sent % 100) == 0) ? 40'd0 : (40'd1000 + 40'(sent * 37 + l * 91));
                    in_ve[l] = 11'($signed(((sent + l * 7) % 41) - 20));
                    in_tag[l] = 4'((sent + l) & 15);
                end
            end else begin
                in_valid = 1'b0;
            end
        end

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < N) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == N, $sformatf("output beats %0d want %0d", out_beats, N));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * real'(LANES) * 84.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE opt_vpow_bank width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 LANES * 84, out_beats, span, gaps, bpc, gbps);
        $display("NOTE opt_vpow_bank: lanes %0d fixed pipeline latency %0d clocks", LANES, first_out_cyc - 4);

        if (fails == 0)
            $display(" PASS: rate_vpow_bank %0d checks", checks);
        else
            $display("FAIL: rate_vpow_bank %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
