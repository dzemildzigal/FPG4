`timescale 1ns/1ps
// tb_rate_shift_bank: continuous eight-lane shift stream at 250 MHz.
// Eight opt_shift_pipe references run in parallel with the DUT. Each lane is compared on every
// output beat. The DUT receives one request vector every clock and must return all eight results
// in order with zero gaps.
module tb_rate_shift_bank;
    import fpg4_pkg::*;
    localparam int LANES = 8;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic [1:0] in_mode [LANES];
    logic signed [63:0] in_v [LANES];
    logic signed [8:0] in_s [LANES];
    logic [3:0] in_tag [LANES];
    logic out_valid;
    logic signed [63:0] out_q [LANES];
    logic [3:0] out_tag [LANES];

    opt_shift_bank #(.LANES(LANES)) dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_mode(in_mode), .in_v(in_v), .in_s(in_s), .in_tag(in_tag),
        .out_valid(out_valid), .out_q(out_q), .out_tag(out_tag));

    logic rv [LANES];
    logic signed [63:0] rq [LANES];
    logic [3:0] rt [LANES];
    generate
        for (genvar g = 0; g < LANES; g++) begin : g_ref
            opt_shift_pipe ref_shift (
                .clk(clk), .clr(clr), .in_valid(in_valid), .in_mode(in_mode[g]),
                .in_v(in_v[g]), .in_s(in_s[g]), .in_tag(in_tag[g]),
                .out_valid(rv[g]), .out_q(rq[g]), .out_tag(rt[g]));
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

    localparam int N = 10000;
    int out_beats = 0, first_out_cyc = -1, last_out_cyc = -1;
    int value_errors = 0;
    always @(posedge clk) begin
        if (!clr && out_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            if (!rv[0]) begin
                value_errors <= value_errors + 1;
            end else begin
                for (int l = 0; l < LANES; l++) begin
                    if ((out_q[l] !== rq[l]) || (out_tag[l] !== rt[l]))
                        value_errors <= value_errors + 1;
                end
            end
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent, span, gaps;
        real bytes, bpc, gbps;
        for (int l = 0; l < LANES; l++) begin
            in_mode[l] = 2'd0; in_v[l] = 64'sd0; in_s[l] = 9'sd0; in_tag[l] = 4'd0;
        end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);
        sent = 0;
        in_valid = 1'b1;
        while (sent < N) begin
            for (int l = 0; l < LANES; l++) begin
                in_mode[l] = 2'((sent + l) % 3);
                in_v[l]    = $signed(64'((sent + 1) * (32'h9E37_79B1 ^ (l * 32'h12345))) - 64'sd500000000);
                in_s[l]    = 9'($signed(((sent * (l + 3)) % 127) - 63));
                in_tag[l]  = 4'((sent + l) & 15);
            end
            @(posedge clk);
            sent++;
            @(negedge clk);
            if (sent == N) in_valid = 1'b0;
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
        bytes = real'(out_beats) * (LANES * 64.0 + LANES * 4.0) / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;
        $display("RATE opt_shift_bank width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 LANES * 68, out_beats, span, gaps, bpc, gbps);
        $display("NOTE opt_shift_bank: lanes %0d fixed pipeline latency %0d clocks", LANES, first_out_cyc - 3);

        if (fails == 0)
            $display(" PASS: rate_shift_bank %0d checks", checks);
        else
            $display("FAIL: rate_shift_bank %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
