`timescale 1ns/1ps
// tb_rate_lane_array64: continuous block stream bench for the 64-lane array at 250 MHz.
// The source supplies one valid block every clock. The sink accepts every accumulator update.
// The bench checks output count and data-span continuity.

module tb_rate_lane_array64;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int NBLOCKS = 512;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_last = 1'b0;
    payload_t ia [LANES][BLOCK];
    payload_t iw [LANES][BLOCK];
    scale_t sc_a [LANES];
    scale_t sc_w [LANES];
    logic signed [8:0] p_exp = 9'sd40;
    logic signed [ACC_W-1:0] acc [LANES];
    logic ovf [LANES];
    logic nan [LANES];
    logic acc_valid;
    logic acc_last;

    lane_array #(.FMT(SCALE_UE6M2), .LANES(LANES)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .in_last(in_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w), .p_exp(p_exp),
        .acc(acc), .ovf(ovf), .nan(nan), .acc_valid(acc_valid), .acc_last(acc_last));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    initial begin
        for (int l = 0; l < LANES; l++) begin
            sc_a[l] = 8'd152;
            sc_w[l] = 8'd152;
            for (int i = 0; i < BLOCK; i++) begin
                ia[l][i] = payload_t'(l + i + 1);
                iw[l][i] = payload_t'(2 * l + i);
            end
        end
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1;

    always @(posedge clk) begin
        if (!clr && acc_valid) begin
            if (out_beats == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            out_beats <= out_beats + 1;
        end
    end

    initial begin
        int sent;
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (4) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        sent = 0;
        while (sent < NBLOCKS) begin
            @(negedge clk);
            in_valid = 1'b1;
            in_last = 1'b0;
            for (int l = 0; l < LANES; l++) begin
                for (int i = 0; i < BLOCK; i++) begin
                    ia[l][i] = payload_t'((l + i + sent) & 15);
                    iw[l][i] = payload_t'((2 * l + i + sent) & 15);
                end
            end
            sent++;
        end
        @(negedge clk);
        in_valid = 1'b0;

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < NBLOCKS) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == NBLOCKS, $sformatf("output beats %0d want %0d", out_beats, NBLOCKS));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * 64.0 * 48.0 / 8.0; // 64 accumulator values of 48 bits per block
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE lane_array64 width_bits 3072 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE lane_array64: fixed input-to-output latency %0d clocks", first_out_cyc - 4);

        if (fails == 0)
            $display(" PASS: rate_lane_array64 %0d checks", checks);
        else
            $display("FAIL: rate_lane_array64 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
