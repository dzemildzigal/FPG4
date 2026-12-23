`timescale 1ns/1ps
// tb_rate_collector64: continuous block stream bench for collector_pipe64 at 250 MHz.
// The source supplies one 16-value block every clock with block index 0..3 repeating.
// The sink accepts every output block. The bench checks output count, block order, and zero overflow.

module tb_rate_collector64;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
    localparam int NBLOCKS = 1024;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic [1:0] in_block = 2'd0;
    logic signed [ACC_W:0] in_sum [BLOCK];
    logic in_relu = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1;
    logic [1:0] rq_mode = 2'd0;
    logic [ACC_W-1:0] rq_mask = '0;
    logic out_valid;
    logic [1:0] out_block;
    payload_t out_p [BLOCK];
    scale_t out_scale;
    logic out_clip;
    logic [31:0] overflow;
    logic ext_out_valid;
    payload_t ext_out_p [BLOCK];
    scale_t ext_out_scale;
    logic ext_out_clip;
    logic signed [ACC_W-1:0] ext_v_zero [BLOCK];
    logic ext_vs_zero [BLOCK];

    collector_pipe64 #(.FMT(SCALE_UE6M2), .LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_block(in_block), .in_sum(in_sum), .in_relu(in_relu),
        .p_exp(p_exp), .up(up), .rq_mode(rq_mode), .rq_mask(rq_mask),
        .out_valid(out_valid), .out_block(out_block), .out_p(out_p), .out_scale(out_scale),
        .out_clip(out_clip), .overflow(overflow),
        .ext_start(1'b0), .ext_p_exp(9'sd0), .ext_up(1'b0), .ext_v(ext_v_zero), .ext_vs(ext_vs_zero),
        .ext_amax('0), .ext_out_valid(ext_out_valid), .ext_out_p(ext_out_p),
        .ext_out_scale(ext_out_scale), .ext_out_clip(ext_out_clip));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1, first_in_cyc = -1;
    int seq_errors = 0;

    always @(posedge clk) begin
        if (!clr) begin
            if (in_valid && first_in_cyc < 0) first_in_cyc <= cyc;
            if (out_valid) begin
                if (out_beats == 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                if (out_block !== 2'(out_beats & 3)) seq_errors <= seq_errors + 1;
                out_beats <= out_beats + 1;
            end
        end
    end

    initial begin
        int sent;
        int span, gaps;
        real bytes, bpc, gbps;

        for (int i = 0; i < BLOCK; i++) begin
            ext_v_zero[i] = '0;
            ext_vs_zero[i] = 1'b0;
        end

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        sent = 0;
        while (sent < NBLOCKS) begin
            @(negedge clk);
            in_valid = 1'b1;
            in_block = 2'(sent & 3);
            for (int i = 0; i < BLOCK; i++) begin
                in_sum[i] = ($signed(sent[5:0]) - 6'sd20) * 48'sd97 + 49'(i * 13 - 50);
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
        chk(seq_errors == 0, $sformatf("block order errors %0d", seq_errors));
        chk(overflow == 32'd0, $sformatf("overflow count %0d", overflow));
        chk((first_out_cyc - first_in_cyc) == 24, $sformatf("latency %0d want 24", first_out_cyc - first_in_cyc));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * (16.0 * 4.0 + 8.0 + 1.0) / 8.0; // 16 payloads, scale, clip
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE collector_pipe64 width_bits 73 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE collector_pipe64: fixed input-to-output latency %0d clocks", first_out_cyc - first_in_cyc);

        if (fails == 0)
            $display(" PASS: rate_collector64 %0d checks", checks);
        else
            $display("FAIL: rate_collector64 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
