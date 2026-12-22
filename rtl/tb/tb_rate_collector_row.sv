`timescale 1ns/1ps
// tb_rate_collector_row: continuous 64-lane row collector bench at 250 MHz.
// Source supplies one 64-value row every clock. Sink accepts one 512-bit vector every clock.
// Four parallel collector_pipe64 references check every field of all four block records.

module tb_rate_collector_row;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
    localparam int NBLK = LANES / BLOCK;
    localparam int RECW = BLOCK * 4 + 8 + 1;
    localparam int NROWS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic signed [ACC_W:0] in_sum[LANES];
    logic in_relu = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1;
    logic [1:0] rq_mode = 2'd0;
    logic [ACC_W-1:0] rq_mask = '0;
    logic out_valid;
    logic [511:0] out_vec;
    logic [31:0] overflow;

    collector_row64 #(.FMT(SCALE_UE6M2), .LANES(LANES), .BLOCK(BLOCK), .VEC_W(512)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .in_sum(in_sum), .in_relu(in_relu),
        .p_exp(p_exp), .up(up), .rq_mode(rq_mode), .rq_mask(rq_mask),
        .out_valid(out_valid), .out_vec(out_vec), .overflow(overflow));

    logic [NBLK-1:0] ref_valid;
    logic [1:0] ref_block[NBLK];
    payload_t ref_p[NBLK][BLOCK];
    scale_t ref_scale[NBLK];
    logic ref_clip[NBLK];
    logic [31:0] ref_ovf[NBLK];
    for (genvar g = 0; g < NBLK; g++) begin : g_ref
        logic signed [ACC_W:0] rsum[BLOCK];
        logic signed [ACC_W-1:0] zv[BLOCK];
        logic zs[BLOCK];
        logic ev; payload_t ep[BLOCK]; scale_t es; logic ec;
        always_comb for (int i = 0; i < BLOCK; i++) begin
            rsum[i] = in_sum[g*BLOCK + i];
            zv[i] = '0; zs[i] = 1'b0;
        end
        collector_pipe64 #(.FMT(SCALE_UE6M2), .LANES(LANES), .BLOCK(BLOCK)) u_ref (
            .clk(clk), .clr(clr),
            .in_valid(in_valid), .in_block(2'(g)), .in_sum(rsum), .in_relu(in_relu),
            .p_exp(p_exp), .up(up), .rq_mode(rq_mode), .rq_mask(rq_mask),
            .out_valid(ref_valid[g]), .out_block(ref_block[g]),
            .out_p(ref_p[g]), .out_scale(ref_scale[g]),
            .out_clip(ref_clip[g]), .overflow(ref_ovf[g]),
            .ext_start(1'b0), .ext_p_exp(9'sd0), .ext_up(1'b0),
            .ext_v(zv), .ext_vs(zs), .ext_amax('0),
            .ext_out_valid(ev), .ext_out_p(ep), .ext_out_scale(es), .ext_out_clip(ec));
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_beats = 0;
    int first_out_cyc = -1, last_out_cyc = -1, first_in_cyc = -1;
    int value_errors = 0;
    logic all_ref_valid;

    always @(posedge clk) begin
        if (!clr) begin
            if (in_valid && first_in_cyc < 0) first_in_cyc <= cyc;
            if (out_valid) begin
                if (out_beats == 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                all_ref_valid = &ref_valid;
                if (!all_ref_valid) value_errors <= value_errors + 1;
                else begin
                    for (int g = 0; g < NBLK; g++) begin
                        for (int i = 0; i < BLOCK; i++)
                            if (out_vec[g*RECW + i*4 +: 4] !== 4'(ref_p[g][i]))
                                value_errors <= value_errors + 1;
                        if (out_vec[g*RECW + BLOCK*4 +: 8] !== 8'(ref_scale[g]))
                            value_errors <= value_errors + 1;
                        if (out_vec[g*RECW + BLOCK*4 + 8] !== ref_clip[g])
                            value_errors <= value_errors + 1;
                    end
                    if (out_vec[511:292] !== '0) value_errors <= value_errors + 1;
                    if (overflow !== (ref_ovf[0] + ref_ovf[1] + ref_ovf[2] + ref_ovf[3]))
                        value_errors <= value_errors + 1;
                end
                out_beats <= out_beats + 1;
            end
        end
    end

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    initial begin
        int sent;
        int span, gaps, latency;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        sent = 0;
        while (sent < NROWS) begin
            @(negedge clk);
            in_valid = 1'b1;
            for (int l = 0; l < LANES; l++)
                in_sum[l] = ($signed(sent[5:0]) - 6'sd20) * 48'sd97 + 49'(l * 13 - 50);
            sent++;
        end
        @(negedge clk);
        in_valid = 1'b0;

        begin : wait_out
            int w;
            w = 0;
            while ((out_beats < NROWS) && (w < 20000)) begin
                @(posedge clk);
                w++;
            end
        end

        chk(out_beats == NROWS, $sformatf("output beats %0d want %0d", out_beats, NROWS));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));
        chk(overflow == 32'd0, $sformatf("overflow count %0d", overflow));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        latency = first_out_cyc - first_in_cyc;
        bytes = real'(out_beats) * 512.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE collector_row64 width_bits 512 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE collector_row64: four 16-value blocks per row, fixed latency %0d clocks", latency);

        if (fails == 0)
            $display(" PASS: rate_collector_row %0d checks", checks);
        else
            $display("FAIL: rate_collector_row %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
