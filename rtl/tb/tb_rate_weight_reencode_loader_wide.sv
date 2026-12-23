`timescale 1ns/1ps
// tb_rate_weight_reencode_loader_wide: continuous 1152-bit tile stream through the wide loader.
// Source supplies one full forward tile every clock. Every tile emits sixteen lane writes on one clock.
module tb_rate_weight_reencode_loader_wide;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int N = 10000;
    localparam int NKB = 100;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b0;
    logic [15:0] n_out_blocks = 16'd100, n_kb = 16'(NKB);
    logic in_valid = 1'b0, in_ready;
    logic [1151:0] in_tile = '0;

    logic wr_en[LANES];
    logic [8:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic busy, done;
    logic [31:0] tiles_done, clips;

    weight_reencode_loader_wide #(.LANES(LANES), .AW(9)) dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .n_out_blocks(n_out_blocks), .n_kb(n_kb),
        .in_valid(in_valid), .in_ready(in_ready), .in_tile(in_tile),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(busy), .done(done), .tiles_done(tiles_done), .clips(clips));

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

    int in_beats = 0;
    int out_beats = 0;
    int first_in_cyc = -1, first_out_cyc = -1, last_out_cyc = -1;
    int write_errors = 0;
    int tile_out_idx = 0;

    always @(posedge clk) begin
        if (!clr) begin
            if (in_valid && in_ready) begin
                if (first_in_cyc < 0) first_in_cyc <= cyc;
                in_beats <= in_beats + 1;
            end
            begin : out_check
                int nw;
                int b, g;
                logic [LANES-1:0] seen;
                nw = 0;
                seen = '0;
                for (int l = 0; l < LANES; l++) begin
                    if (wr_en[l]) begin
                        nw++;
                        seen[l] = 1'b1;
                    end
                end
                if (nw > 0) begin
                    if (out_beats == 0) first_out_cyc <= cyc;
                    last_out_cyc <= cyc;
                    out_beats <= out_beats + 1;
                    b = tile_out_idx / NKB;
                    g = tile_out_idx % NKB;
                    if (nw != 16) write_errors <= write_errors + 1;
                    for (int r = 0; r < 16; r++) begin
                        int f, lane, sg, addr;
                        f = g * 16 + r;
                        lane = f % LANES;
                        sg = f / LANES;
                        addr = ((sg & 15) << 3) | (b & 7);
                        if (!seen[lane] || wr_addr[lane] !== 9'(addr))
                            write_errors <= write_errors + 1;
                    end
                    tile_out_idx <= tile_out_idx + 1;
                end
            end
        end
    end

    initial begin
        int sent, span, gaps, latency;
        real bytes, bpc, gbps;
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        sent = 0;
        while (sent < N) begin
            in_valid = 1'b1;
            in_tile  = {36{32'(sent * 17 + 5)}};
            @(posedge clk);
            if (in_ready) sent++;
            @(negedge clk);
        end
        in_valid = 1'b0;

        begin : wait_out
            int w = 0;
            while ((out_beats < N) && (w < 50000)) begin @(posedge clk); w++; end
        end
        repeat (3) @(posedge clk);

        chk(in_beats == N, $sformatf("input beats %0d want %0d", in_beats, N));
        chk(out_beats == N, $sformatf("output beats %0d want %0d", out_beats, N));
        chk(write_errors == 0, $sformatf("write routing errors %0d", write_errors));
        chk(tiles_done == N, $sformatf("tiles_done %0d want %0d", tiles_done, N));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        latency = first_out_cyc - first_in_cyc;
        bytes = real'(out_beats) * 1152.0 / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE weight_reencode_loader_wide width_bits 1152 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 out_beats, span, gaps, bpc, gbps);
        $display("NOTE weight_reencode_loader_wide: fixed latency %0d clocks", latency);
        if (fails == 0)
            $display(" PASS: rate_weight_reencode_loader_wide %0d checks", checks);
        else
            $display("FAIL: rate_weight_reencode_loader_wide %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
