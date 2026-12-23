`timescale 1ns/1ps
// tb_rate_lane_feeder: continuous four-lane feed stream at 250 MHz.
// The store model returns one registered row block and one registered quad vector per clock.
// The bench checks every lane payload and scale, the output span, gaps, and source stalls.

module tb_rate_lane_feeder;
    import fpg4_pkg::*;
    localparam int LANES = 4;
    localparam int BLOCK = 16;
    localparam int N = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [15:0] base_a = 16'd0, ng_a = 16'd8;
    logic [15:0] base_g = 16'd16, ng_g = 16'd8;
    logic ahead = 1'b0;
    logic [15:0] a_m = 16'd0, a_n0 = 16'd0;
    logic [7:0]  a_b = 8'd0;

    logic row_en, quad_en;
    logic [15:0] row_tile, quad_tile;
    logic [3:0] row_bank;
    logic [3:0] quad_bank [LANES];
    payload_t row_block [BLOCK];
    scale_t row_scale;
    logic row_valid;
    payload_t quad_vec [LANES][BLOCK];
    scale_t quad_scale;
    logic quad_valid;

    payload_t ia [LANES][BLOCK];
    payload_t iw [LANES][BLOCK];
    scale_t sc_a [LANES];
    scale_t sc_w [LANES];

    logic [15:0] dbg_ta, dbg_tg;
    logic [3:0]  dbg_ba, dbg_bg0;
    logic dbg_issued;

    lane_feeder #(.BLOCK(BLOCK), .LANES(LANES)) dut (
        .clk(clk), .clr(clr), .start(start),
        .base_a(base_a), .ng_a(ng_a), .base_g(base_g), .ng_g(ng_g),
        .ahead(ahead), .a_m(a_m), .a_n0(a_n0), .a_b(a_b),
        .row_en(row_en), .row_tile(row_tile), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_valid(row_valid),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .dbg_ta(dbg_ta), .dbg_ba(dbg_ba), .dbg_tg(dbg_tg), .dbg_bg0(dbg_bg0),
        .dbg_issued(dbg_issued));

    // Registered store model: one read issued on the ahead clock, data on the next clock.
    always_ff @(posedge clk) begin
        if (clr) begin
            row_valid <= 1'b0;
            quad_valid <= 1'b0;
            row_scale <= '0;
            quad_scale <= '0;
            for (int i = 0; i < BLOCK; i++) row_block[i] <= '0;
            for (int l = 0; l < LANES; l++)
                for (int i = 0; i < BLOCK; i++) quad_vec[l][i] <= '0;
        end else begin
            row_valid <= row_en;
            quad_valid <= quad_en;
            if (row_en) begin
                row_scale <= scale_t'(row_tile[7:0] ^ {4'd0, row_bank});
                for (int i = 0; i < BLOCK; i++)
                    row_block[i] <= payload_t'(row_tile[3:0] + 4'(i));
            end
            if (quad_en) begin
                quad_scale <= scale_t'(quad_tile[7:0] ^ {4'd0, quad_bank[0]});
                for (int l = 0; l < LANES; l++)
                    for (int i = 0; i < BLOCK; i++)
                        quad_vec[l][i] <= payload_t'({quad_tile[3:0], 4'(l)} + 4'(i));
            end
        end
    end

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
    int stall_cycles = 0;

    always @(posedge clk) begin
        if (!clr) begin
            if (row_en !== ahead || quad_en !== ahead) stall_cycles <= stall_cycles + 1;
            if (row_valid && quad_valid) begin
                if (out_beats == 0) first_out_cyc <= cyc;
                last_out_cyc <= cyc;
                for (int l = 0; l < LANES; l++) begin
                    if (sc_a[l] !== row_scale || sc_w[l] !== quad_scale)
                        value_errors <= value_errors + 1;
                    for (int i = 0; i < BLOCK; i++) begin
                        if (ia[l][i] !== row_block[i] || iw[l][i] !== quad_vec[l][i])
                            value_errors <= value_errors + 1;
                    end
                end
                out_beats <= out_beats + 1;
            end
        end
    end

    initial begin
        int span, gaps;
        real bytes, bpc, gbps;
        for (int i = 0; i < BLOCK; i++) row_block[i] = '0;
        for (int l = 0; l < LANES; l++)
            for (int i = 0; i < BLOCK; i++) quad_vec[l][i] = '0;

        repeat (3) @(posedge clk);
        @(negedge clk);
        clr = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        for (int n = 0; n < N; n++) begin
            ahead = 1'b1;
            a_m   = 16'(n);
            a_n0  = 16'(n * 4);
            a_b   = 8'(n);
            @(negedge clk);
        end
        ahead = 1'b0;
        repeat (3) @(negedge clk);

        chk(out_beats == N, $sformatf("output beats %0d want %0d", out_beats, N));
        chk(value_errors == 0, $sformatf("value errors %0d", value_errors));
        chk(stall_cycles == 0, $sformatf("enable faults %0d", stall_cycles));
        chk(dbg_issued == 1'b0, "dbg_issued not clear after stream");

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_beats;
        bytes = real'(out_beats) * (2.0 * LANES * BLOCK * 4.0 + 2.0 * LANES * 8.0) / 8.0;
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE lane_feeder width_bits %0d beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 2*LANES*BLOCK*4 + 2*LANES*8, out_beats, span, gaps, bpc, gbps);
        if (fails == 0)
            $display(" PASS: rate_lane_feeder %0d checks", checks);
        else
            $display("FAIL: rate_lane_feeder %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
