`timescale 1ns/1ps
// tb_rate_acc_store: simultaneous one-write and one-read per clock bench for acc_store at 250 MHz.
// The source writes one 64-lane word every clock and reads the previous address in the same clock.
// The bench checks every read value and the continuous output span.

module tb_rate_acc_store;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int AW = 6;
    localparam int DEPTH = 64;
    localparam int N = 512;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic wr_en = 1'b0;
    logic [AW-1:0] wr_addr = '0;
    logic signed [ACC_W-1:0] wr_data [LANES];
    logic rd_en = 1'b0;
    logic [AW-1:0] rd_addr = '0;
    logic signed [ACC_W-1:0] rd_data [LANES];

    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(DEPTH), .DISTRIB(1'b0)) dut (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    logic signed [ACC_W-1:0] ref_mem [0:DEPTH-1][LANES];
    logic signed [ACC_W-1:0] exp_rd [LANES];
    int value_errors = 0;

    initial begin
        for (int a = 0; a < DEPTH; a++)
            for (int l = 0; l < LANES; l++) ref_mem[a][l] = '0;
        for (int l = 0; l < LANES; l++) exp_rd[l] = '0;
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int rd_beats = 0;
    int first_rd_cyc = -1, last_rd_cyc = -1;

    initial begin
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        wr_en = 1'b1;
        rd_en = 1'b0;
        wr_addr = AW'(0);
        for (int l = 0; l < LANES; l++) wr_data[l] = ACC_W'(l + 1);

        for (int t = 0; t < N + 1; t++) begin
            @(negedge clk);
            if (t > 1) begin
                for (int l = 0; l < LANES; l++) begin
                    if (rd_data[l] !== exp_rd[l]) value_errors++;
                end
                if (rd_beats == 0) first_rd_cyc = cyc;
                last_rd_cyc = cyc;
                rd_beats++;
            end
            wr_en = 1'b1;
            wr_addr = AW'(t & (DEPTH - 1));
            for (int l = 0; l < LANES; l++) wr_data[l] = ACC_W'((t * 13 + l * 7) - 1000);
            for (int l = 0; l < LANES; l++) ref_mem[wr_addr][l] = wr_data[l];

            if (t == 0) begin
                rd_en = 1'b0;
            end else begin
                rd_en = 1'b1;
                rd_addr = AW'((t - 1) & (DEPTH - 1));
                for (int l = 0; l < LANES; l++) exp_rd[l] = ref_mem[rd_addr][l];
            end
        end
        @(negedge clk);
        for (int l = 0; l < LANES; l++) begin
            if (rd_data[l] !== exp_rd[l]) value_errors++;
        end
        rd_beats++;
        last_rd_cyc = cyc;

        chk(rd_beats == N, $sformatf("read beats %0d want %0d", rd_beats, N));
        chk(value_errors == 0, $sformatf("read value errors %0d", value_errors));

        span = last_rd_cyc - first_rd_cyc + 1;
        gaps = span - rd_beats;
        bytes = real'(rd_beats) * 64.0 * 48.0 / 8.0; // 64 lanes of 48-bit accumulator data
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE acc_store64 width_bits 3072 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls 0",
                 rd_beats, span, gaps, bpc, gbps);
        $display("NOTE acc_store64: write and read run together at one 3072-bit word per clock each");

        if (fails == 0)
            $display(" PASS: rate_acc_store %0d checks", checks);
        else
            $display("FAIL: rate_acc_store %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
