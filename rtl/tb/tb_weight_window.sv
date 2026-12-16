`timescale 1ns/1ps
module tb_weight_window;
    localparam int LANES = 4;
    localparam int AW = 9;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic wr_en[LANES];
    logic [AW-1:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic rd_en = 1'b0;
    logic [AW-1:0] rd_addr[LANES];
    logic [71:0] rd_data[LANES];

    weight_window #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data));

    int fails = 0, checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin fails++; $display("FAIL: %s", msg); end
    endtask

    initial begin
        for (int k = 0; k < LANES; k++) begin
            wr_en[k] = 1'b0; wr_addr[k] = '0; wr_data[k] = '0; rd_addr[k] = '0;
        end
        repeat (2) @(posedge clk);
        @(negedge clk);
        // Different address per lane on the same clock: proves the banks are independent.
        for (int k = 0; k < LANES; k++) begin
            wr_en[k] = 1'b1;
            wr_addr[k] = AW'(10 + k);
            wr_data[k] = 72'hA500_0000_0000_0000_00 + 72'(k);
        end
        @(negedge clk);
        for (int k = 0; k < LANES; k++) begin
            wr_en[k] = 1'b0;
            rd_addr[k] = AW'(10 + k);
        end
        rd_en = 1'b1;
        @(negedge clk);
        rd_en = 1'b0;
        for (int k = 0; k < LANES; k++)
            chk(rd_data[k] === (72'hA500_0000_0000_0000_00 + 72'(k)), $sformatf("lane %0d read %018h", k, rd_data[k]));

        // Write a dense pattern, read back in a different order, confirm each lane's own memory.
        for (int a = 0; a < 64; a++) begin
            @(negedge clk);
            for (int k = 0; k < LANES; k++) begin
                wr_en[k] = 1'b1;
                wr_addr[k] = AW'(a);
                wr_data[k] = {8'(a + k), 64'h1111_0000_0000_0000 + 64'(a * 100 + k)};
            end
        end
        @(negedge clk);
        for (int k = 0; k < LANES; k++) wr_en[k] = 1'b0;
        for (int a = 0; a < 64; a++) begin
            @(negedge clk);
            for (int k = 0; k < LANES; k++) begin
                rd_addr[k] = AW'(63 - a);
            end
            rd_en = 1'b1;
            @(negedge clk);
            rd_en = 1'b0;
            for (int k = 0; k < LANES; k++) begin
                logic [71:0] w;
                w = {8'((63 - a) + k), 64'h1111_0000_0000_0000 + 64'((63 - a) * 100 + k)};
                chk(rd_data[k] === w, $sformatf("lane %0d addr %0d got %018h want %018h", k, 63 - a, rd_data[k], w));
            end
        end

        // Simultaneous write and read to the same address: read returns the OLD word (read-first), the write lands.
        @(negedge clk);
        wr_en[0] = 1'b1; wr_addr[0] = AW'(7); wr_data[0] = 72'hDEAD_BEEF_1234_5678_9A;
        rd_en = 1'b1; rd_addr[0] = AW'(7);
        @(negedge clk);
        wr_en[0] = 1'b0; rd_en = 1'b0;
        chk(rd_data[0] === {8'(7), 64'h1111_0000_0000_0000 + 64'(7 * 100)}, "read-first old word");
        @(negedge clk);
        rd_en = 1'b1; rd_addr[0] = AW'(7);
        @(negedge clk);
        rd_en = 1'b0;
        chk(rd_data[0] === 72'hDEAD_BEEF_1234_5678_9A, "new word after write");

        if (fails == 0) $display(" PASS: weight_window %0d checks", checks);
        else $display("FAIL: weight_window %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
