`timescale 1ns/1ps
module tb_act_store;
    localparam int DEPTH = 2048, AW = 11;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic wr_en = 1'b0, rd_en = 1'b0;
    logic [AW-1:0] wr_addr = '0, rd_addr = '0;
    logic [71:0] wr_data = '0, rd_data;
    logic [15:0] wr_msk = '0, rd_msk;
    logic rd_valid;
    act_store #(.DEPTH(DEPTH), .AW(AW)) dut (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data), .wr_msk(wr_msk),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_msk(rd_msk), .rd_valid(rd_valid));
    int fails = 0, checks = 0;
    task automatic chk(input bit c, input string m);
        checks++; if (!c) begin fails++; $display("FAIL: %s", m); end
    endtask
    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        // write 64 addresses
        for (int i = 0; i < 64; i++) begin
            @(negedge clk);
            wr_en = 1'b1; wr_addr = AW'(i * 17); wr_data = {8'(i), 64'(i * 64'h123456789abcdef)};
            wr_msk = 16'(i * 257);
        end
        @(negedge clk); wr_en = 1'b0;
        // read all back with latency 1
        for (int i = 0; i < 64; i++) begin
            @(negedge clk);
            rd_en = 1'b1; rd_addr = AW'(i * 17);
            @(posedge clk); // read sampled at next posedge
            @(negedge clk);
            chk(rd_valid === 1'b1, $sformatf("rd_valid %0d", i));
            chk(rd_data === {8'(i), 64'(i * 64'h123456789abcdef)}, $sformatf("data %0d", i));
            chk(rd_msk === 16'(i * 257), $sformatf("msk %0d", i));
        end
        @(negedge clk); rd_en = 1'b0;
        if (fails == 0) $display(" PASS: act_store %0d checks", checks);
        else $display("FAIL: act_store %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
