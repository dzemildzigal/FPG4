`timescale 1ns/1ps
// tb_stream_mon: exact counters for read and write AXI channels.
module tb_stream_mon;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1, start = 1'b0;

    logic arvalid = 0, arready = 0;
    logic [7:0] arlen = 8'd0;
    logic rvalid = 0, rready = 0, rlast = 0;
    logic awvalid = 0, awready = 0;
    logic [7:0] awlen = 8'd0;
    logic wvalid = 0, wready = 0, wlast = 0;
    logic bvalid = 0, bready = 0;

    logic [31:0] rd_bytes_req, rd_bytes_got, wr_bytes_req, wr_bytes_got;
    logic [31:0] rd_busy_cycles, wr_busy_cycles;
    logic [31:0] rd_req_stall_cycles, wr_req_stall_cycles;
    logic [31:0] r_master_stall_cycles, w_master_stall_cycles, b_stall_cycles;
    logic [31:0] rd_outstanding, rd_max_outstanding;
    logic [31:0] wr_outstanding, wr_max_outstanding;

    stream_mon dut (
        .clk(clk), .clr(clr), .start(start),
        .arvalid(arvalid), .arready(arready), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rlast(rlast),
        .awvalid(awvalid), .awready(awready), .awlen(awlen),
        .wvalid(wvalid), .wready(wready), .wlast(wlast),
        .bvalid(bvalid), .bready(bready),
        .rd_bytes_req(rd_bytes_req), .rd_bytes_got(rd_bytes_got),
        .wr_bytes_req(wr_bytes_req), .wr_bytes_got(wr_bytes_got),
        .rd_busy_cycles(rd_busy_cycles), .wr_busy_cycles(wr_busy_cycles),
        .rd_req_stall_cycles(rd_req_stall_cycles), .wr_req_stall_cycles(wr_req_stall_cycles),
        .r_master_stall_cycles(r_master_stall_cycles), .w_master_stall_cycles(w_master_stall_cycles),
        .b_stall_cycles(b_stall_cycles),
        .rd_outstanding(rd_outstanding), .rd_max_outstanding(rd_max_outstanding),
        .wr_outstanding(wr_outstanding), .wr_max_outstanding(wr_max_outstanding));

    int fails = 0, checks = 0;
    task automatic chk(input logic [31:0] got, input logic [31:0] exp, input string msg);
        checks++;
        if (got !== exp) begin
            fails++;
            $display("FAIL: %s got %0d want %0d", msg, got, exp);
        end
    endtask

    task automatic step();
        begin
            @(posedge clk);
            @(negedge clk);
        end
    endtask

    task automatic idle_all();
        begin
            arvalid = 0; arready = 0; rvalid = 0; rready = 0; rlast = 0;
            awvalid = 0; awready = 0; wvalid = 0; wready = 0; wlast = 0;
            bvalid = 0; bready = 0;
        end
    endtask

    initial begin
        idle_all();
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk);

        // cycle 1: one 8-beat AR accepted
        arvalid = 1; arready = 1; arlen = 8'd7; step();
        // cycle 2: AR held by the slave
        arready = 0; arlen = 8'd3; step();
        // cycle 3: R beat accepted
        arvalid = 0; arready = 0; rvalid = 1; rready = 1; rlast = 0; step();
        // cycle 4: R last beat held by the master
        rready = 0; rlast = 1; step();
        // cycle 5: R last beat accepted
        rready = 1; step();
        rvalid = 0; rlast = 0;

        // cycle 6: one 4-beat AW accepted
        awvalid = 1; awready = 1; awlen = 8'd3; step();
        // cycle 7: W beat accepted
        awvalid = 0; awready = 0; wvalid = 1; wready = 1; wlast = 0; step();
        // cycle 8: W held by the slave
        wready = 0; step();
        // cycle 9: W last accepted, B held by the master
        wready = 1; wlast = 1; bvalid = 1; bready = 0; step();
        // cycle 10: B accepted
        wvalid = 0; wlast = 0; bready = 1; step();
        bvalid = 0; bready = 0;

        chk(rd_bytes_req, 32'd64, "rd bytes req");
        chk(rd_bytes_got, 32'd16, "rd bytes got");
        chk(rd_busy_cycles, 32'd5, "rd busy cycles");
        chk(rd_req_stall_cycles, 32'd1, "rd req stall");
        chk(r_master_stall_cycles, 32'd1, "r master stall");
        chk(rd_outstanding, 32'd0, "rd outstanding");
        chk(rd_max_outstanding, 32'd1, "rd max outstanding");

        chk(wr_bytes_req, 32'd32, "wr bytes req");
        chk(wr_bytes_got, 32'd16, "wr bytes got");
        chk(wr_busy_cycles, 32'd5, "wr busy cycles");
        chk(wr_req_stall_cycles, 32'd0, "wr req stall");
        chk(w_master_stall_cycles, 32'd1, "w master stall");
        chk(b_stall_cycles, 32'd1, "b stall");
        chk(wr_outstanding, 32'd0, "wr outstanding");
        chk(wr_max_outstanding, 32'd1, "wr max outstanding");

        // Two read bursts in flight, accepted back to back.
        arvalid = 1; arready = 1; arlen = 8'd0; step();
        arlen = 8'd1; step();
        arvalid = 0; arready = 0;
        rvalid = 1; rready = 1; rlast = 1; step();
        step();
        rvalid = 0; rlast = 0;
        chk(rd_bytes_req, 32'd88, "rd bytes req 2");
        chk(rd_bytes_got, 32'd32, "rd bytes got 2");
        chk(rd_outstanding, 32'd0, "rd outstanding 2");
        chk(rd_max_outstanding, 32'd2, "rd max outstanding 2");

        // start clears all counters
        start = 1'b1; step();
        start = 1'b0; step();
        chk(rd_bytes_req, 32'd0, "start clears rd bytes req");
        chk(wr_bytes_req, 32'd0, "start clears wr bytes req");
        chk(rd_max_outstanding, 32'd0, "start clears rd max");
        chk(wr_max_outstanding, 32'd0, "start clears wr max");

        if (fails == 0) $display(" PASS: stream_mon %0d checks", checks);
        else $display("FAIL: stream_mon %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
