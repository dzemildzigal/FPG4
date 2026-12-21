`timescale 1ns/1ps
module tb_rec_axi_rd;
    import fpg4_pkg::*;

    localparam int NW = 32;
    localparam int NS = 4;
    localparam int MB = 16;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic start = 1'b0;
    logic [31:0] base_addr = 32'd0;
    logic [31:0] stride = 32'd0;
    logic [31:0] nrec = 32'd0;
    logic [4:0] rd_idx = 5'd0;
    logic [63:0] rd_data;
    logic rec_valid, take = 1'b0;
    logic busy, done, err;
    logic [31:0] beats, bursts;

    logic [31:0] araddr;
    logic [7:0] arlen;
    logic [2:0] arsize;
    logic [1:0] arburst;
    logic arlock;
    logic [3:0] arcache;
    logic [2:0] arprot;
    logic [3:0] arqos, arregion;
    logic arvalid, arready;
    logic [63:0] rdata;
    logic [1:0] rresp;
    logic rlast, rvalid, rready;

    rec_axi_rd #(.NWORD(NW), .AXI_AW(32), .NSLOT(NS), .MAX_BURST(MB), .MAX_OUT(8)) dut (
        .clk(clk), .clr(clr), .start(start), .base_addr(base_addr), .stride(stride), .nrec(nrec),
        .rd_idx(rd_idx), .rd_data(rd_data), .rec_valid(rec_valid), .take(take),
        .busy(busy), .done(done), .err(err), .beats(beats), .bursts(bursts),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst),
        .m_axi_arlock(arlock), .m_axi_arcache(arcache), .m_axi_arprot(arprot),
        .m_axi_arqos(arqos), .m_axi_arregion(arregion), .m_axi_arvalid(arvalid),
        .m_axi_arready(arready), .m_axi_rdata(rdata), .m_axi_rresp(rresp),
        .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready));

    // ------------------------------------------------------------------ pipelined slave model
    logic [63:0] mem [0:16383];
    logic [31:0] q_addr [0:15];
    logic [7:0]  q_len  [0:15];
    int q_head = 0, q_tail = 0, q_count = 0;
    int max_out = 0;
    int cur_beat = 0;
    logic [31:0] cur_addr;
    logic [7:0]  cur_len;
    logic serving = 1'b0;
    logic err_inject = 1'b0;
    int ar_count = 0;
    logic [31:0] ar_log_addr [0:63];
    logic [7:0]  ar_log_len  [0:63];

    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire r_last_hs = r_hs && rlast;

    assign arready = (q_count < 12);
    assign rvalid  = serving;
    assign rdata   = mem[((cur_addr >> 3) + 32'(cur_beat)) & 32'h3FFF];
    assign rlast   = serving && (cur_beat == int'(cur_len));
    assign rresp   = err_inject ? 2'b10 : 2'b00;

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 0; q_tail <= 0; q_count <= 0; serving <= 1'b0; cur_beat <= 0;
        end else begin
            if (ar_hs) begin
                q_addr[q_tail[3:0]] <= araddr;
                q_len[q_tail[3:0]]  <= arlen;
                q_tail <= q_tail + 1;
                if (ar_count < 64) begin
                    ar_log_addr[ar_count] <= araddr;
                    ar_log_len[ar_count]  <= arlen;
                end
                ar_count <= ar_count + 1;
                if (q_count + 1 > max_out) max_out <= q_count + 1;
            end
            if (r_hs) begin
                if (rlast) begin
                    q_head <= q_head + 1;
                    serving <= 1'b0;
                    cur_beat <= 0;
                end else begin
                    cur_beat <= cur_beat + 1;
                end
            end
            case ({ar_hs, r_last_hs})
                2'b10: q_count <= q_count + 1;
                2'b01: q_count <= q_count - 1;
                default: ;
            endcase
            if (!serving && q_count > 0 && !(ar_hs && q_count == 0)) begin
                serving  <= 1'b1;
                cur_addr <= q_addr[q_head[3:0]];
                cur_len  <= q_len[q_head[3:0]];
                cur_beat <= 0;
            end
        end
    end

    int fails = 0, checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    task automatic drive_start(input logic [31:0] b, input logic [31:0] st, input logic [31:0] nr);
        begin
            @(negedge clk);
            base_addr = b;
            stride = st;
            nrec = nr;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
        end
    endtask

    // The consumer takes one record and compares every word against memory at the record's byte address.
    task automatic take_and_check(input int idx, input logic [31:0] b, input logic [31:0] st);
        logic [63:0] exp;
        int fails_before;
        begin
            fails_before = fails;
            while (!rec_valid) @(negedge clk);
            for (int w = 0; w < NW; w++) begin
                rd_idx = 5'(w);
                @(posedge clk);
                @(negedge clk);
                exp = mem[((b + 32'(idx) * st + 32'(w) * 8) >> 3) & 32'h3FFF];
                if (rd_data !== exp) begin
                    fails++;
                    if (fails - fails_before < 4)
                        $display("FAIL: rec %0d word %0d got %016h want %016h", idx, w, rd_data, exp);
                end
            end
            checks++;
            take = 1'b1;
            @(posedge clk);
            @(negedge clk);
            take = 1'b0;
        end
    endtask

    task automatic wait_done(input int limit);
        int n;
        begin
            n = 0;
            while (!done && n < limit) begin
                @(posedge clk);
                n++;
            end
            chk(done, "wait_done timeout");
            @(negedge clk);
        end
    endtask

    initial begin
        for (int i = 0; i < 16384; i++)
            mem[i] = 64'hCAFE_0000_0000_0000 ^ (64'(i) * 64'h9E37_79B9_7F4A_7C15);

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // Case 1: 3 records, stride 0x180, each split into two 16-beat bursts.
        ar_count = 0; max_out = 0;
        drive_start(32'h0000_1000, 32'h0000_0180, 32'd3);
        for (int r = 0; r < 3; r++)
            take_and_check(r, 32'h0000_1000, 32'h0000_0180);
        wait_done(200);
        chk(beats == 32'd96, $sformatf("case1 beats %0d", beats));
        chk(bursts == 32'd6, $sformatf("case1 bursts %0d", bursts));
        chk(ar_count == 6, $sformatf("case1 ar_count %0d", ar_count));
        chk(ar_log_addr[0] == 32'h1000 && ar_log_len[0] == 8'd15, "case1 burst0");
        chk(ar_log_addr[1] == 32'h1080 && ar_log_len[1] == 8'd15, "case1 burst1");
        chk(ar_log_addr[2] == 32'h1180 && ar_log_len[2] == 8'd15, "case1 burst2");
        chk(ar_log_addr[3] == 32'h1200 && ar_log_len[3] == 8'd15, "case1 burst3");
        chk(ar_log_addr[4] == 32'h1300 && ar_log_len[4] == 8'd15, "case1 burst4");

        // Case 2: a record that crosses a 4 KB page boundary.
        ar_count = 0;
        drive_start(32'h0000_1FE8, 32'h0000_0100, 32'd1);
        take_and_check(0, 32'h0000_1FE8, 32'h0000_0100);
        wait_done(200);
        chk(beats == 32'd32, $sformatf("case2 beats %0d", beats));
        chk(bursts == 32'd3, $sformatf("case2 bursts %0d", bursts));
        chk(ar_log_addr[0] == 32'h1FE8 && ar_log_len[0] == 8'd2,  "case2 burst0");
        chk(ar_log_addr[1] == 32'h2000 && ar_log_len[1] == 8'd15, "case2 burst1");
        chk(ar_log_addr[2] == 32'h2080 && ar_log_len[2] == 8'd12, "case2 burst2");

        // Case 3: prefetch fills four slots and stops issuing while the consumer is stalled.
        ar_count = 0; max_out = 0;
        drive_start(32'h0000_5000, 32'h0000_0100, 32'd6);
        repeat (300) @(posedge clk);
        @(negedge clk);
        chk(bursts == 32'd8, $sformatf("case3 prefetch bursts %0d", bursts));
        chk(ar_count == 8, $sformatf("case3 prefetch ar_count %0d", ar_count));
        chk(rec_valid === 1'b1, "case3 first slot valid");
        for (int r = 0; r < 6; r++)
            take_and_check(r, 32'h0000_5000, 32'h0000_0100);
        wait_done(400);
        chk(beats == 32'd192, $sformatf("case3 beats %0d", beats));
        chk(bursts == 32'd12, $sformatf("case3 bursts %0d", bursts));
        chk(max_out >= 2, $sformatf("case3 outstanding reached %0d", max_out));

        // Case 4: a non-OKAY read response sticks, and the next start clears it.
        err_inject = 1'b1;
        drive_start(32'h0000_6000, 32'h0000_0100, 32'd1);
        take_and_check(0, 32'h0000_6000, 32'h0000_0100);
        wait_done(200);
        chk(err === 1'b1, "case4 error sticky");
        err_inject = 1'b0;
        drive_start(32'h0000_7000, 32'h0000_0100, 32'd1);
        take_and_check(0, 32'h0000_7000, 32'h0000_0100);
        wait_done(200);
        chk(err === 1'b0, "case4 error cleared by next start");

        // Case 5: zero records finishes without an AXI request.
        ar_count = 0;
        drive_start(32'h0000_8000, 32'h0000_0100, 32'd0);
        chk(done === 1'b1, "case5 done for zero records");
        repeat (3) @(posedge clk);
        @(negedge clk);
        chk(beats == 32'd0 && bursts == 32'd0 && ar_count == 0, "case5 no requests");

        if (fails == 0) $display(" PASS: rec_axi_rd %0d checks", checks);
        else $display("FAIL: rec_axi_rd %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
