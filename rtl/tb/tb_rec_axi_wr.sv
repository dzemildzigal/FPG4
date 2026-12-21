`timescale 1ns/1ps
// tb_rec_axi_wr: the record writer's bursts, its 4 KB split, its four buffers, and its two sticky faults.
//
// The model is a byte-addressed word memory behind a single-transaction AXI4 slave: it accepts one AW, takes the W
// beats at the address from AW, answers B, and can stall either channel on demand. Every word the DUT writes is
// checked against the value the bench sent, at the address `base + wr_addr*8` the descriptor implies.
//
// THE CASES:
//   1  one record of twelve words is one INCR burst of 12 beats at base + addr*8, in order, with wlast on the last beat
//   2  a record that crosses a 4 KB boundary splits into two bursts at the boundary (the first ends at 0xFFF)
//   3  two records back to back arrive correctly while wready stalls in a pattern (the second buffer absorbs it)
//   4  five records with the slave frozen: the fifth is dropped and `ovf` sticks high, the first four stay intact
//   5  a non-OKAY B response sets `berr` sticky
//   6  `start` latches the base: a later change to `base_addr` does not move the record

module tb_rec_axi_wr;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic        start = 1'b0;
    logic [31:0] base_addr = '0;
    logic        wr_en = 1'b0;
    logic [31:0] wr_addr = '0;
    logic [63:0] wr_data = '0;

    logic [31:0] awaddr;
    logic [7:0]  awlen;
    logic [2:0]  awsize;
    logic [1:0]  awburst;
    logic        awlock;
    logic [3:0]  awcache;
    logic [2:0]  awprot;
    logic [3:0]  awqos, awregion;
    logic        awvalid, awready;
    logic [63:0] wdata;
    logic [7:0]  wstrb;
    logic        wlast, wvalid, wready;
    logic [1:0]  bresp;
    logic        bvalid, bready;

    logic        busy, wr_stall, ovf, berr;
    logic [31:0] words, bursts;

    rec_axi_wr #(.AW(32), .NWORD(12), .AXI_AW(32)) dut (
        .clk(clk), .clr(clr), .start(start), .base_addr(base_addr),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .m_axi_awaddr(awaddr), .m_axi_awlen(awlen), .m_axi_awsize(awsize), .m_axi_awburst(awburst),
        .m_axi_awlock(awlock), .m_axi_awcache(awcache), .m_axi_awprot(awprot), .m_axi_awqos(awqos),
        .m_axi_awregion(awregion), .m_axi_awvalid(awvalid), .m_axi_awready(awready),
        .m_axi_wdata(wdata), .m_axi_wstrb(wstrb), .m_axi_wlast(wlast), .m_axi_wvalid(wvalid),
        .m_axi_wready(wready),
        .m_axi_bresp(bresp), .m_axi_bvalid(bvalid), .m_axi_bready(bready),
        .busy(busy), .wr_stall(wr_stall), .words(words), .bursts(bursts), .ovf(ovf), .berr(berr));

    // ------------------------------------------------------------------ the slave model
    // The model accepts several AW requests before their W beats arrive and keeps a B response queue. This lets the
    // bench see whether the new writer pipelines requests instead of waiting for B after every burst.
    logic [63:0] mem [0:8191];
    logic        aw_allow = 1'b1;
    logic        w_stall_mode = 1'b0;
    logic [1:0]  err_inject = 2'b00;
    logic [3:0]  stall_cnt = 4'd0;

    logic [31:0] aq_addr [0:7];
    logic [7:0]  aq_len  [0:7];
    logic [2:0]  aq_w = 0, aq_r = 0;
    logic [3:0]  aq_n = 0;
    logic [7:0]  wbeat = 0;
    logic [1:0]  bq_resp [0:7];
    logic [2:0]  bq_w = 0, bq_r = 0;
    logic [3:0]  bq_n = 0;

    logic [7:0]  blen [0:63];
    int          nb = 0;
    int          total_wbeats = 0;

    assign awready = aw_allow && (aq_n < 4'd8);
    assign wready  = (aq_n != 4'd0) && (!w_stall_mode || stall_cnt[0]);
    assign bvalid  = (bq_n != 4'd0);
    assign bresp   = bq_resp[bq_r];

    // A testbench model: `always @(posedge clk)`, not `always_ff`, because the bench itself initializes the sentinel
    // memory and the counters.
    always @(posedge clk) begin
        if (clr) begin
            aq_w <= 0; aq_r <= 0; aq_n <= 0;
            bq_w <= 0; bq_r <= 0; bq_n <= 0;
            wbeat <= 8'd0;
            stall_cnt <= 4'd0;
        end else begin
            stall_cnt <= stall_cnt + 4'd1;

            if (awvalid && awready) begin
                aq_addr[aq_w] <= awaddr;
                aq_len[aq_w]  <= awlen;
                if (nb < 64) blen[nb] <= awlen + 8'd1;
                nb <= nb + 1;
                aq_w <= aq_w + 3'd1;
            end

            if (wvalid && wready) begin
                mem[(aq_addr[aq_r] >> 3) + 32'(wbeat)] <= wdata;
                total_wbeats <= total_wbeats + 1;
                if (wlast) begin
                    bq_resp[bq_w] <= err_inject;
                    bq_w <= bq_w + 3'd1;
                    aq_r <= aq_r + 3'd1;
                    wbeat <= 8'd0;
                end else begin
                    wbeat <= wbeat + 8'd1;
                end
            end

            if (bvalid && bready) begin
                bq_r <= bq_r + 3'd1;
            end

            aq_n <= aq_n + ((awvalid && awready) ? 4'd1 : 4'd0) - ((wvalid && wready && wlast) ? 4'd1 : 4'd0);
            bq_n <= bq_n + ((wvalid && wready && wlast) ? 4'd1 : 4'd0) - ((bvalid && bready) ? 4'd1 : 4'd0);
        end
    end

    // ------------------------------------------------------------------ helpers
    int checks = 0, fails = 0;

    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 20) $display("FAIL: %s got %016h want %016h", what, got, exp);
        end
    endtask

    function automatic logic [63:0] pat(input int rec, input int w);
        pat = {16'(rec * 4096 + w * 17 + 1), 16'(w * 257 + 3), 16'(rec * 31 + w * 7 + 5), 16'(16'hbeef ^ (w * 37))};
    endfunction

    task automatic send_record(input int rec, input logic [31:0] a0);
        for (int w = 0; w < 12; w++) begin
            @(negedge clk);
            wr_en   = 1'b1;
            wr_addr = a0 + 32'(w);
            wr_data = pat(rec, w);
        end
        @(negedge clk);
        wr_en = 1'b0;
    endtask

    task automatic wait_idle(input int guard);
        int g;
        g = 0;
        while (busy && g < guard) begin @(negedge clk); g++; end
        checks++;
        if (busy) begin fails++; $display("FAIL: still busy after %0d clocks", guard); end
    endtask

    task automatic check_record(input int rec, input logic [31:0] byte0);
        int wi;
        wi = int'(byte0 >> 3);
        for (int w = 0; w < 12; w++) begin
            checks++;
            if (mem[wi + w] !== pat(rec, w)) begin
                fails++;
                $display("FAIL: record %0d word %0d at 0x%05x = %016h want %016h",
                         rec, w, byte0 + 32'(w * 8), mem[wi + w], pat(rec, w));
            end
        end
    endtask

    initial begin
        // initialize the model memory to a sentinel so a missing write is visible
        for (int i = 0; i < 8192; i++) mem[i] = 64'hdead_beef_0000_0000;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        // ---- case 1: one record, one burst, base latched by start, base change after start ignored
        base_addr = 32'h0000_0000;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        base_addr = 32'h0000_7000;                 // must NOT move the record: the base was latched at start
        send_record(1, 32'd20);
        wait_idle(200);
        check_record(1, 32'd20 * 8);
        chk("case1 bursts", 64'(bursts), 64'd1);
        chk("case1 words", 64'(words), 64'd12);
        chk("case1 awlen", 64'(blen[0]), 64'd12);
        chk("case1 ovf", 64'(ovf), 64'd0);
        chk("case1 berr", 64'(berr), 64'd0);

        // ---- case 2: a record crossing a 4 KB boundary splits (11 beats to 0xFFF, then 1 beat at 0x1000)
        base_addr = 32'h0000_0F08;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        send_record(2, 32'd20);                    // byte 0xF08 + 0xA0 = 0xFA8, ends 0x1007
        wait_idle(300);
        check_record(2, 32'h0000_0FA8);
        chk("case2 bursts", 64'(bursts), 64'd3);   // one from case 1, two from the split
        chk("case2 split first len", 64'(blen[1]), 64'd11);
        chk("case2 split second len", 64'(blen[2]), 64'd1);

        // ---- case 3: two records back to back with wready stalling every other clock
        base_addr = 32'h0000_2000;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        w_stall_mode = 1'b1;
        send_record(3, 32'd0);
        send_record(4, 32'd32);
        wait_idle(600);
        w_stall_mode = 1'b0;
        check_record(3, 32'h0000_2000);
        check_record(4, 32'h0000_2100);
        chk("case3 ovf", 64'(ovf), 64'd0);
        chk("case3 bursts", 64'(bursts), 64'd5);

        // ---- case 4: the slave refuses to start (aw_allow low); five records arrive; the fifth is dropped
        base_addr = 32'h0000_3000;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        aw_allow = 1'b0;
        send_record(5, 32'd0);
        @(negedge clk);
        send_record(6, 32'd32);
        @(negedge clk);
        send_record(7, 32'd64);
        @(negedge clk);
        send_record(8, 32'd96);
        @(negedge clk);
        send_record(9, 32'd128);
        repeat (4) @(negedge clk);
        chk("case4 ovf set", 64'(ovf), 64'd1);
        chk("case4 stall set with all buffers full", 64'(wr_stall), 64'd1);
        aw_allow = 1'b1;
        wait_idle(600);
        chk("case4 stall clears after drain", 64'(wr_stall), 64'd0);
        check_record(5, 32'h0000_3000);
        check_record(6, 32'h0000_3100);
        check_record(7, 32'h0000_3200);
        check_record(8, 32'h0000_3300);
        // record 9 must not have landed at 0x3400
        checks++;
        if (mem[32'h3400 >> 3] !== 64'hdead_beef_0000_0000) begin
            fails++;
            $display("FAIL: the dropped record 9 wrote memory at 0x3400: %016h", mem[32'h3400 >> 3]);
        end

        // ---- case 5: a slave error response sets berr sticky
        base_addr = 32'h0000_4000;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        err_inject = 2'b10;
        send_record(8, 32'd0);
        wait_idle(200);
        err_inject = 2'b00;
        check_record(8, 32'h0000_4000);
        chk("case5 berr set", 64'(berr), 64'd1);

        if (fails == 0)
            $display(" PASS: rec_axi_wr %0d checks, 0 failures, %0d bursts, %0d beats", checks, nb, total_wbeats);
        else
            $display("FAIL: rec_axi_wr %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
