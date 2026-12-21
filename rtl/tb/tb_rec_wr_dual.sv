`timescale 1ns/1ps
// tb_rec_wr_dual: two independent record write masters, 2 words per clock aggregate.
//
// Each channel has its own AXI4 slave model with its own memory and its own stall controls.
// The bench proves:
//   1  both channels write their own records at their own base addresses (4 KB split works on both)
//   2  both channels run at 1 word per clock together: aggregate line rate is 16 bytes per clock
//   3  channel 0 can stall without blocking channel 1, and no record is lost

module rec_wr_slave_model (
    input  logic        clk,
    input  logic        clr,
    output logic        awready,
    input  logic        awvalid,
    input  logic [31:0] awaddr,
    input  logic [7:0]  awlen,
    output logic        wready,
    input  logic        wvalid,
    input  logic [63:0] wdata,
    input  logic        wlast,
    output logic        bvalid,
    output logic [1:0]  bresp,
    input  logic        bready,
    input  logic        aw_allow,
    input  logic        w_stall_mode,
    input  logic [1:0]  err_inject
);

    logic [63:0] mem [0:8191];
    logic [7:0]  blen [0:63];
    int          nb;
    int          total_wbeats;

    logic [31:0] aq_addr [0:7];
    logic [7:0]  aq_len  [0:7];
    logic [2:0]  aq_w, aq_r;
    logic [3:0]  aq_n;
    logic [7:0]  wbeat;
    logic [1:0]  bq_resp [0:7];
    logic [2:0]  bq_w, bq_r;
    logic [3:0]  bq_n;
    logic [3:0]  stall_cnt;

    assign awready = aw_allow && (aq_n < 4'd8);
    assign wready  = (aq_n != 4'd0) && (!w_stall_mode || stall_cnt[0]);
    assign bvalid  = (bq_n != 4'd0);
    assign bresp   = bq_resp[bq_r];

    initial begin
        for (int i = 0; i < 8192; i++) mem[i] = 64'hdead_beef_0000_0000;
    end

    always @(posedge clk) begin
        if (clr) begin
            aq_w <= 0; aq_r <= 0; aq_n <= 0;
            bq_w <= 0; bq_r <= 0; bq_n <= 0;
            wbeat <= 8'd0;
            stall_cnt <= 4'd0;
            nb <= 0;
            total_wbeats <= 0;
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
            if (bvalid && bready) bq_r <= bq_r + 3'd1;
            aq_n <= aq_n + ((awvalid && awready) ? 4'd1 : 4'd0) -
                           ((wvalid && wready && wlast) ? 4'd1 : 4'd0);
            bq_n <= bq_n + ((wvalid && wready && wlast) ? 4'd1 : 4'd0) -
                           ((bvalid && bready) ? 4'd1 : 4'd0);
        end
    end
endmodule

module tb_rec_wr_dual;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    logic        start0 = 1'b0, start1 = 1'b0;
    logic [31:0] base_addr0 = '0, base_addr1 = '0;
    logic        wr_en0 = 1'b0, wr_en1 = 1'b0;
    logic [31:0] wr_addr0 = '0, wr_addr1 = '0;
    logic [63:0] wr_data0 = '0, wr_data1 = '0;

    logic [31:0] awaddr0, awaddr1;
    logic [7:0]  awlen0, awlen1;
    logic [2:0]  awsize0, awsize1;
    logic [1:0]  awburst0, awburst1;
    logic        awlock0, awlock1;
    logic [3:0]  awcache0, awcache1;
    logic [2:0]  awprot0, awprot1;
    logic [3:0]  awqos0, awqos1, awregion0, awregion1;
    logic        awvalid0, awvalid1, awready0, awready1;
    logic [63:0] wdata0, wdata1;
    logic [7:0]  wstrb0, wstrb1;
    logic        wlast0, wlast1, wvalid0, wvalid1, wready0, wready1;
    logic [1:0]  bresp0, bresp1;
    logic        bvalid0, bvalid1, bready0, bready1;

    logic busy0, busy1, wr_stall0, wr_stall1;
    logic [31:0] words0, words1, bursts0, bursts1;
    logic ovf0, ovf1, berr0, berr1;
    logic busy, ovf, berr;
    logic [31:0] words, bursts;

    int w0_hs_n = 0, w0_first_cyc = -1, w0_last_cyc = -1;
    int w1_hs_n = 0, w1_first_cyc = -1, w1_last_cyc = -1;
    always @(posedge clk) begin
        if (clr) begin
            w0_hs_n <= 0; w0_first_cyc <= -1; w0_last_cyc <= -1;
            w1_hs_n <= 0; w1_first_cyc <= -1; w1_last_cyc <= -1;
        end else begin
            if (wvalid0 && wready0) begin
                if (w0_hs_n == 0) w0_first_cyc <= cyc;
                w0_last_cyc <= cyc;
                w0_hs_n <= w0_hs_n + 1;
            end
            if (wvalid1 && wready1) begin
                if (w1_hs_n == 0) w1_first_cyc <= cyc;
                w1_last_cyc <= cyc;
                w1_hs_n <= w1_hs_n + 1;
            end
        end
    end

    logic aw_allow0 = 1'b1, aw_allow1 = 1'b1;
    logic w_stall_mode0 = 1'b0, w_stall_mode1 = 1'b0;
    logic [1:0] err_inject0 = 2'b00, err_inject1 = 2'b00;

    rec_wr_dual #(.AW(32), .NWORD(12), .AXI_AW(32)) dut (
        .clk(clk), .clr(clr),
        .start0(start0), .base_addr0(base_addr0),
        .wr_en0(wr_en0), .wr_addr0(wr_addr0), .wr_data0(wr_data0),
        .start1(start1), .base_addr1(base_addr1),
        .wr_en1(wr_en1), .wr_addr1(wr_addr1), .wr_data1(wr_data1),
        .m_axi_awaddr0(awaddr0), .m_axi_awlen0(awlen0), .m_axi_awsize0(awsize0),
        .m_axi_awburst0(awburst0), .m_axi_awlock0(awlock0), .m_axi_awcache0(awcache0),
        .m_axi_awprot0(awprot0), .m_axi_awqos0(awqos0), .m_axi_awregion0(awregion0),
        .m_axi_awvalid0(awvalid0), .m_axi_awready0(awready0),
        .m_axi_wdata0(wdata0), .m_axi_wstrb0(wstrb0), .m_axi_wlast0(wlast0),
        .m_axi_wvalid0(wvalid0), .m_axi_wready0(wready0),
        .m_axi_bresp0(bresp0), .m_axi_bvalid0(bvalid0), .m_axi_bready0(bready0),
        .m_axi_awaddr1(awaddr1), .m_axi_awlen1(awlen1), .m_axi_awsize1(awsize1),
        .m_axi_awburst1(awburst1), .m_axi_awlock1(awlock1), .m_axi_awcache1(awcache1),
        .m_axi_awprot1(awprot1), .m_axi_awqos1(awqos1), .m_axi_awregion1(awregion1),
        .m_axi_awvalid1(awvalid1), .m_axi_awready1(awready1),
        .m_axi_wdata1(wdata1), .m_axi_wstrb1(wstrb1), .m_axi_wlast1(wlast1),
        .m_axi_wvalid1(wvalid1), .m_axi_wready1(wready1),
        .m_axi_bresp1(bresp1), .m_axi_bvalid1(bvalid1), .m_axi_bready1(bready1),
        .busy0(busy0), .busy1(busy1), .wr_stall0(wr_stall0), .wr_stall1(wr_stall1),
        .words0(words0), .words1(words1), .bursts0(bursts0), .bursts1(bursts1),
        .ovf0(ovf0), .ovf1(ovf1), .berr0(berr0), .berr1(berr1),
        .busy(busy), .words(words), .bursts(bursts), .ovf(ovf), .berr(berr));

    rec_wr_slave_model u_s0 (
        .clk(clk), .clr(clr),
        .awready(awready0), .awvalid(awvalid0), .awaddr(awaddr0), .awlen(awlen0),
        .wready(wready0), .wvalid(wvalid0), .wdata(wdata0), .wlast(wlast0),
        .bvalid(bvalid0), .bresp(bresp0), .bready(bready0),
        .aw_allow(aw_allow0), .w_stall_mode(w_stall_mode0), .err_inject(err_inject0));

    rec_wr_slave_model u_s1 (
        .clk(clk), .clr(clr),
        .awready(awready1), .awvalid(awvalid1), .awaddr(awaddr1), .awlen(awlen1),
        .wready(wready1), .wvalid(wvalid1), .wdata(wdata1), .wlast(wlast1),
        .bvalid(bvalid1), .bresp(bresp1), .bready(bready1),
        .aw_allow(aw_allow1), .w_stall_mode(w_stall_mode1), .err_inject(err_inject1));

    int checks = 0, fails = 0;
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 20) $display("FAIL: %s got %0d want %0d", what, got, exp);
        end
    endtask

    function automatic logic [63:0] pat(input int ch, input int rec, input int w);
        pat = {8'(ch*16+1), 8'(rec), 16'(w * 257 + 3), 16'(rec * 31 + w * 7 + 5), 16'(16'hbeef ^ (w * 37) ^ (ch * 16'h1357))};
    endfunction

    task automatic send_record0(input int rec, output int clocks);
        wr_en0 = 1'b0;
        for (int w = 0; w < 12; w++) begin
            while (wr_stall0) begin wr_en0 = 1'b0; @(negedge clk); end
            wr_en0   = 1'b1;
            wr_addr0 = 32'(rec * 32 + 20 + w);
            wr_data0 = pat(0, rec, w);
            clocks++;
            @(negedge clk);
        end
        wr_en0 = 1'b0;
    endtask

    task automatic send_record1(input int rec, output int clocks);
        wr_en1 = 1'b0;
        for (int w = 0; w < 12; w++) begin
            while (wr_stall1) begin wr_en1 = 1'b0; @(negedge clk); end
            wr_en1   = 1'b1;
            wr_addr1 = 32'(rec * 32 + 20 + w);
            wr_data1 = pat(1, rec, w);
            clocks++;
            @(negedge clk);
        end
        wr_en1 = 1'b0;
    endtask

    task automatic wait_idle(input int guard);
        int g = 0;
        while (busy && g < guard) begin @(negedge clk); g++; end
        checks++;
        if (busy) begin fails++; $display("FAIL: busy after %0d clocks", guard); end
    endtask

    task automatic check_record(input int ch, input int rec, input logic [31:0] base);
        int wi;
        wi = int'((base + 32'((rec * 32 + 20) * 8)) >> 3);
        for (int w = 0; w < 12; w++) begin
            checks++;
            if (ch == 0) begin
                if (u_s0.mem[wi + w] !== pat(0, rec, w)) begin
                    fails++;
                    if (fails <= 20) $display("FAIL: ch0 rec %0d w %0d got %016h want %016h", rec, w, u_s0.mem[wi+w], pat(0,rec,w));
                end
            end else begin
                if (u_s1.mem[wi + w] !== pat(1, rec, w)) begin
                    fails++;
                    if (fails <= 20) $display("FAIL: ch1 rec %0d w %0d got %016h want %016h", rec, w, u_s1.mem[wi+w], pat(1,rec,w));
                end
            end
        end
    endtask

    initial begin
        int clk0, clk1, nrec, start_cyc, end_cyc, bytes, stalls0, stalls1;
        logic [31:0] b0, b1;
        b0 = 32'h0000_0F08;
        b1 = 32'h0000_4F08;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        // ---- case 1: four records on each channel, both bases cross a 4 KB boundary
        base_addr0 = b0; base_addr1 = b1;
        start0 = 1; start1 = 1;
        @(negedge clk);
        start0 = 0; start1 = 0;
        for (int r = 0; r < 4; r++) begin
            clk0 = 0; clk1 = 0;
            send_record0(r, clk0);
            send_record1(r, clk1);
        end
        wait_idle(500);
        for (int r = 0; r < 4; r++) begin
            check_record(0, r, b0);
            check_record(1, r, b1);
        end
        chk("case1 words0", 64'(words0), 64'd48);
        chk("case1 words1", 64'(words1), 64'd48);
        chk("case1 bursts0", 64'(bursts0), 64'd5);
        chk("case1 bursts1", 64'(bursts1), 64'd5);
        chk("case1 ovf", 64'(ovf), 64'd0);
        chk("case1 berr", 64'(berr), 64'd0);

        // ---- case 2: both channels stream 128 records at the same time; measure aggregate bytes per clock
        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        base_addr0 = b0; base_addr1 = b1;
        start0 = 1; start1 = 1;
        @(negedge clk);
        start0 = 0; start1 = 0;
        nrec = 128;
        start_cyc = cyc;
        stalls0 = 0; stalls1 = 0;
        // Both producers drive one word every clock in parallel; wr_stall gates only the record boundary.
        fork
            begin : p0
                wr_en0 = 1'b0;
                for (int r = 0; r < nrec; r++) begin
                    for (int w = 0; w < 12; w++) begin
                        while (wr_stall0) begin wr_en0 = 1'b0; stalls0++; @(negedge clk); end
                        wr_en0 = 1'b1;
                        wr_addr0 = 32'(r * 32 + 20 + w);
                        wr_data0 = pat(0, r, w);
                        @(negedge clk);
                    end
                    wr_en0 = 1'b0;
                end
                wr_en0 = 1'b0;
            end
            begin : p1
                wr_en1 = 1'b0;
                for (int r = 0; r < nrec; r++) begin
                    for (int w = 0; w < 12; w++) begin
                        while (wr_stall1) begin wr_en1 = 1'b0; stalls1++; @(negedge clk); end
                        wr_en1 = 1'b1;
                        wr_addr1 = 32'(r * 32 + 20 + w);
                        wr_data1 = pat(1, r, w);
                        @(negedge clk);
                    end
                    wr_en1 = 1'b0;
                end
                wr_en1 = 1'b0;
            end
        join
        // Count clocks until both channels drain; the rate counts the whole run from start to idle.
        wait_idle(6000);
        end_cyc = cyc;
        bytes = 2 * nrec * 12 * 8;
        for (int r = 0; r < nrec; r++) begin
            check_record(0, r, b0);
            check_record(1, r, b1);
        end
        chk("case2 words0", 64'(words0), 64'(nrec * 12));
        chk("case2 words1", 64'(words1), 64'(nrec * 12));
        chk("case2 words", 64'(words), 64'(nrec * 24));
        chk("case2 ovf", 64'(ovf), 64'd0);
        chk("case2 berr", 64'(berr), 64'd0);
        begin
            int span0, span1, agg_first, agg_last, agg_span;
            span0 = w0_last_cyc - w0_first_cyc + 1;
            span1 = w1_last_cyc - w1_first_cyc + 1;
            agg_first = (w0_first_cyc < w1_first_cyc) ? w0_first_cyc : w1_first_cyc;
            agg_last  = (w0_last_cyc > w1_last_cyc) ? w0_last_cyc : w1_last_cyc;
            agg_span = agg_last - agg_first + 1;
            $display("RATE_DUAL records %0d beats %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span0 %0d bubbles0 %0d data_span1 %0d bubbles1 %0d agg_data_span %0d producer_stalls %0d",
                     2*nrec, 2*nrec*12, end_cyc-start_cyc, real'(bytes)/real'(end_cyc-start_cyc),
                     real'(bytes)/real'(agg_span),
                     span0, span0 - w0_hs_n, span1, span1 - w1_hs_n, agg_span, stalls0 + stalls1);
            chk("case2 ch0 data 100 percent zero bubbles", 64'(span0 == w0_hs_n && w0_hs_n == nrec*12), 64'd1);
            chk("case2 ch1 data 100 percent zero bubbles", 64'(span1 == w1_hs_n && w1_hs_n == nrec*12), 64'd1);
            chk("case2 aggregate 100 percent line rate", 64'(agg_span == w0_hs_n && w0_hs_n == w1_hs_n), 64'd1);
            chk("case2 zero producer stalls", 64'(stalls0 + stalls1), 64'd0);
        end

        // ---- case 3: channel 0 freezes; channel 1 still makes progress and channel 0 loses no record
        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        base_addr0 = b0; base_addr1 = b1;
        start0 = 1; start1 = 1;
        @(negedge clk);
        start0 = 0; start1 = 0;
        aw_allow0 = 1'b0;
        for (int r = 0; r < 4; r++) begin
            clk0 = 0; send_record0(r, clk0);
        end
        // The fifth record must see channel 0 full.
        chk("case3 ch0 stall", 64'(wr_stall0), 64'd1);
        chk("case3 ch1 no stall", 64'(wr_stall1), 64'd0);
        for (int r = 0; r < 8; r++) begin
            clk1 = 0; send_record1(r, clk1);
        end
        begin
            int g = 0;
            while (busy1 && g < 800) begin @(negedge clk); g++; end
            chk("case3 ch1 idle", 64'(busy1), 64'd0);
        end
        for (int r = 0; r < 8; r++) check_record(1, r, b1);
        chk("case3 words1", 64'(words1), 64'd96);
        aw_allow0 = 1'b1;
        wait_idle(500);
        for (int r = 0; r < 4; r++) check_record(0, r, b0);
        chk("case3 words0", 64'(words0), 64'd48);

        if (fails == 0) $display(" PASS: rec_wr_dual %0d checks", checks);
        else $display("FAIL: rec_wr_dual %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
