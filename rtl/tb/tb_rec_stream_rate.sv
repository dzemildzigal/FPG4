`timescale 1ns/1ps
// tb_rec_stream_rate: zero-wait throughput of the record writer and the record reader.
//
// The memory model answers every request without wait states. The producer and the consumer run at one
// word per clock. The bench reports cycles and bytes per clock against the 8-byte/clock line rate.

module tb_rec_stream_rate;

    localparam int NW   = 32;
    localparam int NR_W = 128; // writer records
    localparam int NR_R = 64;  // reader records

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int fails = 0, checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    // ------------------------------------------------------------------ record writer
    logic        w_start = 1'b0;
    logic [31:0] w_base_addr = 32'd0;
    logic        w_wr_en = 1'b0;
    logic [31:0] w_wr_addr = 32'd0;
    logic [63:0] w_wr_data = 64'd0;
    logic [31:0] w_awaddr;
    logic [7:0]  w_awlen;
    logic [2:0]  w_awsize;
    logic [1:0]  w_awburst;
    logic        w_awlock;
    logic [3:0]  w_awcache;
    logic [2:0]  w_awprot;
    logic [3:0]  w_awqos, w_awregion;
    logic        w_awvalid;
    logic        w_awready = 1'b1;
    logic [63:0] w_wdata;
    logic [7:0]  w_wstrb;
    logic        w_wlast, w_wvalid;
    logic        w_wready = 1'b1;
    logic [1:0]  w_bresp = 2'b00;
    logic        w_bvalid;
    logic        w_bready;
    logic        w_busy, w_wr_stall, w_ovf, w_berr;
    logic [31:0] w_words, w_bursts;

    // Strict data-phase counters: every W beat cycle inside the first-to-last span must transfer.
    int w_hs_n = 0, w_first_cyc = -1, w_last_cyc = -1;
    always @(posedge clk) begin
        if (clr) begin
            w_hs_n <= 0; w_first_cyc <= -1; w_last_cyc <= -1;
        end else if (w_wvalid && w_wready) begin
            if (w_hs_n == 0) w_first_cyc <= cyc;
            w_last_cyc <= cyc;
            w_hs_n <= w_hs_n + 1;
        end
    end

    rec_axi_wr #(.AW(32), .NWORD(12), .AXI_AW(32)) u_wr (
        .clk(clk), .clr(clr), .start(w_start), .base_addr(w_base_addr),
        .wr_en(w_wr_en), .wr_addr(w_wr_addr), .wr_data(w_wr_data),
        .m_axi_awaddr(w_awaddr), .m_axi_awlen(w_awlen), .m_axi_awsize(w_awsize),
        .m_axi_awburst(w_awburst), .m_axi_awlock(w_awlock), .m_axi_awcache(w_awcache),
        .m_axi_awprot(w_awprot), .m_axi_awqos(w_awqos), .m_axi_awregion(w_awregion),
        .m_axi_awvalid(w_awvalid), .m_axi_awready(w_awready),
        .m_axi_wdata(w_wdata), .m_axi_wstrb(w_wstrb), .m_axi_wlast(w_wlast),
        .m_axi_wvalid(w_wvalid), .m_axi_wready(w_wready),
        .m_axi_bresp(w_bresp), .m_axi_bvalid(w_bvalid), .m_axi_bready(w_bready),
        .busy(w_busy), .wr_stall(w_wr_stall), .words(w_words), .bursts(w_bursts),
        .ovf(w_ovf), .berr(w_berr));

    int w_wlasts = 0, w_bcount = 0;
    assign w_bvalid = (w_bcount < w_wlasts);
    always @(posedge clk) begin
        if (clr) begin
            w_wlasts <= 0;
            w_bcount <= 0;
        end else begin
            if (w_wvalid && w_wready && w_wlast) w_wlasts <= w_wlasts + 1;
            if (w_bvalid && w_bready) w_bcount <= w_bcount + 1;
        end
    end

    // ------------------------------------------------------------------ record reader
    logic        r_start = 1'b0;
    logic [31:0] r_base_addr = 32'd0;
    logic [31:0] r_stride = 32'd0;
    logic [31:0] r_nrec = 32'd0;
    logic [4:0]  r_rd_idx = 5'd0;
    logic [63:0] r_rd_data;
    logic        r_rec_valid, r_take = 1'b0;
    logic        r_busy, r_done, r_err;
    logic [31:0] r_beats, r_bursts;
    logic [31:0] r_araddr;
    logic [7:0]  r_arlen;
    logic [2:0]  r_arsize;
    logic [1:0]  r_arburst;
    logic        r_arlock;
    logic [3:0]  r_arcache;
    logic [2:0]  r_arprot;
    logic [3:0]  r_arqos, r_arregion;
    logic        r_arvalid, r_arready;
    logic [63:0] r_rdata;
    logic [1:0]  r_rresp = 2'b00;
    logic        r_rlast, r_rvalid, r_rready;

    int r_hs_n = 0, r_first_cyc = -1, r_last_cyc = -1;
    int r_cons_gaps = 0;
    always @(posedge clk) begin
        if (clr) begin
            r_hs_n <= 0; r_first_cyc <= -1; r_last_cyc <= -1;
        end else if (r_rvalid && r_rready) begin
            if (r_hs_n == 0) r_first_cyc <= cyc;
            r_last_cyc <= cyc;
            r_hs_n <= r_hs_n + 1;
        end
    end

    rec_axi_rd #(.NWORD(32), .AXI_AW(32), .NSLOT(4), .MAX_BURST(64), .MAX_OUT(8)) u_rd (
        .clk(clk), .clr(clr), .start(r_start), .base_addr(r_base_addr), .stride(r_stride),
        .nrec(r_nrec), .rd_idx(r_rd_idx), .rd_data(r_rd_data), .rec_valid(r_rec_valid),
        .take(r_take), .busy(r_busy), .done(r_done), .err(r_err), .beats(r_beats),
        .bursts(r_bursts), .m_axi_araddr(r_araddr), .m_axi_arlen(r_arlen),
        .m_axi_arsize(r_arsize), .m_axi_arburst(r_arburst), .m_axi_arlock(r_arlock),
        .m_axi_arcache(r_arcache), .m_axi_arprot(r_arprot), .m_axi_arqos(r_arqos),
        .m_axi_arregion(r_arregion), .m_axi_arvalid(r_arvalid), .m_axi_arready(r_arready),
        .m_axi_rdata(r_rdata), .m_axi_rresp(r_rresp), .m_axi_rlast(r_rlast),
        .m_axi_rvalid(r_rvalid), .m_axi_rready(r_rready));

    logic [63:0] rmem [0:16383];
    logic [31:0] rq_addr [0:15];
    logic [7:0]  rq_len  [0:15];
    int rq_head = 0, rq_tail = 0, rq_count = 0;
    int r_cur_beat = 0;
    logic [31:0] r_cur_addr = 32'd0;
    logic [7:0]  r_cur_len = 8'd0;
    logic r_serving = 1'b0;

    wire r_ar_hs   = r_arvalid && r_arready;
    wire r_hs      = r_rvalid && r_rready;
    wire r_last_hs = r_hs && r_rlast;

    assign r_arready = (rq_count < 12);
    assign r_rvalid  = r_serving;
    assign r_rdata   = rmem[((r_cur_addr >> 3) + 32'(r_cur_beat)) & 32'h3FFF];
    assign r_rlast   = r_serving && (r_cur_beat == int'(r_cur_len));

    always @(posedge clk) begin
        if (clr) begin
            rq_head <= 0; rq_tail <= 0; rq_count <= 0;
            r_serving <= 1'b0; r_cur_beat <= 0;
        end else begin
            if (r_ar_hs) begin
                rq_addr[rq_tail & 15] <= r_araddr;
                rq_len[rq_tail & 15]  <= r_arlen;
                rq_tail <= rq_tail + 1;
            end
            case ({r_ar_hs, r_last_hs})
                2'b10: rq_count <= rq_count + 1;
                2'b01: rq_count <= rq_count - 1;
                default: ;
            endcase
            if (r_hs) begin
                if (r_rlast) begin
                    rq_head <= rq_head + 1;
                    if (rq_count > 1) begin
                        r_serving  <= 1'b1;
                        r_cur_addr <= rq_addr[(rq_head + 1) & 15];
                        r_cur_len  <= rq_len[(rq_head + 1) & 15];
                        r_cur_beat <= 0;
                    end else if ((rq_count == 1) && r_ar_hs) begin
                        r_serving  <= 1'b1;
                        r_cur_addr <= r_araddr;
                        r_cur_len  <= r_arlen;
                        r_cur_beat <= 0;
                    end else begin
                        r_serving  <= 1'b0;
                        r_cur_beat <= 0;
                    end
                end else begin
                    r_cur_beat <= r_cur_beat + 1;
                end
            end else if (!r_serving && (rq_count > 0)) begin
                r_serving  <= 1'b1;
                r_cur_addr <= rq_addr[rq_head & 15];
                r_cur_len  <= rq_len[rq_head & 15];
                r_cur_beat <= 0;
            end
        end
    end

    task automatic produce_wr(input int n);
        int r, w;
        begin
            @(negedge clk);
            w_base_addr = 32'd0;
            w_start = 1'b1;
            @(negedge clk);
            w_start = 1'b0;
            for (r = 0; r < n; r++) begin
                w_wr_en = 1'b0;
                while (w_wr_stall) @(negedge clk);
                for (w = 0; w < 12; w++) begin
                    w_wr_en   = 1'b1;
                    w_wr_addr = 32'(r * 32 + w);
                    w_wr_data = 64'h1000_0000_0000_0000 ^ 64'(r * 12 + w);
                    @(posedge clk);
                    @(negedge clk);
                end
            end
            w_wr_en = 1'b0;
        end
    endtask

    task automatic consume_rd(input int n);
        int rrec, w;
        logic started;
        begin
            rrec = 0; w = 0;
            started = 1'b0;
            r_take = 1'b0;
            while (rrec < n) begin
                @(negedge clk);
                if (r_rec_valid) begin
                    started = 1'b1;
                    r_rd_idx = 5'(w);
                    if (w == (NW - 1)) begin
                        r_take = 1'b1;
                        w = 0;
                        rrec++;
                    end else begin
                        r_take = 1'b0;
                        w++;
                    end
                end else begin
                    r_take = 1'b0;
                    if (started) r_cons_gaps++;
                end
            end
            @(negedge clk);
            r_take = 1'b0;
        end
    endtask

    initial begin
        for (int i = 0; i < 16384; i++)
            rmem[i] = 64'hA5A5_0000_0000_0000 ^ (64'(i) * 64'h9E37_79B9_7F4A_7C15);

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // ---------------------------------------------------------- writer zero-wait rate
        begin
            int c0, c1, n, span;
            longint bytes;
            c0 = cyc;
            produce_wr(NR_W);
            n = 0;
            while (w_busy && n < 20000) begin
                @(negedge clk);
                n++;
            end
            c1 = cyc;
            chk(!w_busy, "writer idle after rate run");
            chk(w_words == 32'(NR_W * 12), $sformatf("writer words %0d", w_words));
            chk(w_bursts == 32'(NR_W), $sformatf("writer bursts %0d", w_bursts));
            chk(!w_ovf, "writer no overflow");
            chk(!w_berr, "writer no bus error");
            bytes = 64'(NR_W) * 12 * 8;
            span = w_last_cyc - w_first_cyc + 1;
            $display("RATE_WR records %0d beats %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span %0d data_bubbles %0d",
                     NR_W, NR_W * 12, c1 - c0, real'(bytes) / real'(c1 - c0),
                     real'(bytes) / real'(span), span, span - w_hs_n);
            chk((w_hs_n == NR_W * 12) && (span == w_hs_n), "writer data channel 100 percent, zero bubbles");
        end

        // ---------------------------------------------------------- reader zero-wait rate
        begin
            int c0, c1, n, span;
            longint bytes;
            r_cons_gaps = 0;
            c0 = cyc;
            fork
                begin
                    @(negedge clk);
                    r_base_addr = 32'd0;
                    r_stride    = 32'h100;
                    r_nrec      = 32'(NR_R);
                    r_start     = 1'b1;
                    @(negedge clk);
                    r_start     = 1'b0;
                end
                begin
                    consume_rd(NR_R);
                end
            join
            n = 0;
            while (!r_done && n < 20000) begin
                @(posedge clk);
                n++;
            end
            c1 = cyc;
            chk(r_done, "reader done after rate run");
            chk(r_beats == 32'(NR_R * NW), $sformatf("reader beats %0d", r_beats));
            chk(r_bursts == 32'(NR_R), $sformatf("reader bursts %0d", r_bursts));
            chk(!r_err, "reader no bus error");
            bytes = 64'(NR_R) * NW * 8;
            span = r_last_cyc - r_first_cyc + 1;
            $display("RATE_RD records %0d beats %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span %0d data_bubbles %0d consumer_gaps %0d",
                     NR_R, NR_R * NW, c1 - c0, real'(bytes) / real'(c1 - c0),
                     real'(bytes) / real'(span), span, span - r_hs_n, r_cons_gaps);
            chk((r_hs_n == NR_R * NW) && (span == r_hs_n), "reader data channel 100 percent, zero bubbles");
            chk(r_cons_gaps == 0, "reader consumer zero gaps after first record");
        end

        if (fails == 0) $display(" PASS: rec_stream_rate %0d checks", checks);
        else $display("FAIL: rec_stream_rate %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
