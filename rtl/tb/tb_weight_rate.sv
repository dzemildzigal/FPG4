`timescale 1ns/1ps
// tb_weight_rate: zero-wait throughput of weight_axi_rd and weight_merge3.
//
// weight_axi_rd is measured with 64-beat bursts and continuous R data.
// weight_merge3 is measured with all three input ports feeding one beat each clock.

module tb_weight_rate;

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

    // ------------------------------------------------------------------ weight_axi_rd
    logic start = 1'b0;
    logic [31:0] base_addr = 32'd0;
    logic [31:0] n_beats = 32'd0;
    logic beat_valid, beat_ready = 1'b1, beat_last;
    logic [63:0] beat_data;
    logic busy, done, err;
    logic [31:0] beats, bursts;
    int w_hs_n = 0, w_first_cyc = -1, w_last_cyc = -1;
    logic [31:0] araddr;
    logic [7:0]  arlen;
    logic [2:0]  arsize;
    logic [1:0]  arburst;
    logic        arlock;
    logic [3:0]  arcache;
    logic [2:0]  arprot;
    logic [3:0]  arqos, arregion;
    logic        arvalid, arready;
    logic [63:0] rdata;
    logic [1:0]  rresp = 2'b00;
    logic        rlast, rvalid, rready;

    weight_axi_rd #(.AXI_AW(32), .MAX_BURST(64), .OUTSTANDING(16)) u_w (
        .clk(clk), .clr(clr), .start(start), .base_addr(base_addr), .n_beats(n_beats),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data), .beat_last(beat_last),
        .busy(busy), .done(done), .beats(beats), .bursts(bursts), .err(err),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst),
        .m_axi_arlock(arlock), .m_axi_arcache(arcache), .m_axi_arprot(arprot),
        .m_axi_arqos(arqos), .m_axi_arregion(arregion), .m_axi_arvalid(arvalid),
        .m_axi_arready(arready), .m_axi_rdata(rdata), .m_axi_rresp(rresp),
        .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready));

    logic [63:0] mem [0:32767];
    logic [31:0] q_addr [0:31];
    logic [7:0]  q_len  [0:31];
    int q_head = 0, q_tail = 0, q_count = 0;
    int cur_beat = 0;
    logic [31:0] cur_addr = 32'd0;
    logic [7:0]  cur_len = 8'd0;
    logic serving = 1'b0;
    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire r_last_hs = r_hs && rlast;

    assign arready = (q_count < 24);
    assign rvalid  = serving;
    assign rdata   = mem[((cur_addr >> 3) + 32'(cur_beat)) & 32'h7FFF];
    assign rlast   = serving && (cur_beat == int'(cur_len));

    always @(posedge clk) begin
        if (clr) begin
            w_hs_n <= 0; w_first_cyc <= -1; w_last_cyc <= -1;
        end else if (beat_valid && beat_ready) begin
            if (w_hs_n == 0) w_first_cyc <= cyc;
            w_last_cyc <= cyc;
            w_hs_n <= w_hs_n + 1;
        end
    end

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 0; q_tail <= 0; q_count <= 0;
            serving <= 1'b0; cur_beat <= 0;
        end else begin
            if (ar_hs) begin
                q_addr[q_tail & 31] <= araddr;
                q_len[q_tail & 31]  <= arlen;
                q_tail <= q_tail + 1;
            end
            case ({ar_hs, r_last_hs})
                2'b10: q_count <= q_count + 1;
                2'b01: q_count <= q_count - 1;
                default: ;
            endcase
            if (r_hs) begin
                if (rlast) begin
                    q_head <= q_head + 1;
                    if (q_count > 1) begin
                        serving  <= 1'b1;
                        cur_addr <= q_addr[(q_head + 1) & 31];
                        cur_len  <= q_len[(q_head + 1) & 31];
                        cur_beat <= 0;
                    end else if ((q_count == 1) && ar_hs) begin
                        serving  <= 1'b1;
                        cur_addr <= araddr;
                        cur_len  <= arlen;
                        cur_beat <= 0;
                    end else begin
                        serving  <= 1'b0;
                        cur_beat <= 0;
                    end
                end else begin
                    cur_beat <= cur_beat + 1;
                end
            end else if (!serving && (q_count > 0)) begin
                serving  <= 1'b1;
                cur_addr <= q_addr[q_head & 31];
                cur_len  <= q_len[q_head & 31];
                cur_beat <= 0;
            end
        end
    end

    // ------------------------------------------------------------------ weight_merge3
    localparam int PORTS = 3;
    logic m_start = 1'b0;
    logic [31:0] m_tuples = 32'd0;
    logic in_valid[PORTS];
    logic in_ready[PORTS];
    logic [63:0] in_data[PORTS];
    logic out_valid, out_ready = 1'b1;
    logic [63:0] out_data[PORTS];
    logic out_last, m_busy, m_done;
    logic [31:0] tuples_done;
    int m_hs_n = 0, m_first_cyc = -1, m_last_cyc = -1;
    always @(posedge clk) begin
        if (clr) begin
            m_hs_n <= 0; m_first_cyc <= -1; m_last_cyc <= -1;
        end else if (out_valid && out_ready) begin
            if (m_hs_n == 0) m_first_cyc <= cyc;
            m_last_cyc <= cyc;
            m_hs_n <= m_hs_n + 1;
        end
    end

    weight_merge3 #(.PORTS(3), .DEPTH(32), .AW(5)) u_m (
        .clk(clk), .clr(clr), .start(m_start), .n_tuples(m_tuples),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data), .out_last(out_last),
        .busy(m_busy), .done(m_done), .tuples_done(tuples_done));

    logic [31:0] pcount[PORTS];

    always @(posedge clk) begin
        if (clr) begin
            for (int p = 0; p < PORTS; p++) begin
                pcount[p] <= 32'd0;
                in_valid[p] <= 1'b0;
                in_data[p] <= 64'd0;
            end
        end else begin
            for (int p = 0; p < PORTS; p++) begin
                in_valid[p] <= 1'b1;
                in_data[p] <= {32'(pcount[p]), 32'(p)};
                if (in_valid[p] && in_ready[p]) pcount[p] <= pcount[p] + 32'd1;
            end
        end
    end

    initial begin
        for (int i = 0; i < 32768; i++)
            mem[i] = 64'h5A5A_0000_0000_0000 ^ (64'(i) * 64'h9E37_79B9_7F4A_7C15);

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // ---------------------------------------------------------- weight_axi_rd zero-wait rate
        begin
            int c0, c1, n, span;
            longint bytes;
            c0 = cyc;
            @(negedge clk);
            base_addr = 32'd0;
            n_beats = 32'd4096;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            n = 0;
            while (!done && n < 20000) begin
                @(posedge clk);
                n++;
            end
            c1 = cyc;
            chk(done, "weight reader done");
            chk(beats == 32'd4096, $sformatf("weight reader beats %0d", beats));
            chk(bursts == 32'd64, $sformatf("weight reader bursts %0d", bursts));
            chk(!err, "weight reader no error");
            bytes = 64'd4096 * 8;
            span = w_last_cyc - w_first_cyc + 1;
            $display("RATE_WR_RD beats %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span %0d data_bubbles %0d",
                     4096, c1 - c0, real'(bytes) / real'(c1 - c0), real'(bytes) / real'(span), span, span - w_hs_n);
            chk((w_hs_n == 4096) && (span == w_hs_n), "weight reader R data 100 percent zero bubbles");
        end

        // ---------------------------------------------------------- weight_merge3 rate
        begin
            int c0, c1, n, span;
            longint bytes;
            c0 = cyc;
            @(negedge clk);
            m_tuples = 32'd512;
            m_start = 1'b1;
            @(negedge clk);
            m_start = 1'b0;
            n = 0;
            while (!m_done && n < 20000) begin
                @(posedge clk);
                n++;
            end
            c1 = cyc;
            chk(m_done, "merge done");
            chk(tuples_done == 32'd512, $sformatf("merge tuples %0d", tuples_done));
            bytes = 64'd512 * 24;
            span = m_last_cyc - m_first_cyc + 1;
            $display("RATE_MERGE tuples %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span %0d data_bubbles %0d",
                     512, c1 - c0, real'(bytes) / real'(c1 - c0), real'(bytes) / real'(span), span, span - m_hs_n);
            chk((m_hs_n == 512) && (span == m_hs_n), "weight merge output 100 percent zero bubbles");
        end

        if (fails == 0) $display(" PASS: weight_rate %0d checks", checks);
        else $display("FAIL: weight_rate %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
