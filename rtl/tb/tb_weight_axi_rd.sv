`timescale 1ns/1ps
module tb_weight_axi_rd;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic start = 1'b0;
    logic [31:0] base_addr = 32'd0;
    logic [31:0] n_beats = 32'd0;
    logic beat_valid, beat_ready = 1'b1, beat_last;
    logic [63:0] beat_data;
    logic busy, done, err;
    logic [31:0] beats, bursts;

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
    logic [1:0]  rresp;
    logic        rlast, rvalid, rready;

    weight_axi_rd #(.AXI_AW(32), .MAX_BURST(16), .OUTSTANDING(4)) dut (
        .clk(clk), .clr(clr), .start(start), .base_addr(base_addr), .n_beats(n_beats),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data), .beat_last(beat_last),
        .busy(busy), .done(done), .beats(beats), .bursts(bursts), .err(err),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize), .m_axi_arburst(arburst),
        .m_axi_arlock(arlock), .m_axi_arcache(arcache), .m_axi_arprot(arprot), .m_axi_arqos(arqos),
        .m_axi_arregion(arregion), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
        .m_axi_rdata(rdata), .m_axi_rresp(rresp), .m_axi_rlast(rlast), .m_axi_rvalid(rvalid),
        .m_axi_rready(rready));

    // ------------------------------------------------------------------ slave model with a queue of bursts
    logic [63:0] mem [0:16383];
    logic [31:0] q_addr [0:15];
    logic [7:0]  q_len [0:15];
    int q_head = 0, q_tail = 0;
    int q_count = 0;
    int max_out = 0;
    int cur_beat = 0;
    logic [31:0] cur_addr;
    logic [7:0] cur_len;
    logic serving = 1'b0;
    logic err_inject = 1'b0;
    int ar_count = 0;
    logic [31:0] ar_log_addr [0:63];
    logic [7:0]  ar_log_len [0:63];

    assign arready = (q_count < 12);
    assign rvalid  = serving;
    assign rdata   = mem[((cur_addr >> 3) + 32'(cur_beat)) & 32'h3FFF];
    assign rlast   = serving && (cur_beat == (int'(cur_len)));
    assign rresp   = err_inject ? 2'b10 : 2'b00;

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 0; q_tail <= 0; q_count <= 0; serving <= 1'b0; cur_beat <= 0; max_out <= 0;
        end else begin
            if (arvalid && arready) begin
                q_addr[q_tail[3:0]] <= araddr;
                q_len[q_tail[3:0]]  <= arlen;
                q_tail <= q_tail + 1;
                q_count <= q_count + 1;
                if (q_count + 1 > max_out) max_out <= q_count + 1;
                if (ar_count < 64) begin
                    ar_log_addr[ar_count] <= araddr;
                    ar_log_len[ar_count]  <= arlen;
                end
                ar_count <= ar_count + 1;
            end
            if (rvalid && rready) begin
                if (rlast) begin
                    if (q_count > 0) q_count <= q_count - 1;
                    q_head <= q_head + 1;
                    serving <= 1'b0;
                    cur_beat <= 0;
                end else begin
                    cur_beat <= cur_beat + 1;
                end
            end
            if (!serving && q_count > 0 && !(arvalid && arready && q_count == 0)) begin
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
        if (!cond) begin fails++; $display("FAIL: %s", msg); end
    endtask

    // Receive side: compare beats against memory at the expected flat address.
    int got_beats = 0;
    logic [31:0] want_addr = 0;
    logic checking = 1'b0;
    always @(posedge clk) begin
        if (checking && beat_valid && beat_ready) begin
            logic [63:0] w;
            w = mem[(want_addr >> 3) & 32'h3FFF];
            if (beat_data !== w) begin
                fails++;
                $display("FAIL: beat %0d got %016h want %016h", got_beats, beat_data, w);
            end
            got_beats <= got_beats + 1;
            want_addr <= want_addr + 32'd8;
            if (beat_last !== ((got_beats + 1) == int'(n_beats))) begin
                fails++;
                $display("FAIL: beat_last %b at beat %0d of %0d", beat_last, got_beats, n_beats);
            end
        end
    end

    task automatic do_read(input logic [31:0] base, input int nb, input logic wait_all);
        int start_ar;
        begin
            got_beats = 0;
            want_addr = base;
            checking = 1'b1;
            start_ar = ar_count;
            @(negedge clk);
            base_addr = base;
            n_beats = 32'(nb);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            if (nb == 0) begin
                repeat (3) @(posedge clk);
            end else begin
                while (!done) @(posedge clk);
            end
            // Let the scoreboard see the last beat, then stop checking.
            @(negedge clk);
            checking = 1'b0;
            chk(got_beats == nb, $sformatf("case base %08h got %0d beats want %0d", base, got_beats, nb));
            chk(beats == 32'(nb), $sformatf("case base %08h beats counter %0d", base, beats));
            if (wait_all) begin end
        end
    endtask

    initial begin
        for (int i = 0; i < 16384; i++) mem[i] = 64'hCAFE_0000_0000_0000 ^ (64'(i) * 64'h9E37_79B9_7F4A_7C15);
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // Case 1: 40 beats = 16 + 16 + 8.
        do_read(32'h0000_1000, 40, 1'b0);
        chk(bursts == 32'd3, $sformatf("case1 bursts %0d", bursts));
        chk(ar_count == 3, $sformatf("case1 ar_count %0d", ar_count));
        chk(ar_log_addr[0] == 32'h1000 && ar_log_len[0] == 8'd15, "case1 burst0");
        chk(ar_log_addr[1] == 32'h1080 && ar_log_len[1] == 8'd15, "case1 burst1");
        chk(ar_log_addr[2] == 32'h1100 && ar_log_len[2] == 8'd7, "case1 burst2");

        // Case 2: 4 KB split: base 0x1FF0 is two beats before 0x2000.
        ar_count = 0;
        do_read(32'h0000_1FF0, 5, 1'b0);
        chk(bursts == 32'd2, $sformatf("case2 bursts %0d", bursts));
        chk(ar_log_addr[0] == 32'h1FF0 && ar_log_len[0] == 8'd1, "case2 burst0");
        chk(ar_log_addr[1] == 32'h2000 && ar_log_len[1] == 8'd2, "case2 burst1");

        // Case 3: outstanding reads. 128 beats = 8 bursts, the slave accepts ARs before serving R.
        max_out = 0;
        ar_count = 0;
        do_read(32'h0002_0000, 128, 1'b0);
        chk(max_out >= 2, $sformatf("outstanding reached %0d", max_out));
        chk(bursts == 32'd8, $sformatf("case3 bursts %0d", bursts));

        // Case 4: downstream backpressure, 64 beats with beat_ready toggling.
        fork
            begin
                do_read(32'h0003_0000, 64, 1'b0);
            end
            begin
                repeat (60) begin
                    @(negedge clk);
                    beat_ready = ~beat_ready;
                end
                @(negedge clk); beat_ready = 1'b1;
            end
        join
        chk(got_beats == 64, "case4 backpressure beats");

        // Case 5: error response sticks.
        err_inject = 1'b1;
        do_read(32'h0004_0000, 4, 1'b0);
        chk(err === 1'b1, "error response sticky");
        err_inject = 1'b0;

        // Case 6: zero beats finishes at once.
        do_read(32'h0005_0000, 0, 1'b0);

        if (fails == 0) $display(" PASS: weight_axi_rd %0d checks", checks);
        else $display("FAIL: weight_axi_rd %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
