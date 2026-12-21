`timescale 1ns/1ps
// tb_rec_rd_dual: two record read masters, 2 words per clock aggregate read capacity.
//
// Each channel has its own always-ready AXI4 read slave model. The consumer reads one word
// per clock from each channel and checks every word against the memory pattern.

module rec_rd_slave_model (
    input  logic        clk,
    input  logic        clr,
    output logic        arready,
    input  logic        arvalid,
    input  logic [31:0] araddr,
    input  logic [7:0]  arlen,
    input  logic [2:0]  arsize,
    input  logic [1:0]  arburst,
    output logic [63:0] rdata,
    output logic [1:0]  rresp,
    output logic        rlast,
    output logic        rvalid,
    input  logic        rready,
    input  logic        err_inject
);
    logic [31:0] q_addr [0:15];
    logic [7:0]  q_len  [0:15];
    logic [3:0]  q_head, q_tail;
    logic [4:0]  q_count;
    logic [7:0]  cur_beat;
    int          ar_count;
    int          total_beats;

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    assign arready = (q_count < 12);
    assign rvalid  = (q_count != 0);
    assign rdata   = mword(q_addr[q_head] + (32'(cur_beat) << 3));
    assign rlast   = rvalid && (cur_beat == q_len[q_head]);
    assign rresp   = err_inject ? 2'b10 : 2'b00;

    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire r_last_hs = r_hs && rlast;

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 0; q_tail <= 0; q_count <= 0; cur_beat <= 0;
            ar_count <= 0; total_beats <= 0;
        end else begin
            if (ar_hs) begin
                q_addr[q_tail] <= araddr;
                q_len[q_tail]  <= arlen;
                q_tail <= q_tail + 4'd1;
                ar_count <= ar_count + 1;
            end
            if (r_hs) begin
                total_beats <= total_beats + 1;
                if (rlast) begin
                    q_head <= q_head + 4'd1;
                    cur_beat <= 8'd0;
                end else begin
                    cur_beat <= cur_beat + 8'd1;
                end
            end
            q_count <= q_count + (ar_hs ? 5'd1 : 5'd0) - (r_last_hs ? 5'd1 : 5'd0);
        end
    end
endmodule

module tb_rec_rd_dual;
    localparam int NW = 32;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    logic start = 1'b0;
    logic [31:0] base_addr = 0, stride = 0, nrec = 0;
    logic [4:0] rd_idx0 = 0, rd_idx1 = 0;
    logic [63:0] rd_data0, rd_data1;
    logic rec_valid0, rec_valid1, take0 = 1'b0, take1 = 1'b0;
    logic busy, done, err;
    logic [31:0] beats, bursts;

    logic m0_arready, m0_arvalid, m0_rlast, m0_rvalid, m0_rready;
    logic [31:0] m0_araddr;
    logic [7:0] m0_arlen;
    logic [2:0] m0_arsize;
    logic [1:0] m0_arburst;
    logic m0_arlock;
    logic [3:0] m0_arcache;
    logic [2:0] m0_arprot;
    logic [3:0] m0_arqos, m0_arregion;
    logic [63:0] m0_rdata;
    logic [1:0] m0_rresp;

    logic m1_arready, m1_arvalid, m1_rlast, m1_rvalid, m1_rready;
    logic [31:0] m1_araddr;
    logic [7:0] m1_arlen;
    logic [2:0] m1_arsize;
    logic [1:0] m1_arburst;
    logic m1_arlock;
    logic [3:0] m1_arcache;
    logic [2:0] m1_arprot;
    logic [3:0] m1_arqos, m1_arregion;
    logic [63:0] m1_rdata;
    logic [1:0] m1_rresp;
    logic err_inject0 = 1'b0, err_inject1 = 1'b0;

    rec_rd_dual #(.NWORD(NW), .AXI_AW(32), .NSLOT(4), .MAX_BURST(16), .MAX_OUT(8)) dut (
        .clk(clk), .clr(clr), .start(start), .base_addr(base_addr), .stride(stride), .nrec(nrec),
        .rd_idx0(rd_idx0), .rd_data0(rd_data0), .rec_valid0(rec_valid0), .take0(take0),
        .rd_idx1(rd_idx1), .rd_data1(rd_data1), .rec_valid1(rec_valid1), .take1(take1),
        .busy(busy), .done(done), .err(err), .beats(beats), .bursts(bursts),
        .m_axi0_araddr(m0_araddr), .m_axi0_arlen(m0_arlen), .m_axi0_arsize(m0_arsize),
        .m_axi0_arburst(m0_arburst), .m_axi0_arlock(m0_arlock), .m_axi0_arcache(m0_arcache),
        .m_axi0_arprot(m0_arprot), .m_axi0_arqos(m0_arqos), .m_axi0_arregion(m0_arregion),
        .m_axi0_arvalid(m0_arvalid), .m_axi0_arready(m0_arready),
        .m_axi0_rdata(m0_rdata), .m_axi0_rresp(m0_rresp), .m_axi0_rlast(m0_rlast),
        .m_axi0_rvalid(m0_rvalid), .m_axi0_rready(m0_rready),
        .m_axi1_araddr(m1_araddr), .m_axi1_arlen(m1_arlen), .m_axi1_arsize(m1_arsize),
        .m_axi1_arburst(m1_arburst), .m_axi1_arlock(m1_arlock), .m_axi1_arcache(m1_arcache),
        .m_axi1_arprot(m1_arprot), .m_axi1_arqos(m1_arqos), .m_axi1_arregion(m1_arregion),
        .m_axi1_arvalid(m1_arvalid), .m_axi1_arready(m1_arready),
        .m_axi1_rdata(m1_rdata), .m_axi1_rresp(m1_rresp), .m_axi1_rlast(m1_rlast),
        .m_axi1_rvalid(m1_rvalid), .m_axi1_rready(m1_rready));

    rec_rd_slave_model u_s0 (
        .clk(clk), .clr(clr), .arready(m0_arready), .arvalid(m0_arvalid), .araddr(m0_araddr),
        .arlen(m0_arlen), .arsize(m0_arsize), .arburst(m0_arburst),
        .rdata(m0_rdata), .rresp(m0_rresp), .rlast(m0_rlast), .rvalid(m0_rvalid), .rready(m0_rready),
        .err_inject(err_inject0));

    rec_rd_slave_model u_s1 (
        .clk(clk), .clr(clr), .arready(m1_arready), .arvalid(m1_arvalid), .araddr(m1_araddr),
        .arlen(m1_arlen), .arsize(m1_arsize), .arburst(m1_arburst),
        .rdata(m1_rdata), .rresp(m1_rresp), .rlast(m1_rlast), .rvalid(m1_rvalid), .rready(m1_rready),
        .err_inject(err_inject1));

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    int r0_hs_n = 0, r0_first_cyc = -1, r0_last_cyc = -1;
    int r1_hs_n = 0, r1_first_cyc = -1, r1_last_cyc = -1;
    int take0_n = 0, take0_first_cyc = -1, take0_last_cyc = -1;
    int take1_n = 0, take1_first_cyc = -1, take1_last_cyc = -1;
    always @(posedge clk) begin
        if (clr) begin
            r0_hs_n <= 0; r0_first_cyc <= -1; r0_last_cyc <= -1;
            r1_hs_n <= 0; r1_first_cyc <= -1; r1_last_cyc <= -1;
            take0_n <= 0; take0_first_cyc <= -1; take0_last_cyc <= -1;
            take1_n <= 0; take1_first_cyc <= -1; take1_last_cyc <= -1;
        end else begin
            if (m0_rvalid && m0_rready) begin
                if (r0_hs_n == 0) r0_first_cyc <= cyc;
                r0_last_cyc <= cyc;
                r0_hs_n <= r0_hs_n + 1;
            end
            if (m1_rvalid && m1_rready) begin
                if (r1_hs_n == 0) r1_first_cyc <= cyc;
                r1_last_cyc <= cyc;
                r1_hs_n <= r1_hs_n + 1;
            end
            if (take0) begin
                if (take0_n == 0) take0_first_cyc <= cyc;
                take0_last_cyc <= cyc;
                take0_n <= take0_n + 1;
            end
            if (take1) begin
                if (take1_n == 0) take1_first_cyc <= cyc;
                take1_last_cyc <= cyc;
                take1_n <= take1_n + 1;
            end
        end
    end

    int fails = 0, checks = 0;
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 20) $display("FAIL: %s got %0d want %0d", what, got, exp);
        end
    endtask

    task automatic drive_start(input logic [31:0] b, input logic [31:0] st, input logic [31:0] nr);
        @(negedge clk);
        base_addr = b; stride = st; nrec = nr;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
    endtask

    task automatic wait_done(input int limit);
        int g = 0;
        while (!done && g < limit) begin @(negedge clk); g++; end
        checks++;
        if (!done) begin fails++; $display("FAIL: done timeout"); end
    endtask

    // Read every record of channel 0 or 1 and compare all words. Take overlaps the last word cycle.
    task automatic consume0(input int nrecs, input logic [31:0] base, input logic [31:0] stride_full, output int fl);
        logic [63:0] exp;
        fl = 0;
        for (int r = 0; r < nrecs; r++) begin
            while (!rec_valid0) @(negedge clk);
            for (int w = 0; w < NW; w++) begin
                rd_idx0 = 5'(w);
                take0 = (w == NW-1);
                @(posedge clk);
                @(negedge clk);
                exp = mword(base + 32'(2*r) * stride_full + 32'(w) * 8);
                if (rd_data0 !== exp) begin
                    fl++;
                    if (fl <= 4) $display("FAIL: ch0 rec %0d w %0d got %016h want %016h", r, w, rd_data0, exp);
                end
            end
            take0 = 1'b0;
        end
    endtask

    task automatic consume1(input int nrecs, input logic [31:0] base, input logic [31:0] stride_full, output int fl);
        logic [63:0] exp;
        fl = 0;
        for (int r = 0; r < nrecs; r++) begin
            while (!rec_valid1) @(negedge clk);
            for (int w = 0; w < NW; w++) begin
                rd_idx1 = 5'(w);
                take1 = (w == NW-1);
                @(posedge clk);
                @(negedge clk);
                exp = mword(base + 32'(2*r + 1) * stride_full + 32'(w) * 8);
                if (rd_data1 !== exp) begin
                    fl++;
                    if (fl <= 4) $display("FAIL: ch1 rec %0d w %0d got %016h want %016h", r, w, rd_data1, exp);
                end
            end
            take1 = 1'b0;
        end
    endtask

    initial begin
        int f0, f1, t0, t1, bytes, cycles;
        logic [31:0] b, st;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        // ---- case 1: three records, even/odd split, every word checked
        b = 32'h0000_1000; st = 32'h0000_0180;
        drive_start(b, st, 32'd3);
        fork
            consume0(2, b, st, f0);
            consume1(1, b, st, f1);
        join
        wait_done(400);
        checks += 2;
        if (f0 != 0) begin fails++; $display("FAIL: case1 ch0 %0d word failures", f0); end
        if (f1 != 0) begin fails++; $display("FAIL: case1 ch1 %0d word failures", f1); end
        chk("case1 beats", 64'(beats), 64'd96);
        chk("case1 bursts", 64'(bursts), 64'd6);
        chk("case1 ar_count0", 64'(u_s0.ar_count), 64'd4);
        chk("case1 ar_count1", 64'(u_s1.ar_count), 64'd2);
        chk("case1 err", 64'(err), 64'd0);

        // ---- case 2: a record crossing a 4 KB page boundary on channel 0
        b = 32'h0000_0F08; st = 32'h0000_0100;
        drive_start(b, st, 32'd2);
        fork
            consume0(1, b, st, f0);
            consume1(1, b, st, f1);
        join
        wait_done(400);
        checks += 2;
        if (f0 != 0) begin fails++; $display("FAIL: case2 ch0 %0d word failures", f0); end
        if (f1 != 0) begin fails++; $display("FAIL: case2 ch1 %0d word failures", f1); end
        chk("case2 beats", 64'(beats), 64'd64);
        chk("case2 bursts", 64'(bursts), 64'd5);

        // ---- case 3: error sticks on one channel and clears on the next start
        err_inject1 = 1'b1;
        b = 32'h0000_2000; st = 32'h0000_0100;
        drive_start(b, st, 32'd2);
        fork
            consume0(1, b, st, f0);
            consume1(1, b, st, f1);
        join
        wait_done(400);
        chk("case3 err sticky", 64'(err), 64'd1);
        err_inject1 = 1'b0;
        drive_start(b, st, 32'd2);
        fork
            consume0(1, b, st, f0);
            consume1(1, b, st, f1);
        join
        wait_done(400);
        chk("case3 err cleared", 64'(err), 64'd0);

        // ---- case 4: zero records completes with no request
        drive_start(32'h0000_3000, 32'h0000_0100, 32'd0);
        wait_done(100);
        chk("case4 beats", 64'(beats), 64'd0);
        chk("case4 bursts", 64'(bursts), 64'd0);

        // ---- case 5: 128 records at full consumer rate; measure aggregate bytes per clock
        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        b = 32'h0000_1000; st = 32'h0000_0100;
        t0 = cyc;
        drive_start(b, st, 32'd128);
        fork
            consume0(64, b, st, f0);
            consume1(64, b, st, f1);
        join
        wait_done(6000);
        t1 = cyc;
        bytes = 128 * 32 * 8;
        cycles = t1 - t0;
        checks += 2;
        if (f0 != 0) begin fails++; $display("FAIL: case5 ch0 %0d word failures", f0); end
        if (f1 != 0) begin fails++; $display("FAIL: case5 ch1 %0d word failures", f1); end
        chk("case5 beats", 64'(beats), 64'(128 * 32));
        chk("case5 ovf-free", 64'(err), 64'd0);
        begin
            int span0, span1, tspan0, tspan1, agg_first, agg_last, agg_span;
            span0 = r0_last_cyc - r0_first_cyc + 1;
            span1 = r1_last_cyc - r1_first_cyc + 1;
            tspan0 = take0_last_cyc - take0_first_cyc + 1;
            tspan1 = take1_last_cyc - take1_first_cyc + 1;
            agg_first = (r0_first_cyc < r1_first_cyc) ? r0_first_cyc : r1_first_cyc;
            agg_last  = (r0_last_cyc > r1_last_cyc) ? r0_last_cyc : r1_last_cyc;
            agg_span = agg_last - agg_first + 1;
            $display("RATE_RD_DUAL records 128 beats %0d cycles %0d bytes_per_clk %0.3f data_bpc %0.3f data_span0 %0d bubbles0 %0d data_span1 %0d bubbles1 %0d agg_data_span %0d take_span0 %0d take_span1 %0d",
                     128*32, cycles, real'(bytes)/real'(cycles), real'(bytes)/real'(agg_span),
                     span0, span0 - r0_hs_n, span1, span1 - r1_hs_n,
                     agg_span, tspan0, tspan1);
            chk("case5 ch0 data 100 percent zero bubbles", 64'(span0 == r0_hs_n && r0_hs_n == 64*32), 64'd1);
            chk("case5 ch1 data 100 percent zero bubbles", 64'(span1 == r1_hs_n && r1_hs_n == 64*32), 64'd1);
            chk("case5 aggregate 100 percent line rate", 64'(agg_span == r0_hs_n && r0_hs_n == r1_hs_n), 64'd1);
            chk("case5 consumer ch0 zero gaps", 64'(take0_n == 64 && tspan0 == 63*32 + 1), 64'd1);
            chk("case5 consumer ch1 zero gaps", 64'(take1_n == 64 && tspan1 == 63*32 + 1), 64'd1);
        end

        if (fails == 0) $display(" PASS: rec_rd_dual %0d checks", checks);
        else $display("FAIL: rec_rd_dual %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
