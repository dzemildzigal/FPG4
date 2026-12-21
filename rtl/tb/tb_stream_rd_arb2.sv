`timescale 1ns/1ps
// tb_stream_rd_arb2: two AXI4 read masters share one physical read port with zero R bubbles at handoff.

module stream_rd_arb2_slave (
    input  logic        clk,
    input  logic        clr,
    output logic        arready,
    input  logic        arvalid,
    input  logic [31:0] araddr,
    input  logic [7:0]  arlen,
    output logic [63:0] rdata,
    output logic [1:0]  rresp,
    output logic        rlast,
    output logic        rvalid,
    input  logic        rready
);
    logic [31:0] q_addr [0:31];
    logic [7:0]  q_len  [0:31];
    logic [4:0]  q_head, q_tail;
    logic [5:0]  q_count;
    logic [7:0]  cur_beat;

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire r_last_hs = r_hs && rlast;

    assign arready = (q_count < 6'd24);
    assign rvalid  = (q_count != 6'd0);
    assign rdata   = mword(q_addr[q_head] + (32'(cur_beat) << 3));
    assign rresp   = 2'b00;
    assign rlast   = rvalid && (cur_beat == q_len[q_head]);

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 5'd0; q_tail <= 5'd0; q_count <= 6'd0; cur_beat <= 8'd0;
        end else begin
            if (ar_hs) begin
                q_addr[q_tail] <= araddr;
                q_len[q_tail]  <= arlen;
                q_tail <= q_tail + 5'd1;
            end
            if (r_hs) begin
                if (rlast) begin
                    q_head <= q_head + 5'd1;
                    cur_beat <= 8'd0;
                end else begin
                    cur_beat <= cur_beat + 8'd1;
                end
            end
            q_count <= q_count + (ar_hs ? 6'd1 : 6'd0) - (r_last_hs ? 6'd1 : 6'd0);
        end
    end
endmodule

module tb_stream_rd_arb2;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    logic a_arvalid = 0, a_arready, a_rlast, a_rvalid, a_rready = 1;
    logic [31:0] a_araddr = 0;
    logic [7:0] a_arlen = 0;
    logic [2:0] a_arsize = 3'b011;
    logic [1:0] a_arburst = 2'b01;
    logic a_arlock = 0;
    logic [3:0] a_arcache = 4'b0011;
    logic [2:0] a_arprot = 0;
    logic [3:0] a_arqos = 0, a_arregion = 0;
    logic [63:0] a_rdata;
    logic [1:0] a_rresp;

    logic b_arvalid = 0, b_arready, b_rlast, b_rvalid, b_rready = 1;
    logic [31:0] b_araddr = 0;
    logic [7:0] b_arlen = 0;
    logic [2:0] b_arsize = 3'b011;
    logic [1:0] b_arburst = 2'b01;
    logic b_arlock = 0;
    logic [3:0] b_arcache = 4'b0011;
    logic [2:0] b_arprot = 0;
    logic [3:0] b_arqos = 0, b_arregion = 0;
    logic [63:0] b_rdata;
    logic [1:0] b_rresp;

    logic [31:0] m_araddr;
    logic [7:0] m_arlen;
    logic [2:0] m_arsize;
    logic [1:0] m_arburst;
    logic m_arlock;
    logic [3:0] m_arcache;
    logic [2:0] m_arprot;
    logic [3:0] m_arqos, m_arregion;
    logic m_arvalid, m_arready;
    logic [63:0] m_rdata;
    logic [1:0] m_rresp;
    logic m_rlast, m_rvalid, m_rready;

    stream_rd_arb2 #(.AXI_AW(32), .QDEPTH(16)) dut (
        .clk(clk), .clr(clr),
        .a_arvalid(a_arvalid), .a_arready(a_arready), .a_araddr(a_araddr), .a_arlen(a_arlen),
        .a_arsize(a_arsize), .a_arburst(a_arburst), .a_arlock(a_arlock), .a_arcache(a_arcache),
        .a_arprot(a_arprot), .a_arqos(a_arqos), .a_arregion(a_arregion),
        .a_rdata(a_rdata), .a_rresp(a_rresp), .a_rlast(a_rlast), .a_rvalid(a_rvalid), .a_rready(a_rready),
        .b_arvalid(b_arvalid), .b_arready(b_arready), .b_araddr(b_araddr), .b_arlen(b_arlen),
        .b_arsize(b_arsize), .b_arburst(b_arburst), .b_arlock(b_arlock), .b_arcache(b_arcache),
        .b_arprot(b_arprot), .b_arqos(b_arqos), .b_arregion(b_arregion),
        .b_rdata(b_rdata), .b_rresp(b_rresp), .b_rlast(b_rlast), .b_rvalid(b_rvalid), .b_rready(b_rready),
        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
        .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache),
        .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos), .m_axi_arregion(m_arregion),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
        .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast),
        .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready));

    stream_rd_arb2_slave u_s (
        .clk(clk), .clr(clr), .arready(m_arready), .arvalid(m_arvalid), .araddr(m_araddr),
        .arlen(m_arlen), .rdata(m_rdata), .rresp(m_rresp), .rlast(m_rlast),
        .rvalid(m_rvalid), .rready(m_rready));

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    int a_seen = 0, b_seen = 0, p_seen = 0;
    int a_err = 0, b_err = 0;
    int p_first = -1, p_last = -1;
    logic [31:0] a_base = 0, b_base = 0;

    always @(posedge clk) begin
        if (clr) begin
            a_seen <= 0; b_seen <= 0; p_seen <= 0;
            a_err <= 0; b_err <= 0; p_first <= -1; p_last <= -1;
        end else begin
            if (a_rvalid && a_rready) begin
                a_seen <= a_seen + 1;
                if (a_rdata !== mword(a_base + 32'(a_seen * 8))) a_err <= a_err + 1;
            end
            if (b_rvalid && b_rready) begin
                b_seen <= b_seen + 1;
                if (b_rdata !== mword(b_base + 32'(b_seen * 8))) b_err <= b_err + 1;
            end
            if (m_rvalid && m_rready) begin
                if (p_seen == 0) p_first <= cyc;
                p_last <= cyc;
                p_seen <= p_seen + 1;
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

    task automatic send_a(input logic [31:0] base, input int nburst, input int beats);
        for (int b = 0; b < nburst; b++) begin
            @(negedge clk);
            a_araddr = base + 32'(b * beats * 8);
            a_arlen = 8'(beats - 1);
            a_arvalid = 1'b1;
            #1;
            while (!a_arready) begin @(negedge clk); #1; end
            @(posedge clk);
        end
        @(negedge clk);
        a_arvalid = 1'b0;
    endtask

    task automatic send_b(input logic [31:0] base, input int nburst, input int beats);
        for (int b = 0; b < nburst; b++) begin
            @(negedge clk);
            b_araddr = base + 32'(b * beats * 8);
            b_arlen = 8'(beats - 1);
            b_arvalid = 1'b1;
            #1;
            while (!b_arready) begin @(negedge clk); #1; end
            @(posedge clk);
        end
        @(negedge clk);
        b_arvalid = 1'b0;
    endtask

    task automatic clear_all();
        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
    endtask

    task automatic wait_beats(input int na, input int nb, input int limit);
        int g = 0;
        while (((a_seen < na) || (b_seen < nb)) && g < limit) begin
            @(negedge clk);
            g++;
        end
    endtask

    initial begin
        int span;
        clear_all();

        // ---- case 1: simultaneous 4-beat bursts, A then B, physical R stays full at handoff
        a_base = 32'h0000_1000; b_base = 32'h0000_2000;
        fork
            send_a(a_base, 1, 4);
            send_b(b_base, 1, 4);
        join
        wait_beats(4, 4, 100);
        repeat (2) @(negedge clk);
        chk("case1 a beats", 64'(a_seen), 64'd4);
        chk("case1 b beats", 64'(b_seen), 64'd4);
        chk("case1 a data", 64'(a_err), 64'd0);
        chk("case1 b data", 64'(b_err), 64'd0);
        chk("case1 phys beats", 64'(p_seen), 64'd8);
        span = p_last - p_first + 1;
        chk("case1 phys span", 64'(span), 64'd8);
        chk("case1 phys bubbles", 64'(span - p_seen), 64'd0);
        $display("RATE_ARB2 handoff beats %0d data_span %0d bubbles %0d", p_seen, span, span - p_seen);

        // ---- case 2: 8 bursts x 32 beats per client, continuous round-robin, 100 % physical R
        clear_all();
        a_base = 32'h0001_0000; b_base = 32'h0002_0000;
        fork
            send_a(a_base, 8, 32);
            send_b(b_base, 8, 32);
        join
        wait_beats(256, 256, 2000);
        repeat (2) @(negedge clk);
        chk("case2 a beats", 64'(a_seen), 64'd256);
        chk("case2 b beats", 64'(b_seen), 64'd256);
        chk("case2 a data", 64'(a_err), 64'd0);
        chk("case2 b data", 64'(b_err), 64'd0);
        chk("case2 phys beats", 64'(p_seen), 64'd512);
        span = p_last - p_first + 1;
        chk("case2 phys span", 64'(span), 64'd512);
        chk("case2 phys bubbles", 64'(span - p_seen), 64'd0);
        $display("RATE_ARB2 long beats %0d data_span %0d bubbles %0d data_bpc %0.3f",
                 p_seen, span, span - p_seen, real'(p_seen * 8) / real'(span));

        // ---- case 3: B ready stalls its beat; physical R waits and no beat is lost
        clear_all();
        a_base = 32'h0003_0000; b_base = 32'h0004_0000;
        b_rready = 1'b0;
        fork
            send_a(a_base, 1, 4);
            send_b(b_base, 1, 4);
        join
        wait_beats(4, 0, 100);
        repeat (5) @(negedge clk);
        chk("case3 b held while not ready", 64'(b_seen), 64'd0);
        b_rready = 1'b1;
        wait_beats(4, 4, 100);
        repeat (2) @(negedge clk);
        chk("case3 a beats", 64'(a_seen), 64'd4);
        chk("case3 b beats", 64'(b_seen), 64'd4);
        chk("case3 a data", 64'(a_err), 64'd0);
        chk("case3 b data", 64'(b_err), 64'd0);

        if (fails == 0) $display(" PASS: stream_rd_arb2 %0d checks", checks);
        else $display("FAIL: stream_rd_arb2 %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
