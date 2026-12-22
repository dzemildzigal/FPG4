`timescale 1ns/1ps
// tb_stream_top: the integrated stream wrapper with the four-port zero-wait memory model.
//
// Three phases prove line rate with the source and sink both at interface rate:
//   1. full engine weight load: 255 tiles, weight readers 0/1/2 on HP3/HP0/HP1
//   2. record read pair: 256 records, channel 0 on HP2 and channel 1 on HP3
//   3. all four ports together: record pair + full DMA activation read + a 4-tile weight load
//      that fits the merge FIFO so port sharing cannot drive a consumer stall
//
// The memory model answers every accepted AR with one 64-bit beat per clock. Every phase
// requires span == beats, zero bubbles, exact monitor bytes, and zero stall counters.

module top_mem_port (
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
    input  logic        rready,

    output logic        awready,
    input  logic        awvalid,
    input  logic [31:0] awaddr,
    input  logic [7:0]  awlen,
    output logic        wready,
    input  logic [63:0] wdata,
    input  logic [7:0]  wstrb,
    input  logic        wlast,
    input  logic        wvalid,
    output logic [1:0]  bresp,
    output logic        bvalid,
    input  logic        bready,

    output logic [31:0] rd_beats,
    output logic [31:0] wr_beats,
    output logic [31:0] errors
);
    logic [31:0] q_addr [0:63];
    logic [7:0]  q_len  [0:63];
    logic [5:0]  q_head, q_tail;
    logic [6:0]  q_count;
    logic [7:0]  cur_beat;

    logic [31:0] wq_addr [0:63];
    logic [7:0]  wq_len  [0:63];
    logic [5:0]  wq_head, wq_tail;
    logic [6:0]  wq_count;
    logic [7:0]  w_beat_q;
    logic        bvalid_q;

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    assign arready = (q_count < 7'd60);
    assign rvalid  = (q_count != 7'd0);
    assign rdata   = mword(q_addr[q_head] + (32'(cur_beat) << 3));
    assign rresp   = 2'b00;
    assign rlast   = rvalid && (cur_beat == q_len[q_head]);

    assign awready = (wq_count < 7'd60);
    assign wready  = (wq_count != 7'd0);
    assign bresp   = 2'b00;
    assign bvalid  = bvalid_q;

    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire r_last_hs = r_hs && rlast;
    wire aw_hs = awvalid && awready;
    wire w_hs  = wvalid && wready;
    wire b_hs  = bvalid && bready;
    wire w_last_hs = w_hs && wlast;

    always @(posedge clk) begin
        if (clr) begin
            q_head <= 6'd0; q_tail <= 6'd0; q_count <= 7'd0; cur_beat <= 8'd0;
            wq_head <= 6'd0; wq_tail <= 6'd0; wq_count <= 7'd0; w_beat_q <= 8'd0;
            bvalid_q <= 1'b0;
            rd_beats <= 32'd0; wr_beats <= 32'd0; errors <= 32'd0;
        end else begin
            if (ar_hs) begin
                q_addr[q_tail] <= araddr;
                q_len[q_tail]  <= arlen;
                q_tail <= q_tail + 6'd1;
            end
            if (r_hs) begin
                rd_beats <= rd_beats + 32'd1;
                if (rlast) begin
                    q_head <= q_head + 6'd1;
                    cur_beat <= 8'd0;
                end else begin
                    cur_beat <= cur_beat + 8'd1;
                end
            end
            q_count <= q_count + (ar_hs ? 7'd1 : 7'd0) - (r_last_hs ? 7'd1 : 7'd0);

            if (aw_hs) begin
                wq_addr[wq_tail] <= awaddr;
                wq_len[wq_tail]  <= awlen;
                wq_tail <= wq_tail + 6'd1;
            end
            if (w_hs) begin
                wr_beats <= wr_beats + 32'd1;
                if (wlast !== (w_beat_q == wq_len[wq_head])) errors <= errors + 32'd1;
                if (wlast) begin
                    wq_head <= wq_head + 6'd1;
                    w_beat_q <= 8'd0;
                end else begin
                    w_beat_q <= w_beat_q + 8'd1;
                end
            end
            wq_count <= wq_count + (aw_hs ? 7'd1 : 7'd0) - (w_last_hs ? 7'd1 : 7'd0);
            case ({w_last_hs, b_hs})
                2'b10: bvalid_q <= 1'b1;
                2'b01: bvalid_q <= 1'b0;
                default: ;
            endcase
        end
    end
endmodule

module tb_stream_top;
    localparam int unsigned DMA_BEATS = 4096;
    localparam int unsigned NREC      = 256;
    localparam int unsigned NWORD     = 32;
    localparam int unsigned WEIGHT_TILES_FULL = 255;
    localparam int unsigned WEIGHT_BEATS_FULL = 6 * WEIGHT_TILES_FULL;
    localparam int unsigned WEIGHT_TILES_MIX  = 4;
    localparam int unsigned WEIGHT_BEATS_MIX  = 6 * WEIGHT_TILES_MIX;
    localparam int unsigned REC_CH_BEATS = (NREC / 2) * NWORD;
    localparam int unsigned EXP_BEATS0 = DMA_BEATS + WEIGHT_BEATS_MIX;
    localparam int unsigned EXP_BEATS1 = WEIGHT_BEATS_MIX;
    localparam int unsigned EXP_BEATS2 = REC_CH_BEATS;
    localparam int unsigned EXP_BEATS3 = REC_CH_BEATS + WEIGHT_BEATS_MIX;
    localparam int unsigned WR_DMA_BEATS = 1024;
    localparam int unsigned WR_REC_N     = 128;
    localparam int unsigned WR_REC_BEATS = WR_REC_N * 12;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;

    // Engine AXI4-Lite
    logic [11:0] e_awaddr = '0, e_araddr = '0;
    logic        e_awvalid = 1'b0, e_wvalid = 1'b0, e_bready = 1'b1;
    logic        e_arvalid = 1'b0, e_rready = 1'b1;
    logic [31:0] e_wdata = '0, e_rdata;
    logic [3:0]  e_wstrb = 4'hF;
    logic        e_awready, e_wready, e_bvalid, e_arready, e_rvalid;
    logic [1:0]  e_bresp, e_rresp;

    // DMA AXI4-Lite
    logic [11:0] d_awaddr = '0, d_araddr = '0;
    logic        d_awvalid = 1'b0, d_wvalid = 1'b0, d_bready = 1'b1;
    logic        d_arvalid = 1'b0, d_rready = 1'b1;
    logic [31:0] d_wdata = '0, d_rdata;
    logic [3:0]  d_wstrb = 4'hF;
    logic        d_awready, d_wready, d_bvalid, d_arready, d_rvalid;
    logic [1:0]  d_bresp, d_rresp;

    // Record read controls
    logic        rec_start = 1'b0;
    logic [31:0] rec_base_addr = 32'd0, rec_stride = 32'd0, rec_nrec = 32'd0;
    logic [4:0]  rec_rd_idx0 = 5'd0, rec_rd_idx1 = 5'd0;
    logic        rec_take0 = 1'b0, rec_take1 = 1'b0;
    logic [63:0] rec_data0, rec_data1;
    logic        rec_valid0, rec_valid1, rec_busy, rec_done, rec_err;
    logic [31:0] rec_beats, rec_bursts;

    logic [31:0] axis_beats;
    logic        axis_last_seen;

    // Physical HP ports
    logic [3:0][31:0] m_araddr, m_awaddr;
    logic [3:0][7:0]  m_arlen, m_awlen;
    logic [3:0][2:0]  m_arsize, m_awsize;
    logic [3:0][1:0]  m_arburst, m_awburst;
    logic [3:0]       m_arlock, m_awlock;
    logic [3:0][3:0]  m_arcache, m_awcache;
    logic [3:0][2:0]  m_arprot, m_awprot;
    logic [3:0][3:0]  m_arqos, m_awqos;
    logic [3:0][3:0]  m_arregion, m_awregion;
    logic [3:0]       m_arvalid, m_awvalid;
    logic [3:0]       m_arready, m_awready;
    logic [3:0][63:0] m_rdata;
    logic [3:0][1:0]  m_rresp, m_bresp;
    logic [3:0]       m_rlast, m_rvalid, m_rready;
    logic [3:0][63:0] m_wdata;
    logic [3:0][7:0]  m_wstrb;
    logic [3:0]       m_wlast, m_wvalid, m_wready;
    logic [3:0]       m_bvalid, m_bready;

    // Static force-source variables for the write-phase test drivers. Procedural force
    // statements cannot use automatic task variables.
    logic [31:0] f_base0, f_addr0;
    logic [63:0] f_data0, f_dma_data;
    logic        f_dma_last;

    logic [3:0] mon_start = 4'd0;
    logic [3:0][31:0] mon_rd_bytes_req, mon_rd_bytes_got;
    logic [3:0][31:0] mon_wr_bytes_req, mon_wr_bytes_got;
    logic [3:0][31:0] mon_rd_busy_cycles, mon_wr_busy_cycles;
    logic [3:0][31:0] mon_rd_req_stall_cycles, mon_wr_req_stall_cycles;
    logic [3:0][31:0] mon_r_master_stall_cycles, mon_w_master_stall_cycles;
    logic [3:0][31:0] mon_b_stall_cycles;

    stream_top #(
        .NLAYER(1), .NLW(1), .PW(7), .RAW(32), .AW(12), .LANES(64),
        .AXI_AW(32), .QDEPTH(16), .NWORD(NWORD)
    ) dut (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(e_awaddr), .s_axil_awprot(3'd0), .s_axil_awvalid(e_awvalid), .s_axil_awready(e_awready),
        .s_axil_wdata(e_wdata), .s_axil_wstrb(e_wstrb), .s_axil_wvalid(e_wvalid), .s_axil_wready(e_wready),
        .s_axil_bresp(e_bresp), .s_axil_bvalid(e_bvalid), .s_axil_bready(e_bready),
        .s_axil_araddr(e_araddr), .s_axil_arprot(3'd0), .s_axil_arvalid(e_arvalid), .s_axil_arready(e_arready),
        .s_axil_rdata(e_rdata), .s_axil_rresp(e_rresp), .s_axil_rvalid(e_rvalid), .s_axil_rready(e_rready),

        .s_dma_axil_awaddr(d_awaddr), .s_dma_axil_awprot(3'd0), .s_dma_axil_awvalid(d_awvalid), .s_dma_axil_awready(d_awready),
        .s_dma_axil_wdata(d_wdata), .s_dma_axil_wstrb(d_wstrb), .s_dma_axil_wvalid(d_wvalid), .s_dma_axil_wready(d_wready),
        .s_dma_axil_bresp(d_bresp), .s_dma_axil_bvalid(d_bvalid), .s_dma_axil_bready(d_bready),
        .s_dma_axil_araddr(d_araddr), .s_dma_axil_arprot(3'd0), .s_dma_axil_arvalid(d_arvalid), .s_dma_axil_arready(d_arready),
        .s_dma_axil_rdata(d_rdata), .s_dma_axil_rresp(d_rresp), .s_dma_axil_rvalid(d_rvalid), .s_dma_axil_rready(d_rready),

        .rec_start(rec_start), .rec_base_addr(rec_base_addr), .rec_stride(rec_stride), .rec_nrec(rec_nrec),
        .rec_rd_idx0(rec_rd_idx0), .rec_rd_idx1(rec_rd_idx1), .rec_take0(rec_take0), .rec_take1(rec_take1),
        .rec_data0(rec_data0), .rec_data1(rec_data1), .rec_valid0(rec_valid0), .rec_valid1(rec_valid1),
        .rec_busy(rec_busy), .rec_done(rec_done), .rec_err(rec_err),
        .rec_beats(rec_beats), .rec_bursts(rec_bursts),

        .axis_beats(axis_beats), .axis_last_seen(axis_last_seen),

        .mon_start(mon_start),
        .mon_rd_bytes_req(mon_rd_bytes_req), .mon_rd_bytes_got(mon_rd_bytes_got),
        .mon_wr_bytes_req(mon_wr_bytes_req), .mon_wr_bytes_got(mon_wr_bytes_got),
        .mon_rd_busy_cycles(mon_rd_busy_cycles), .mon_wr_busy_cycles(mon_wr_busy_cycles),
        .mon_rd_req_stall_cycles(mon_rd_req_stall_cycles), .mon_wr_req_stall_cycles(mon_wr_req_stall_cycles),
        .mon_r_master_stall_cycles(mon_r_master_stall_cycles), .mon_w_master_stall_cycles(mon_w_master_stall_cycles),
        .mon_b_stall_cycles(mon_b_stall_cycles),

        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize), .m_axi_arburst(m_arburst),
        .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache), .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos),
        .m_axi_arregion(m_arregion), .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
        .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid),
        .m_axi_rready(m_rready),
        .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize), .m_axi_awburst(m_awburst),
        .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache), .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos),
        .m_axi_awregion(m_awregion), .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready),
        .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_wlast), .m_axi_wvalid(m_wvalid),
        .m_axi_wready(m_wready), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready)
    );

    logic [31:0] slv_rd_beats [0:3];
    logic [31:0] slv_wr_beats [0:3];
    logic [31:0] slv_errors [0:3];

    generate
        for (genvar p = 0; p < 4; p++) begin : g_slv
            logic arready, rlast, rvalid, awready, wready, bvalid;
            logic [63:0] rdata;
            logic [1:0] rresp, bresp;
            top_mem_port u_mem (
                .clk(clk), .clr(clr),
                .arready(arready), .arvalid(m_arvalid[p]), .araddr(m_araddr[p]), .arlen(m_arlen[p]),
                .rdata(rdata), .rresp(rresp), .rlast(rlast), .rvalid(rvalid), .rready(m_rready[p]),
                .awready(awready), .awvalid(m_awvalid[p]), .awaddr(m_awaddr[p]), .awlen(m_awlen[p]),
                .wready(wready), .wdata(m_wdata[p]), .wstrb(m_wstrb[p]), .wlast(m_wlast[p]), .wvalid(m_wvalid[p]),
                .bresp(bresp), .bvalid(bvalid), .bready(m_bready[p]),
                .rd_beats(slv_rd_beats[p]), .wr_beats(slv_wr_beats[p]), .errors(slv_errors[p])
            );
            assign m_arready[p] = arready;
            assign m_rdata[p]   = rdata;
            assign m_rresp[p]   = rresp;
            assign m_rlast[p]   = rlast;
            assign m_rvalid[p]  = rvalid;
            assign m_awready[p] = awready;
            assign m_wready[p]  = wready;
            assign m_bresp[p]   = bresp;
            assign m_bvalid[p]  = bvalid;
        end
    endgenerate

    // Per-port active span counters.
    int p_rd_beats [0:3];
    int p_rd_first [0:3];
    int p_rd_last  [0:3];
    int p_wr_beats [0:3];
    int p_wr_first [0:3];
    int p_wr_last  [0:3];
    int all4_cycles = 0;
    int cyc = 0;
    wire [3:0] r_hs_vec = m_rvalid & m_rready;

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (clr) begin
            all4_cycles <= 0;
            for (int p = 0; p < 4; p++) begin
                p_rd_beats[p] <= 0; p_rd_first[p] <= -1; p_rd_last[p] <= -1;
                p_wr_beats[p] <= 0; p_wr_first[p] <= -1; p_wr_last[p] <= -1;
            end
        end else begin
            if (&r_hs_vec) all4_cycles <= all4_cycles + 1;
            for (int p = 0; p < 4; p++) begin
                if (m_rvalid[p] && m_rready[p]) begin
                    if (p_rd_beats[p] == 0) p_rd_first[p] <= cyc;
                    p_rd_last[p] <= cyc;
                    p_rd_beats[p] <= p_rd_beats[p] + 1;
                end
                if (m_wvalid[p] && m_wready[p]) begin
                    if (p_wr_beats[p] == 0) p_wr_first[p] <= cyc;
                    p_wr_last[p] <= cyc;
                    p_wr_beats[p] <= p_wr_beats[p] + 1;
                end
            end
        end
    end

    task automatic eng_wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        while (e_bvalid) @(negedge clk);
        e_awaddr = a; e_awvalid = 1'b1; e_wdata = d; e_wvalid = 1'b1;
        while (!(e_awready && e_wready)) @(negedge clk);
        @(negedge clk);
        e_awvalid = 1'b0; e_wvalid = 1'b0;
        while (!e_bvalid) @(negedge clk);
        @(negedge clk);
    endtask

    task automatic dma_wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        while (d_bvalid) @(negedge clk);
        d_awaddr = a; d_awvalid = 1'b1; d_wdata = d; d_wvalid = 1'b1;
        while (!(d_awready && d_wready)) @(negedge clk);
        @(negedge clk);
        d_awvalid = 1'b0; d_wvalid = 1'b0;
        while (!d_bvalid) @(negedge clk);
        @(negedge clk);
    endtask

    task automatic dma_rd(input logic [11:0] a, output logic [31:0] d);
        @(negedge clk);
        while (d_rvalid) @(negedge clk);
        d_araddr = a; d_arvalid = 1'b1;
        while (!d_arready) @(negedge clk);
        @(negedge clk);
        d_arvalid = 1'b0;
        while (!d_rvalid) @(negedge clk);
        d = d_rdata;
        @(negedge clk);
    endtask

    int checks = 0;
    int fails = 0;
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 40) $display("FAIL: %s got %0d want %0d", what, got, exp);
        end
    endtask

    task automatic reset_dut;
        begin
            clr = 1'b1;
            rec_start = 1'b0;
            e_awvalid = 1'b0; e_wvalid = 1'b0; e_arvalid = 1'b0;
            d_awvalid = 1'b0; d_wvalid = 1'b0; d_arvalid = 1'b0;
            repeat (4) @(negedge clk);
            clr = 1'b0;
            repeat (2) @(negedge clk);
            mon_start = 4'hF;
            @(negedge clk);
            mon_start = 4'h0;
            @(negedge clk);
        end
    endtask

    task automatic cfg_engine(input logic [7:0] kb);
        begin
            eng_wr(12'h0AC, 32'd0);   // WIN_BASE
            eng_wr(12'h0B0, 32'd0);   // WIN_BLK
            eng_wr(12'h0B4, 32'd0);   // WIN_N = 0: free-running store load
            eng_wr(12'h0BC, 32'd1);   // D_IMG_N
            eng_wr(12'h0C0, 32'd1);   // D_ACC_WORDS
            eng_wr(12'h0E8, 32'd0);   // ENC_BASE
            // Descriptor layer 0: order=1, wsrc=1, last=1, d_m=16, d_n=16, d_kb=kb.
            eng_wr(12'h024, 32'h0000_0000); eng_wr(12'h028, 32'h9810_1000 | 32'(kb));
            eng_wr(12'h024, 32'h0000_0010); eng_wr(12'h028, 32'h0000_0000);
            eng_wr(12'h024, 32'h0000_0020); eng_wr(12'h028, 32'h0040_0000);
            eng_wr(12'h024, 32'h0000_0030); eng_wr(12'h028, 32'h0010_0000);
        end
    endtask

    task automatic cfg_record;
        begin
            rec_base_addr = 32'h0100_0000;
            rec_stride    = 32'(NWORD * 8);
            rec_nrec      = 32'(NREC);
            rec_rd_idx0   = 5'd0;
            rec_rd_idx1   = 5'd0;
            rec_take0     = 1'b1;
            rec_take1     = 1'b1;
        end
    endtask

    task automatic check_ports(input string tag,
                               input int e0, input int e1, input int e2, input int e3);
        int exp_beats [0:3];
        int beats, span, bub;
        begin
            exp_beats[0] = e0; exp_beats[1] = e1;
            exp_beats[2] = e2; exp_beats[3] = e3;
            for (int p = 0; p < 4; p++) begin
                beats = p_rd_beats[p];
                span  = (beats == 0) ? 0 : (p_rd_last[p] - p_rd_first[p] + 1);
                bub   = span - beats;
                chk($sformatf("%s HP%0d read beats", tag, p), 64'(beats), 64'(exp_beats[p]));
                chk($sformatf("%s HP%0d read span", tag, p), 64'(span), 64'(beats));
                chk($sformatf("%s HP%0d read bubbles", tag, p), 64'(bub), 64'd0);
                $display("RATE_STREAM_TOP %s HP%0d read beats %0d span %0d bubbles %0d data_bpc 8.000",
                         tag, p, beats, span, bub);
                chk($sformatf("%s HP%0d mon rd bytes got", tag, p),
                    64'(mon_rd_bytes_got[p]), 64'(exp_beats[p] * 8));
                chk($sformatf("%s HP%0d mon rd bytes req", tag, p),
                    64'(mon_rd_bytes_req[p]), 64'(exp_beats[p] * 8));
                chk($sformatf("%s HP%0d mon rd req stall", tag, p),
                    64'(mon_rd_req_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon r master stall", tag, p),
                    64'(mon_r_master_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon rd busy", tag, p),
                    64'(mon_rd_busy_cycles[p] >= exp_beats[p]), 64'd1);
                chk($sformatf("%s HP%0d mon wr bytes got", tag, p),
                    64'(mon_wr_bytes_got[p]), 64'd0);
                chk($sformatf("%s HP%0d mon wr bytes req", tag, p),
                    64'(mon_wr_bytes_req[p]), 64'd0);
                chk($sformatf("%s HP%0d mon wr req stall", tag, p),
                    64'(mon_wr_req_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon w master stall", tag, p),
                    64'(mon_w_master_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon b stall", tag, p),
                    64'(mon_b_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d slave rd beats", tag, p),
                    64'(slv_rd_beats[p]), 64'(exp_beats[p]));
                chk($sformatf("%s HP%0d slave wr beats", tag, p),
                    64'(slv_wr_beats[p]), 64'd0);
                chk($sformatf("%s HP%0d slave errors", tag, p),
                    64'(slv_errors[p]), 64'd0);
            end
        end
    endtask


    task automatic check_write_ports(input string tag,
                                     input int e0, input int e1, input int e2, input int e3);
        int exp_beats [0:3];
        int beats, span, bub;
        begin
            exp_beats[0] = e0; exp_beats[1] = e1;
            exp_beats[2] = e2; exp_beats[3] = e3;
            for (int p = 0; p < 4; p++) begin
                beats = p_wr_beats[p];
                span  = (beats == 0) ? 0 : (p_wr_last[p] - p_wr_first[p] + 1);
                bub   = span - beats;
                chk($sformatf("%s HP%0d write beats", tag, p), 64'(beats), 64'(exp_beats[p]));
                chk($sformatf("%s HP%0d write span", tag, p), 64'(span), 64'(beats));
                chk($sformatf("%s HP%0d write bubbles", tag, p), 64'(bub), 64'd0);
                $display("RATE_STREAM_TOP %s HP%0d write beats %0d span %0d bubbles %0d data_bpc 8.000",
                         tag, p, beats, span, bub);
                chk($sformatf("%s HP%0d mon wr bytes got", tag, p),
                    64'(mon_wr_bytes_got[p]), 64'(exp_beats[p] * 8));
                chk($sformatf("%s HP%0d mon wr bytes req", tag, p),
                    64'(mon_wr_bytes_req[p]), 64'(exp_beats[p] * 8));
                chk($sformatf("%s HP%0d mon wr req stall", tag, p),
                    64'(mon_wr_req_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon w master stall", tag, p),
                    64'(mon_w_master_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon b stall", tag, p),
                    64'(mon_b_stall_cycles[p]), 64'd0);
                chk($sformatf("%s HP%0d mon wr busy", tag, p),
                    64'(mon_wr_busy_cycles[p] >= exp_beats[p]), 64'd1);
                chk($sformatf("%s HP%0d mon rd bytes got", tag, p),
                    64'(mon_rd_bytes_got[p]), 64'd0);
                chk($sformatf("%s HP%0d mon rd bytes req", tag, p),
                    64'(mon_rd_bytes_req[p]), 64'd0);
                chk($sformatf("%s HP%0d slave rd beats", tag, p),
                    64'(slv_rd_beats[p]), 64'd0);
                chk($sformatf("%s HP%0d slave wr beats", tag, p),
                    64'(slv_wr_beats[p]), 64'(exp_beats[p]));
                chk($sformatf("%s HP%0d slave errors", tag, p),
                    64'(slv_errors[p]), 64'd0);
            end
        end
    endtask

    task automatic run_rec_writer(input int ch, input int nwords, input logic [31:0] base,
                                  output int stalls);
        int i;
        begin
            stalls = 0;
            if (ch == 0) begin
                @(negedge clk);
                f_base0 = base; f_addr0 = 32'd0; f_data0 = 64'd0;
                force dut.u_engine.u_recwr.start0 = 1'b0;
                force dut.u_engine.u_recwr.base_addr0 = f_base0;
                force dut.u_engine.u_recwr.wr_en0 = 1'b0;
                force dut.u_engine.u_recwr.wr_addr0 = f_addr0;
                force dut.u_engine.u_recwr.wr_data0 = f_data0;
                @(negedge clk);
                force dut.u_engine.u_recwr.start0 = 1'b1;
                @(negedge clk);
                release dut.u_engine.u_recwr.start0;
                for (i = 0; i < nwords; i++) begin
                    f_addr0 = 32'(i);
                    f_data0 = {32'(i) ^ 32'hA5A5_0000, 32'h0C00_0000 | 32'(i[15:0])};
                    force dut.u_engine.u_recwr.wr_en0 = 1'b1;
                    force dut.u_engine.u_recwr.wr_addr0 = f_addr0;
                    force dut.u_engine.u_recwr.wr_data0 = f_data0;
                    @(negedge clk);
                    if (dut.u_engine.u_recwr.wr_stall0) stalls = stalls + 1;
                end
                release dut.u_engine.u_recwr.wr_en0;
                while (dut.u_engine.u_recwr.busy0) @(negedge clk);
            end else begin
                // Channel 1 is tied off inside engine_top_s2. Drive only its write enable
                // (record address and data stay at the tied-off zero values) so the path from
                // rec_wr_dual channel 1 through the engine ports to HP3 is exercised at rate.
                @(negedge clk);
                force dut.u_engine.u_recwr.wr_en1 = 1'b1;
                for (i = 0; i < nwords; i++) begin
                    @(negedge clk);
                    if (dut.u_engine.u_recwr.wr_stall1) stalls = stalls + 1;
                end
                release dut.u_engine.u_recwr.wr_en1;
                while (dut.u_engine.u_recwr.busy1) @(negedge clk);
            end
        end
    endtask

    task automatic run_dma_result_writer(input int nbeats, input logic [31:0] base,
                                         output int sent);
        int i;
        begin
            @(negedge clk);
            f_dma_data = 64'd0; f_dma_last = 1'b0;
            force dut.eng_m_axis_result_tvalid = 1'b0;
            force dut.eng_m_axis_result_tdata = f_dma_data;
            force dut.eng_m_axis_result_tlast = f_dma_last;
            dma_wr(12'h010, base);
            dma_wr(12'h014, 32'(nbeats));
            dma_wr(12'h000, 32'h0000_0002);
            while (!dut.u_dma.res_active_q) @(negedge clk);
            force dut.eng_m_axis_result_tvalid = 1'b1;
            i = 0;
            sent = 0;
            while (i < nbeats) begin
                f_dma_data = {32'(i) ^ 32'h5A5A_0000, 32'hC300_0000 + 32'(i)};
                f_dma_last = (i == (nbeats - 1));
                force dut.eng_m_axis_result_tdata = f_dma_data;
                force dut.eng_m_axis_result_tlast = f_dma_last;
                @(posedge clk);
                if (dut.eng_m_axis_result_tready) begin
                    i = i + 1;
                    sent = sent + 1;
                end
                @(negedge clk);
            end
            f_dma_last = 1'b0;
            force dut.eng_m_axis_result_tvalid = 1'b0;
            force dut.eng_m_axis_result_tlast = f_dma_last;
            while (dut.u_dma.res_active_q) @(negedge clk);
        end
    endtask

    initial begin
        logic [31:0] st;
        int wait_cyc;

        // ---- Phase 1: full engine weight load, three weight readers on HP0/HP1/HP3.
        reset_dut();
        cfg_engine(8'(WEIGHT_TILES_FULL));
        eng_wr(12'h004, 32'h0000_0021); // start + model_en
        for (wait_cyc = 0; wait_cyc < 50000; wait_cyc++) begin
            @(negedge clk);
            if ((dut.u_engine.u_train.u_core.u_wfwd.tiles_done == 32'(WEIGHT_TILES_FULL)) &&
                !dut.u_engine.u_train.u_core.u_wfwd.active_q &&
                !dut.u_engine.u_train.u_core.u_pu.active_q &&
                !dut.u_engine.u_wmerge.active_q) break;
        end
        repeat (10) @(negedge clk);
        chk("weights phase completed", {63'd0, (wait_cyc < 50000)}, 64'd1);
        chk("weights tiles done", 64'(dut.u_engine.u_train.u_core.u_wfwd.tiles_done),
            64'(WEIGHT_TILES_FULL));
        check_ports("weights", WEIGHT_BEATS_FULL, WEIGHT_BEATS_FULL, 0, WEIGHT_BEATS_FULL);

        // ---- Phase 2: record read pair, channel 0 on HP2 and channel 1 on HP3.
        reset_dut();
        cfg_record();
        @(negedge clk);
        rec_start = 1'b1;
        @(negedge clk);
        rec_start = 1'b0;
        for (wait_cyc = 0; wait_cyc < 20000; wait_cyc++) begin
            @(negedge clk);
            if (!rec_busy && (rec_beats == 32'(NREC * NWORD))) break;
        end
        repeat (10) @(negedge clk);
        chk("record phase completed", {63'd0, (wait_cyc < 20000)}, 64'd1);
        chk("record busy clear", {63'd0, rec_busy}, 64'd0);
        chk("record error clear", {63'd0, rec_err}, 64'd0);
        chk("record beats", 64'(rec_beats), 64'(NREC * NWORD));
        check_ports("record", 0, 0, REC_CH_BEATS, REC_CH_BEATS);

        // ---- Phase 3: all four ports together. The weight load uses 4 tiles (24 beats
        // per port), so the merge FIFO absorbs the port sharing and every port stays at
        // one beat per clock. Record pair (4096 beats/channel) and DMA (4096 beats) run full.
        reset_dut();
        cfg_engine(8'(WEIGHT_TILES_MIX));
        cfg_record();
        @(negedge clk);
        rec_start = 1'b1;
        @(negedge clk);
        rec_start = 1'b0;
        dma_wr(12'h008, 32'h0200_0000);
        dma_wr(12'h00C, 32'(DMA_BEATS));
        dma_wr(12'h000, 32'h0000_0001);
        eng_wr(12'h004, 32'h0000_0021); // start + model_en
        for (wait_cyc = 0; wait_cyc < 50000; wait_cyc++) begin
            @(negedge clk);
            if ((p_rd_beats[0] >= EXP_BEATS0) && (p_rd_beats[1] >= EXP_BEATS1) &&
                (p_rd_beats[2] >= EXP_BEATS2) && (p_rd_beats[3] >= EXP_BEATS3) &&
                !rec_busy && !dut.u_dma.act_active_q &&
                (dut.u_engine.u_train.u_core.u_wfwd.tiles_done == 32'(WEIGHT_TILES_MIX)) &&
                !dut.u_engine.u_train.u_core.u_wfwd.active_q &&
                !dut.u_engine.u_train.u_core.u_pu.active_q &&
                !dut.u_engine.u_wmerge.active_q) break;
        end
        repeat (20) @(negedge clk);
        chk("mixed phase completed", {63'd0, (wait_cyc < 50000)}, 64'd1);
        dma_rd(12'h004, st);
        chk("mixed DMA act_done", {63'd0, st[1]}, 64'd1);
        chk("mixed DMA act_err", {63'd0, st[2]}, 64'd0);
        dma_rd(12'h018, st);
        chk("mixed DMA act_recv", 64'(st), 64'(DMA_BEATS));
        chk("mixed rec busy clear", {63'd0, rec_busy}, 64'd0);
        chk("mixed rec error clear", {63'd0, rec_err}, 64'd0);
        chk("mixed rec beats", 64'(rec_beats), 64'(NREC * NWORD));
        chk("mixed weight tiles done", 64'(dut.u_engine.u_train.u_core.u_wfwd.tiles_done),
            64'(WEIGHT_TILES_MIX));
        $display("NOTE stream_top: mixed jobs DMA %0d, weights %0d/port, record pair %0d/port, all4 overlap %0d clocks",
                 DMA_BEATS, WEIGHT_BEATS_MIX, REC_CH_BEATS, all4_cycles);
        chk("mixed all4 overlap clocks >= 16", 64'(all4_cycles >= 16), 64'd1);
        check_ports("mixed", EXP_BEATS0, EXP_BEATS1, EXP_BEATS2, EXP_BEATS3);

        // ---- Phase 4: the three write clients together. The DMA result path writes on HP1,
        // record channel 0 writes on HP2 and record channel 1 writes on HP3. No read traffic
        // runs in this phase, so each port proves the write side at one beat per clock.
        reset_dut();
        begin
            int wst0, wst1, dma_sent;
            logic [31:0] rd_w;
            @(negedge clk);
            fork
                run_dma_result_writer(WR_DMA_BEATS, 32'h0400_0000, dma_sent);
                run_rec_writer(0, WR_REC_BEATS, 32'h0300_0000, wst0);
                run_rec_writer(1, WR_REC_BEATS, 32'h0310_0000, wst1);
            join
            repeat (40) @(negedge clk);
            chk("write phase DMA sent", 64'(dma_sent), 64'(WR_DMA_BEATS));
            chk("write phase DMA res_sent", 64'(dut.u_dma.res_sent_q), 64'(WR_DMA_BEATS));
            chk("write phase DMA done", {63'd0, dut.u_dma.res_done_q}, 64'd1);
            chk("write phase DMA error", {63'd0, dut.u_dma.res_err_q}, 64'd0);
            chk("write phase rec0 stalls", 64'(wst0), 64'd0);
            chk("write phase rec1 stalls", 64'(wst1), 64'd0);
            chk("write phase rec0 words", 64'(dut.u_engine.u_recwr.words0), 64'(WR_REC_BEATS));
            chk("write phase rec1 words", 64'(dut.u_engine.u_recwr.words1), 64'(WR_REC_BEATS));
            chk("write phase rec ovf", {63'd0, dut.u_engine.rec_ovf}, 64'd0);
            chk("write phase rec berr", {63'd0, dut.u_engine.rec_berr}, 64'd0);
            dma_rd(12'h004, rd_w);
            chk("write phase DMA status done bit", {63'd0, rd_w[4]}, 64'd1);
            chk("write phase DMA status err bit", {63'd0, rd_w[5]}, 64'd0);
            check_write_ports("write", 0, WR_DMA_BEATS, WR_REC_BEATS, WR_REC_BEATS);
        end

        if (fails == 0)
            $display(" PASS: stream_top %0d checks, four phases at line rate, zero bubbles on every active port", checks);
        else
            $display("FAIL: stream_top %0d failures of %0d", fails, checks);
        $finish;
    end

    initial begin
        #400000;
        $display("FAIL: stream_top watchdog; rd beats %0d %0d %0d %0d rec_busy %0b dma st %08x",
                 p_rd_beats[0], p_rd_beats[1], p_rd_beats[2], p_rd_beats[3],
                 rec_busy, d_bvalid);
        $finish;
    end
endmodule
