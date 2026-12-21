`timescale 1ns/1ps
// tb_stream_sched: all six logical read masters and all three logical write masters run together
// through the four-port scheduler. Checks data routing, full-duplex HP2/HP3 traffic, physical-port
// zero-bubble spans, and the four stream_mon counter taps.

module sched_rd_client #(
    parameter logic [31:0] BASE   = 32'd0,
    parameter int unsigned NBURST = 4,
    parameter int unsigned BEATS  = 32
)(
    input  logic        clk,
    input  logic        clr,
    input  logic        start,
    output logic [31:0] araddr,
    output logic [7:0]  arlen,
    output logic [2:0]  arsize,
    output logic [1:0]  arburst,
    output logic        arlock,
    output logic [3:0]  arcache,
    output logic [2:0]  arprot,
    output logic [3:0]  arqos,
    output logic [3:0]  arregion,
    output logic        arvalid,
    input  logic        arready,
    input  logic [63:0] rdata,
    input  logic [1:0]  rresp,
    input  logic        rlast,
    input  logic        rvalid,
    output logic        rready,
    output logic        done,
    output logic [31:0] checks,
    output logic [31:0] errors
);
    localparam int unsigned TOTAL = NBURST * BEATS;
    logic        started;
    logic [31:0] ar_sent;
    logic [31:0] r_beats;

    function automatic logic [63:0] want(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        want = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    assign arlen    = 8'(BEATS - 1);
    assign arsize   = 3'b011;
    assign arburst  = 2'b01;
    assign arlock   = 1'b0;
    assign arcache  = 4'b0011;
    assign arprot   = 3'b000;
    assign arqos    = 4'b0000;
    assign arregion = 4'b0000;
    assign arvalid  = started && (ar_sent < 32'(NBURST));
    assign araddr   = BASE + (ar_sent * 32'(BEATS * 8));
    assign rready   = 1'b1;

    always @(posedge clk) begin
        if (clr) begin
            started <= 1'b0;
            ar_sent <= 32'd0;
            r_beats <= 32'd0;
            done    <= 1'b0;
            checks  <= 32'd0;
            errors  <= 32'd0;
        end else if (!done) begin
            if (start) started <= 1'b1;
            if (arvalid && arready) ar_sent <= ar_sent + 32'd1;
            if (rvalid && rready) begin
                checks <= checks + 32'd1;
                if (rdata !== want(BASE + (r_beats << 3)))
                    errors <= errors + 32'd1;
                if (rresp !== 2'b00)
                    errors <= errors + 32'd1;
                if (rlast !== ((r_beats % 32'(BEATS)) == 32'(BEATS - 1)))
                    errors <= errors + 32'd1;
                r_beats <= r_beats + 32'd1;
            end
            if ((r_beats == 32'(TOTAL - 1)) && rvalid && rready)
                done <= 1'b1;
        end
    end
endmodule

module sched_wr_client #(
    parameter logic [31:0] BASE   = 32'd0,
    parameter int unsigned NBURST = 4,
    parameter int unsigned BEATS  = 32
)(
    input  logic        clk,
    input  logic        clr,
    input  logic        start,
    output logic [31:0] awaddr,
    output logic [7:0]  awlen,
    output logic [2:0]  awsize,
    output logic [1:0]  awburst,
    output logic        awlock,
    output logic [3:0]  awcache,
    output logic [2:0]  awprot,
    output logic [3:0]  awqos,
    output logic [3:0]  awregion,
    output logic        awvalid,
    input  logic        awready,
    output logic [63:0] wdata,
    output logic [7:0]  wstrb,
    output logic        wlast,
    output logic        wvalid,
    input  logic        wready,
    input  logic [1:0]  bresp,
    input  logic        bvalid,
    output logic        bready,
    output logic        done,
    output logic [31:0] checks,
    output logic [31:0] errors
);
    localparam int unsigned TOTAL = NBURST * BEATS;
    logic        started;
    logic [31:0] aw_sent;
    logic [31:0] w_beats;
    logic [31:0] b_seen;

    function automatic logic [63:0] wword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        wword = {wi ^ 32'h0F0F_1234, wi + 32'h55AA_0001};
    endfunction

    assign awlen    = 8'(BEATS - 1);
    assign awsize   = 3'b011;
    assign awburst  = 2'b01;
    assign awlock   = 1'b0;
    assign awcache  = 4'b0011;
    assign awprot   = 3'b000;
    assign awqos    = 4'b0000;
    assign awregion = 4'b0000;
    assign awvalid  = started && (aw_sent < 32'(NBURST));
    assign awaddr   = BASE + (aw_sent * 32'(BEATS * 8));

    assign wvalid   = started && (aw_sent == 32'(NBURST)) && (w_beats < 32'(TOTAL));
    assign wdata    = wword(BASE + (w_beats << 3));
    assign wstrb    = 8'hFF;
    assign wlast    = wvalid && ((w_beats % 32'(BEATS)) == 32'(BEATS - 1));
    assign bready   = 1'b1;

    always @(posedge clk) begin
        if (clr) begin
            started <= 1'b0;
            aw_sent <= 32'd0;
            w_beats <= 32'd0;
            b_seen  <= 32'd0;
            done    <= 1'b0;
            checks  <= 32'd0;
            errors  <= 32'd0;
        end else if (!done) begin
            if (start) started <= 1'b1;
            if (awvalid && awready) aw_sent <= aw_sent + 32'd1;
            if (wvalid && wready) begin
                w_beats <= w_beats + 32'd1;
                checks  <= checks + 32'd1;
            end
            if (bvalid && bready) begin
                b_seen <= b_seen + 32'd1;
                if (bresp !== 2'b00) errors <= errors + 32'd1;
            end
            if ((b_seen == 32'(NBURST - 1)) && bvalid && bready)
                done <= 1'b1;
        end
    end
endmodule

module sched_port_slave (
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
    input  logic [63:0] wdata,
    input  logic [7:0]  wstrb,
    input  logic        wlast,
    input  logic        wvalid,
    output logic        wready,
    output logic [1:0]  bresp,
    output logic        bvalid,
    input  logic        bready,
    output logic [31:0] wr_beats,
    output logic [31:0] wr_errors
);
    logic [31:0] rq_addr [0:15];
    logic [7:0]  rq_len  [0:15];
    logic [3:0]  rq_head, rq_tail;
    logic [4:0]  rq_count;
    logic [7:0]  r_beat;

    logic [31:0] wq_addr [0:15];
    logic [7:0]  wq_len  [0:15];
    logic [3:0]  wq_head, wq_tail;
    logic [4:0]  wq_count;
    logic [7:0]  w_beat;
    logic        bvalid_q;

    function automatic logic [63:0] rword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        rword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    function automatic logic [63:0] wword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        wword = {wi ^ 32'h0F0F_1234, wi + 32'h55AA_0001};
    endfunction

    wire ar_hs = arvalid && arready;
    wire r_hs  = rvalid && rready;
    wire aw_hs = awvalid && awready;
    wire w_hs  = wvalid && wready;

    assign arready = (rq_count < 5'd16);
    assign rvalid  = (rq_count != 5'd0);
    assign rdata   = rword(rq_addr[rq_head] + (32'(r_beat) << 3));
    assign rresp   = 2'b00;
    assign rlast   = rvalid && (r_beat == rq_len[rq_head]);

    assign awready = (wq_count < 5'd16);
    assign wready  = (wq_count != 5'd0);
    assign bresp   = 2'b00;
    assign bvalid  = bvalid_q;

    always @(posedge clk) begin
        if (clr) begin
            rq_head <= 4'd0; rq_tail <= 4'd0; rq_count <= 5'd0; r_beat <= 8'd0;
            wq_head <= 4'd0; wq_tail <= 4'd0; wq_count <= 5'd0; w_beat <= 8'd0;
            bvalid_q <= 1'b0;
            wr_beats <= 32'd0;
            wr_errors <= 32'd0;
        end else begin
            if (ar_hs) begin
                rq_addr[rq_tail] <= araddr;
                rq_len[rq_tail]  <= arlen;
                rq_tail <= rq_tail + 4'd1;
            end
            if (r_hs) begin
                if (rlast) begin
                    rq_head <= rq_head + 4'd1;
                    r_beat <= 8'd0;
                end else begin
                    r_beat <= r_beat + 8'd1;
                end
            end
            rq_count <= rq_count + (ar_hs ? 5'd1 : 5'd0) - ((r_hs && rlast) ? 5'd1 : 5'd0);

            if (bvalid_q && bready) bvalid_q <= 1'b0;

            if (aw_hs) begin
                wq_addr[wq_tail] <= awaddr;
                wq_len[wq_tail]  <= awlen;
                wq_tail <= wq_tail + 4'd1;
            end
            if (w_hs) begin
                wr_beats <= wr_beats + 32'd1;
                if (wdata !== wword(wq_addr[wq_head] + (32'(w_beat) << 3)))
                    wr_errors <= wr_errors + 32'd1;
                if (wlast !== (w_beat == wq_len[wq_head]))
                    wr_errors <= wr_errors + 32'd1;
                if (wlast) begin
                    wq_head <= wq_head + 4'd1;
                    w_beat <= 8'd0;
                    bvalid_q <= 1'b1;
                end else begin
                    w_beat <= w_beat + 8'd1;
                end
            end
            wq_count <= wq_count + (aw_hs ? 5'd1 : 5'd0) - ((w_hs && wlast) ? 5'd1 : 5'd0);
        end
    end
endmodule

module tb_stream_sched;
    localparam int unsigned N_RD = 6;
    localparam int unsigned N_WR = 3;
    localparam int unsigned NBURST = 4;
    localparam int unsigned BEATS  = 32;
    localparam int unsigned PER_RD = NBURST * BEATS;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [3:0] mon_start = 4'd0;
    int cyc = 0;
    int start_cyc = -1;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (start) start_cyc <= cyc;
    end

    // Logical read masters.
    logic [N_RD-1:0][31:0] c_araddr;
    logic [N_RD-1:0][7:0]  c_arlen;
    logic [N_RD-1:0][2:0]  c_arsize;
    logic [N_RD-1:0][1:0]  c_arburst;
    logic [N_RD-1:0]       c_arlock;
    logic [N_RD-1:0][3:0]  c_arcache;
    logic [N_RD-1:0][2:0]  c_arprot;
    logic [N_RD-1:0][3:0]  c_arqos;
    logic [N_RD-1:0][3:0]  c_arregion;
    logic [N_RD-1:0]       c_arvalid;
    logic [N_RD-1:0]       c_arready;
    logic [N_RD-1:0][63:0] c_rdata;
    logic [N_RD-1:0][1:0]  c_rresp;
    logic [N_RD-1:0]       c_rlast;
    logic [N_RD-1:0]       c_rvalid;
    logic [N_RD-1:0]       c_rready;

    // Logical write masters.
    logic [N_WR-1:0][31:0] c_awaddr;
    logic [N_WR-1:0][7:0]  c_awlen;
    logic [N_WR-1:0][2:0]  c_awsize;
    logic [N_WR-1:0][1:0]  c_awburst;
    logic [N_WR-1:0]       c_awlock;
    logic [N_WR-1:0][3:0]  c_awcache;
    logic [N_WR-1:0][2:0]  c_awprot;
    logic [N_WR-1:0][3:0]  c_awqos;
    logic [N_WR-1:0][3:0]  c_awregion;
    logic [N_WR-1:0]       c_awvalid;
    logic [N_WR-1:0]       c_awready;
    logic [N_WR-1:0][63:0] c_wdata;
    logic [N_WR-1:0][7:0]  c_wstrb;
    logic [N_WR-1:0]       c_wlast;
    logic [N_WR-1:0]       c_wvalid;
    logic [N_WR-1:0]       c_wready;
    logic [N_WR-1:0][1:0]  c_bresp;
    logic [N_WR-1:0]       c_bvalid;
    logic [N_WR-1:0]       c_bready;

    // Physical HP ports.
    logic [3:0][31:0] m_araddr;
    logic [3:0][7:0]  m_arlen;
    logic [3:0][2:0]  m_arsize;
    logic [3:0][1:0]  m_arburst;
    logic [3:0]       m_arlock;
    logic [3:0][3:0]  m_arcache;
    logic [3:0][2:0]  m_arprot;
    logic [3:0][3:0]  m_arqos;
    logic [3:0][3:0]  m_arregion;
    logic [3:0]       m_arvalid;
    logic [3:0]       m_arready;
    logic [3:0][63:0] m_rdata;
    logic [3:0][1:0]  m_rresp;
    logic [3:0]       m_rlast;
    logic [3:0]       m_rvalid;
    logic [3:0]       m_rready;

    logic [3:0][31:0] m_awaddr;
    logic [3:0][7:0]  m_awlen;
    logic [3:0][2:0]  m_awsize;
    logic [3:0][1:0]  m_awburst;
    logic [3:0]       m_awlock;
    logic [3:0][3:0]  m_awcache;
    logic [3:0][2:0]  m_awprot;
    logic [3:0][3:0]  m_awqos;
    logic [3:0][3:0]  m_awregion;
    logic [3:0]       m_awvalid;
    logic [3:0]       m_awready;
    logic [3:0][63:0] m_wdata;
    logic [3:0][7:0]  m_wstrb;
    logic [3:0]       m_wlast;
    logic [3:0]       m_wvalid;
    logic [3:0]       m_wready;
    logic [3:0][1:0]  m_bresp;
    logic [3:0]       m_bvalid;
    logic [3:0]       m_bready;

    logic [3:0][31:0] mon_rd_bytes_req, mon_rd_bytes_got;
    logic [3:0][31:0] mon_wr_bytes_req, mon_wr_bytes_got;
    logic [3:0][31:0] mon_rd_busy_cycles, mon_wr_busy_cycles;
    logic [3:0][31:0] mon_rd_req_stall_cycles, mon_wr_req_stall_cycles;
    logic [3:0][31:0] mon_r_master_stall_cycles, mon_w_master_stall_cycles;
    logic [3:0][31:0] mon_b_stall_cycles;

    stream_sched #(.AXI_AW(32), .N_RD(N_RD), .N_WR(N_WR), .QDEPTH(16)) dut (
        .clk(clk), .clr(clr),
        .c_araddr(c_araddr), .c_arlen(c_arlen), .c_arsize(c_arsize), .c_arburst(c_arburst),
        .c_arlock(c_arlock), .c_arcache(c_arcache), .c_arprot(c_arprot), .c_arqos(c_arqos),
        .c_arregion(c_arregion), .c_arvalid(c_arvalid), .c_arready(c_arready),
        .c_rdata(c_rdata), .c_rresp(c_rresp), .c_rlast(c_rlast), .c_rvalid(c_rvalid),
        .c_rready(c_rready),
        .c_awaddr(c_awaddr), .c_awlen(c_awlen), .c_awsize(c_awsize), .c_awburst(c_awburst),
        .c_awlock(c_awlock), .c_awcache(c_awcache), .c_awprot(c_awprot), .c_awqos(c_awqos),
        .c_awregion(c_awregion), .c_awvalid(c_awvalid), .c_awready(c_awready),
        .c_wdata(c_wdata), .c_wstrb(c_wstrb), .c_wlast(c_wlast), .c_wvalid(c_wvalid),
        .c_wready(c_wready), .c_bresp(c_bresp), .c_bvalid(c_bvalid), .c_bready(c_bready),
        .m_araddr(m_araddr), .m_arlen(m_arlen), .m_arsize(m_arsize), .m_arburst(m_arburst),
        .m_arlock(m_arlock), .m_arcache(m_arcache), .m_arprot(m_arprot), .m_arqos(m_arqos),
        .m_arregion(m_arregion), .m_arvalid(m_arvalid), .m_arready(m_arready),
        .m_rdata(m_rdata), .m_rresp(m_rresp), .m_rlast(m_rlast), .m_rvalid(m_rvalid),
        .m_rready(m_rready),
        .m_awaddr(m_awaddr), .m_awlen(m_awlen), .m_awsize(m_awsize), .m_awburst(m_awburst),
        .m_awlock(m_awlock), .m_awcache(m_awcache), .m_awprot(m_awprot), .m_awqos(m_awqos),
        .m_awregion(m_awregion), .m_awvalid(m_awvalid), .m_awready(m_awready),
        .m_wdata(m_wdata), .m_wstrb(m_wstrb), .m_wlast(m_wlast), .m_wvalid(m_wvalid),
        .m_wready(m_wready), .m_bresp(m_bresp), .m_bvalid(m_bvalid), .m_bready(m_bready),
        .mon_start(mon_start),
        .mon_rd_bytes_req(mon_rd_bytes_req), .mon_rd_bytes_got(mon_rd_bytes_got),
        .mon_wr_bytes_req(mon_wr_bytes_req), .mon_wr_bytes_got(mon_wr_bytes_got),
        .mon_rd_busy_cycles(mon_rd_busy_cycles), .mon_wr_busy_cycles(mon_wr_busy_cycles),
        .mon_rd_req_stall_cycles(mon_rd_req_stall_cycles),
        .mon_wr_req_stall_cycles(mon_wr_req_stall_cycles),
        .mon_r_master_stall_cycles(mon_r_master_stall_cycles),
        .mon_w_master_stall_cycles(mon_w_master_stall_cycles),
        .mon_b_stall_cycles(mon_b_stall_cycles)
    );

    // Six read clients.
    logic        rd_done [0:N_RD-1];
    logic [31:0] rd_checks [0:N_RD-1];
    logic [31:0] rd_errors [0:N_RD-1];

    generate
        for (genvar c = 0; c < N_RD; c++) begin : g_rd
            localparam logic [31:0] BASE = 32'h0100_0000 + (32'(c) * 32'h0001_0000);
            logic [31:0] araddr;
            logic [7:0]  arlen;
            logic [2:0]  arsize;
            logic [1:0]  arburst;
            logic        arlock;
            logic [3:0]  arcache;
            logic [2:0]  arprot;
            logic [3:0]  arqos, arregion;
            logic        arvalid, rready;
            sched_rd_client #(.BASE(BASE), .NBURST(NBURST), .BEATS(BEATS)) u_cli (
                .clk(clk), .clr(clr), .start(start),
                .araddr(araddr), .arlen(arlen), .arsize(arsize), .arburst(arburst),
                .arlock(arlock), .arcache(arcache), .arprot(arprot), .arqos(arqos),
                .arregion(arregion), .arvalid(arvalid), .arready(c_arready[c]),
                .rdata(c_rdata[c]), .rresp(c_rresp[c]), .rlast(c_rlast[c]),
                .rvalid(c_rvalid[c]), .rready(rready),
                .done(rd_done[c]), .checks(rd_checks[c]), .errors(rd_errors[c])
            );
            assign c_araddr[c] = araddr;
            assign c_arlen[c] = arlen;
            assign c_arsize[c] = arsize;
            assign c_arburst[c] = arburst;
            assign c_arlock[c] = arlock;
            assign c_arcache[c] = arcache;
            assign c_arprot[c] = arprot;
            assign c_arqos[c] = arqos;
            assign c_arregion[c] = arregion;
            assign c_arvalid[c] = arvalid;
            assign c_rready[c] = rready;
        end
    endgenerate

    // Three write clients.
    logic        wr_done [0:N_WR-1];
    logic [31:0] wr_checks [0:N_WR-1];
    logic [31:0] wr_errors [0:N_WR-1];

    generate
        for (genvar w = 0; w < N_WR; w++) begin : g_wr
            localparam logic [31:0] BASE = 32'h0800_0000 + (32'(w) * 32'h0001_0000);
            logic [31:0] awaddr;
            logic [7:0]  awlen;
            logic [2:0]  awsize;
            logic [1:0]  awburst;
            logic        awlock;
            logic [3:0]  awcache;
            logic [2:0]  awprot;
            logic [3:0]  awqos, awregion;
            logic        awvalid, wlast, wvalid, bready;
            logic [63:0] wdata;
            logic [7:0]  wstrb;
            sched_wr_client #(.BASE(BASE), .NBURST(NBURST), .BEATS(BEATS)) u_cli (
                .clk(clk), .clr(clr), .start(start),
                .awaddr(awaddr), .awlen(awlen), .awsize(awsize), .awburst(awburst),
                .awlock(awlock), .awcache(awcache), .awprot(awprot), .awqos(awqos),
                .awregion(awregion), .awvalid(awvalid), .awready(c_awready[w]),
                .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid),
                .wready(c_wready[w]), .bresp(c_bresp[w]), .bvalid(c_bvalid[w]),
                .bready(bready), .done(wr_done[w]), .checks(wr_checks[w]), .errors(wr_errors[w])
            );
            assign c_awaddr[w] = awaddr;
            assign c_awlen[w] = awlen;
            assign c_awsize[w] = awsize;
            assign c_awburst[w] = awburst;
            assign c_awlock[w] = awlock;
            assign c_awcache[w] = awcache;
            assign c_awprot[w] = awprot;
            assign c_awqos[w] = awqos;
            assign c_awregion[w] = awregion;
            assign c_awvalid[w] = awvalid;
            assign c_wdata[w] = wdata;
            assign c_wstrb[w] = wstrb;
            assign c_wlast[w] = wlast;
            assign c_wvalid[w] = wvalid;
            assign c_bready[w] = bready;
        end
    endgenerate

    // Four physical port slaves.
    logic [31:0] slv_wr_beats [0:3];
    logic [31:0] slv_wr_errors [0:3];
    generate
        for (genvar p = 0; p < 4; p++) begin : g_slv
            logic arready, rlast, rvalid, awready, wready, bvalid;
            logic [63:0] rdata;
            logic [1:0] rresp, bresp;
            sched_port_slave u_slv (
                .clk(clk), .clr(clr),
                .arready(arready), .arvalid(m_arvalid[p]), .araddr(m_araddr[p]),
                .arlen(m_arlen[p]), .rdata(rdata), .rresp(rresp), .rlast(rlast),
                .rvalid(rvalid), .rready(m_rready[p]),
                .awready(awready), .awvalid(m_awvalid[p]), .awaddr(m_awaddr[p]),
                .awlen(m_awlen[p]), .wdata(m_wdata[p]), .wstrb(m_wstrb[p]),
                .wlast(m_wlast[p]), .wvalid(m_wvalid[p]), .wready(wready),
                .bresp(bresp), .bvalid(bvalid), .bready(m_bready[p]),
                .wr_beats(slv_wr_beats[p]), .wr_errors(slv_wr_errors[p])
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

    // Physical-port beat counters and active spans.
    int p_rd_beats [0:3];
    int p_rd_first [0:3];
    int p_rd_last  [0:3];
    int p_wr_beats [0:3];
    int p_wr_first [0:3];
    int p_wr_last  [0:3];

    always @(posedge clk) begin
        if (clr) begin
            for (int p = 0; p < 4; p++) begin
                p_rd_beats[p] <= 0; p_rd_first[p] <= -1; p_rd_last[p] <= -1;
                p_wr_beats[p] <= 0; p_wr_first[p] <= -1; p_wr_last[p] <= -1;
            end
        end else begin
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

    int fails = 0;
    int checks = 0;
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 30) $display("FAIL: %s got %0d want %0d", what, got, exp);
        end
    endtask

    initial begin
        int span, beats, fill, total, wasted;
        int rd_exp [0:3];
        int wr_exp [0:3];

        rd_exp[0] = 2 * PER_RD;
        rd_exp[1] = PER_RD;
        rd_exp[2] = PER_RD;
        rd_exp[3] = 2 * PER_RD;
        wr_exp[0] = 0;
        wr_exp[1] = PER_RD;
        wr_exp[2] = PER_RD;
        wr_exp[3] = PER_RD;

        clr = 1'b1;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        mon_start = 4'hF;
        @(negedge clk);
        mon_start = 4'h0;

        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        for (int g = 0; g < 5000; g++) begin
            logic all_done;
            all_done = 1'b1;
            for (int c = 0; c < N_RD; c++) all_done &= rd_done[c];
            for (int w = 0; w < N_WR; w++) all_done &= wr_done[w];
            if (all_done) break;
            @(negedge clk);
        end
        repeat (6) @(negedge clk);

        for (int c = 0; c < N_RD; c++) begin
            chk($sformatf("rd client %0d done", c), {63'd0, rd_done[c]}, 64'd1);
            chk($sformatf("rd client %0d checks", c), 64'(rd_checks[c]), 64'(PER_RD));
            chk($sformatf("rd client %0d errors", c), 64'(rd_errors[c]), 64'd0);
        end
        for (int w = 0; w < N_WR; w++) begin
            chk($sformatf("wr client %0d done", w), {63'd0, wr_done[w]}, 64'd1);
            chk($sformatf("wr client %0d checks", w), 64'(wr_checks[w]), 64'(PER_RD));
            chk($sformatf("wr client %0d errors", w), 64'(wr_errors[w]), 64'd0);
        end

        for (int p = 0; p < 4; p++) begin
            chk($sformatf("HP%0d read beats", p), 64'(p_rd_beats[p]), rd_exp[p]);
            chk($sformatf("HP%0d write beats", p), 64'(p_wr_beats[p]), wr_exp[p]);
            chk($sformatf("HP%0d write errors", p), 64'(slv_wr_errors[p]), 64'd0);
            if (rd_exp[p] > 0) begin
                beats = p_rd_beats[p];
                span = p_rd_last[p] - p_rd_first[p] + 1;
                fill = p_rd_first[p] - start_cyc;
                total = p_rd_last[p] - start_cyc + 1;
                wasted = span - beats;
                chk($sformatf("HP%0d read span", p), 64'(span), 64'(beats));
                chk($sformatf("HP%0d read wasted", p), 64'(wasted), 64'd0);
                chk($sformatf("HP%0d read total", p), 64'(total), 64'(fill + beats));
                $display("RATE_SCHED HP%0d read beats %0d data_span %0d bubbles %0d wasted %0d data_bpc 8.000 fill %0d total %0d", p, beats, span, span - beats, wasted, fill, total);
            end
            if (wr_exp[p] > 0) begin
                beats = p_wr_beats[p];
                span = p_wr_last[p] - p_wr_first[p] + 1;
                fill = p_wr_first[p] - start_cyc;
                total = p_wr_last[p] - start_cyc + 1;
                wasted = span - beats;
                chk($sformatf("HP%0d write span", p), 64'(span), 64'(beats));
                chk($sformatf("HP%0d write wasted", p), 64'(wasted), 64'd0);
                chk($sformatf("HP%0d write total", p), 64'(total), 64'(fill + beats));
                $display("RATE_SCHED HP%0d write beats %0d data_span %0d bubbles %0d wasted %0d data_bpc 8.000 fill %0d total %0d", p, beats, span, span - beats, wasted, fill, total);
            end
            chk($sformatf("HP%0d rd_bytes_got", p), 64'(mon_rd_bytes_got[p]), 64'(rd_exp[p] * 8));
            chk($sformatf("HP%0d rd_bytes_req", p), 64'(mon_rd_bytes_req[p]), 64'(rd_exp[p] * 8));
            chk($sformatf("HP%0d wr_bytes_got", p), 64'(mon_wr_bytes_got[p]), 64'(wr_exp[p] * 8));
            chk($sformatf("HP%0d wr_bytes_req", p), 64'(mon_wr_bytes_req[p]), 64'(wr_exp[p] * 8));
            chk($sformatf("HP%0d req_stall_rd", p), 64'(mon_rd_req_stall_cycles[p]), 64'd0);
            chk($sformatf("HP%0d req_stall_wr", p), 64'(mon_wr_req_stall_cycles[p]), 64'd0);
            chk($sformatf("HP%0d r_stall", p), 64'(mon_r_master_stall_cycles[p]), 64'd0);
            chk($sformatf("HP%0d w_stall", p), 64'(mon_w_master_stall_cycles[p]), 64'd0);
            chk($sformatf("HP%0d b_stall", p), 64'(mon_b_stall_cycles[p]), 64'd0);
            if (rd_exp[p] > 0) begin
                chk($sformatf("HP%0d rd_busy", p), {63'd0, (mon_rd_busy_cycles[p] >= rd_exp[p])}, 64'd1);
            end
            if (wr_exp[p] > 0) begin
                chk($sformatf("HP%0d wr_busy", p), {63'd0, (mon_wr_busy_cycles[p] >= wr_exp[p])}, 64'd1);
            end
        end

        if (fails == 0)
            $display(" PASS: stream_sched %0d checks, 6 read + 3 write streams exact", checks);
        else
            $display("FAIL: stream_sched %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
