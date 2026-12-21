`timescale 1ns/1ps
// stream_sched.sv
//
// One port scheduler for the four PS HP ports. It maps the engine and DMA AXI4 masters
// to the four physical ports and keeps the shared read channels busy across client handover.
//
// PORT MAP (matches rtl/fwd.bd):
//   HP0 read  : DMA activation read + weight reader 1 (shared through stream_rd_arb2)
//   HP1 read  : weight reader 2
//   HP2 read  : record read channel 0
//   HP3 read  : weight reader 0 + record read channel 1 (shared through stream_rd_arb2)
//   HP0 write : unused (tied idle)
//   HP1 write : DMA result write
//   HP2 write : record write channel 0
//   HP3 write : record write channel 1
//
// AXI4 read and write channels are independent on every HP port. The scheduler therefore
// carries HP2 record write 0 and record read 0 at the same time, and HP3 record write 1
// together with the shared read channel. Every physical port carries a stream_mon counter tap.
module stream_sched #(
    parameter int unsigned AXI_AW = 32,
    parameter int unsigned N_RD   = 6,
    parameter int unsigned N_WR   = 3,
    parameter int unsigned QDEPTH = 16
)(
    input  logic clk,
    input  logic clr,

    // ---- logical read masters
    input  logic [N_RD-1:0][AXI_AW-1:0] c_araddr,
    input  logic [N_RD-1:0][7:0]        c_arlen,
    input  logic [N_RD-1:0][2:0]        c_arsize,
    input  logic [N_RD-1:0][1:0]        c_arburst,
    input  logic [N_RD-1:0]             c_arlock,
    input  logic [N_RD-1:0][3:0]        c_arcache,
    input  logic [N_RD-1:0][2:0]        c_arprot,
    input  logic [N_RD-1:0][3:0]        c_arqos,
    input  logic [N_RD-1:0][3:0]        c_arregion,
    input  logic [N_RD-1:0]             c_arvalid,
    output logic [N_RD-1:0]             c_arready,
    output logic [N_RD-1:0][63:0]       c_rdata,
    output logic [N_RD-1:0][1:0]        c_rresp,
    output logic [N_RD-1:0]             c_rlast,
    output logic [N_RD-1:0]             c_rvalid,
    input  logic [N_RD-1:0]             c_rready,

    // ---- logical write masters
    input  logic [N_WR-1:0][AXI_AW-1:0] c_awaddr,
    input  logic [N_WR-1:0][7:0]        c_awlen,
    input  logic [N_WR-1:0][2:0]        c_awsize,
    input  logic [N_WR-1:0][1:0]        c_awburst,
    input  logic [N_WR-1:0]             c_awlock,
    input  logic [N_WR-1:0][3:0]        c_awcache,
    input  logic [N_WR-1:0][2:0]        c_awprot,
    input  logic [N_WR-1:0][3:0]        c_awqos,
    input  logic [N_WR-1:0][3:0]        c_awregion,
    input  logic [N_WR-1:0]             c_awvalid,
    output logic [N_WR-1:0]             c_awready,
    input  logic [N_WR-1:0][63:0]       c_wdata,
    input  logic [N_WR-1:0][7:0]        c_wstrb,
    input  logic [N_WR-1:0]             c_wlast,
    input  logic [N_WR-1:0]             c_wvalid,
    output logic [N_WR-1:0]             c_wready,
    output logic [N_WR-1:0][1:0]        c_bresp,
    output logic [N_WR-1:0]             c_bvalid,
    input  logic [N_WR-1:0]             c_bready,

    // ---- physical HP ports, read channels
    output logic [3:0][AXI_AW-1:0]      m_araddr,
    output logic [3:0][7:0]             m_arlen,
    output logic [3:0][2:0]             m_arsize,
    output logic [3:0][1:0]             m_arburst,
    output logic [3:0]                  m_arlock,
    output logic [3:0][3:0]             m_arcache,
    output logic [3:0][2:0]             m_arprot,
    output logic [3:0][3:0]             m_arqos,
    output logic [3:0][3:0]             m_arregion,
    output logic [3:0]                  m_arvalid,
    input  logic [3:0]                  m_arready,
    input  logic [3:0][63:0]            m_rdata,
    input  logic [3:0][1:0]             m_rresp,
    input  logic [3:0]                  m_rlast,
    input  logic [3:0]                  m_rvalid,
    output logic [3:0]                  m_rready,

    // ---- physical HP ports, write channels
    output logic [3:0][AXI_AW-1:0]      m_awaddr,
    output logic [3:0][7:0]             m_awlen,
    output logic [3:0][2:0]             m_awsize,
    output logic [3:0][1:0]             m_awburst,
    output logic [3:0]                  m_awlock,
    output logic [3:0][3:0]             m_awcache,
    output logic [3:0][2:0]             m_awprot,
    output logic [3:0][3:0]             m_awqos,
    output logic [3:0][3:0]             m_awregion,
    output logic [3:0]                  m_awvalid,
    input  logic [3:0]                  m_awready,
    output logic [3:0][63:0]            m_wdata,
    output logic [3:0][7:0]             m_wstrb,
    output logic [3:0]                  m_wlast,
    output logic [3:0]                  m_wvalid,
    input  logic [3:0]                  m_wready,
    input  logic [3:0][1:0]             m_bresp,
    input  logic [3:0]                  m_bvalid,
    output logic [3:0]                  m_bready,

    // ---- monitor control and counters
    input  logic [3:0]                  mon_start,
    output logic [3:0][31:0]            mon_rd_bytes_req,
    output logic [3:0][31:0]            mon_rd_bytes_got,
    output logic [3:0][31:0]            mon_wr_bytes_req,
    output logic [3:0][31:0]            mon_wr_bytes_got,
    output logic [3:0][31:0]            mon_rd_busy_cycles,
    output logic [3:0][31:0]            mon_wr_busy_cycles,
    output logic [3:0][31:0]            mon_rd_req_stall_cycles,
    output logic [3:0][31:0]            mon_wr_req_stall_cycles,
    output logic [3:0][31:0]            mon_r_master_stall_cycles,
    output logic [3:0][31:0]            mon_w_master_stall_cycles,
    output logic [3:0][31:0]            mon_b_stall_cycles
);

    localparam int RD_DMA  = 0;
    localparam int RD_W1   = 1;
    localparam int RD_W2   = 2;
    localparam int RD_REC0 = 3;
    localparam int RD_W0   = 4;
    localparam int RD_REC1 = 5;

    localparam int WR_S2MM = 0;
    localparam int WR_REC0 = 1;
    localparam int WR_REC1 = 2;

    // HP0 read: DMA activation read (A) and weight reader 1 (B).
    stream_rd_arb2 #(.AXI_AW(AXI_AW), .QDEPTH(QDEPTH)) u_arb_hp0 (
        .clk(clk), .clr(clr),
        .a_arvalid(c_arvalid[RD_DMA]), .a_arready(c_arready[RD_DMA]),
        .a_araddr(c_araddr[RD_DMA]), .a_arlen(c_arlen[RD_DMA]),
        .a_arsize(c_arsize[RD_DMA]), .a_arburst(c_arburst[RD_DMA]),
        .a_arlock(c_arlock[RD_DMA]), .a_arcache(c_arcache[RD_DMA]),
        .a_arprot(c_arprot[RD_DMA]), .a_arqos(c_arqos[RD_DMA]),
        .a_arregion(c_arregion[RD_DMA]),
        .a_rdata(c_rdata[RD_DMA]), .a_rresp(c_rresp[RD_DMA]),
        .a_rlast(c_rlast[RD_DMA]), .a_rvalid(c_rvalid[RD_DMA]),
        .a_rready(c_rready[RD_DMA]),
        .b_arvalid(c_arvalid[RD_W1]), .b_arready(c_arready[RD_W1]),
        .b_araddr(c_araddr[RD_W1]), .b_arlen(c_arlen[RD_W1]),
        .b_arsize(c_arsize[RD_W1]), .b_arburst(c_arburst[RD_W1]),
        .b_arlock(c_arlock[RD_W1]), .b_arcache(c_arcache[RD_W1]),
        .b_arprot(c_arprot[RD_W1]), .b_arqos(c_arqos[RD_W1]),
        .b_arregion(c_arregion[RD_W1]),
        .b_rdata(c_rdata[RD_W1]), .b_rresp(c_rresp[RD_W1]),
        .b_rlast(c_rlast[RD_W1]), .b_rvalid(c_rvalid[RD_W1]),
        .b_rready(c_rready[RD_W1]),
        .m_axi_araddr(m_araddr[0]), .m_axi_arlen(m_arlen[0]),
        .m_axi_arsize(m_arsize[0]), .m_axi_arburst(m_arburst[0]),
        .m_axi_arlock(m_arlock[0]), .m_axi_arcache(m_arcache[0]),
        .m_axi_arprot(m_arprot[0]), .m_axi_arqos(m_arqos[0]),
        .m_axi_arregion(m_arregion[0]), .m_axi_arvalid(m_arvalid[0]),
        .m_axi_arready(m_arready[0]),
        .m_axi_rdata(m_rdata[0]), .m_axi_rresp(m_rresp[0]),
        .m_axi_rlast(m_rlast[0]), .m_axi_rvalid(m_rvalid[0]),
        .m_axi_rready(m_rready[0])
    );

    // HP1 read: weight reader 2 direct.
    assign m_araddr[1]   = c_araddr[RD_W2];
    assign m_arlen[1]    = c_arlen[RD_W2];
    assign m_arsize[1]   = c_arsize[RD_W2];
    assign m_arburst[1]  = c_arburst[RD_W2];
    assign m_arlock[1]   = c_arlock[RD_W2];
    assign m_arcache[1]  = c_arcache[RD_W2];
    assign m_arprot[1]   = c_arprot[RD_W2];
    assign m_arqos[1]    = c_arqos[RD_W2];
    assign m_arregion[1] = c_arregion[RD_W2];
    assign m_arvalid[1]  = c_arvalid[RD_W2];
    assign c_arready[RD_W2] = m_arready[1];
    assign c_rdata[RD_W2]   = m_rdata[1];
    assign c_rresp[RD_W2]   = m_rresp[1];
    assign c_rlast[RD_W2]   = m_rlast[1];
    assign c_rvalid[RD_W2]  = m_rvalid[1];
    assign m_rready[1]      = c_rready[RD_W2];

    // HP2 read: record read channel 0 direct.
    assign m_araddr[2]   = c_araddr[RD_REC0];
    assign m_arlen[2]    = c_arlen[RD_REC0];
    assign m_arsize[2]   = c_arsize[RD_REC0];
    assign m_arburst[2]  = c_arburst[RD_REC0];
    assign m_arlock[2]   = c_arlock[RD_REC0];
    assign m_arcache[2]  = c_arcache[RD_REC0];
    assign m_arprot[2]   = c_arprot[RD_REC0];
    assign m_arqos[2]    = c_arqos[RD_REC0];
    assign m_arregion[2] = c_arregion[RD_REC0];
    assign m_arvalid[2]  = c_arvalid[RD_REC0];
    assign c_arready[RD_REC0] = m_arready[2];
    assign c_rdata[RD_REC0]   = m_rdata[2];
    assign c_rresp[RD_REC0]   = m_rresp[2];
    assign c_rlast[RD_REC0]   = m_rlast[2];
    assign c_rvalid[RD_REC0]  = m_rvalid[2];
    assign m_rready[2]        = c_rready[RD_REC0];

    // HP3 read: weight reader 0 (A) and record read channel 1 (B).
    stream_rd_arb2 #(.AXI_AW(AXI_AW), .QDEPTH(QDEPTH)) u_arb_hp3 (
        .clk(clk), .clr(clr),
        .a_arvalid(c_arvalid[RD_W0]), .a_arready(c_arready[RD_W0]),
        .a_araddr(c_araddr[RD_W0]), .a_arlen(c_arlen[RD_W0]),
        .a_arsize(c_arsize[RD_W0]), .a_arburst(c_arburst[RD_W0]),
        .a_arlock(c_arlock[RD_W0]), .a_arcache(c_arcache[RD_W0]),
        .a_arprot(c_arprot[RD_W0]), .a_arqos(c_arqos[RD_W0]),
        .a_arregion(c_arregion[RD_W0]),
        .a_rdata(c_rdata[RD_W0]), .a_rresp(c_rresp[RD_W0]),
        .a_rlast(c_rlast[RD_W0]), .a_rvalid(c_rvalid[RD_W0]),
        .a_rready(c_rready[RD_W0]),
        .b_arvalid(c_arvalid[RD_REC1]), .b_arready(c_arready[RD_REC1]),
        .b_araddr(c_araddr[RD_REC1]), .b_arlen(c_arlen[RD_REC1]),
        .b_arsize(c_arsize[RD_REC1]), .b_arburst(c_arburst[RD_REC1]),
        .b_arlock(c_arlock[RD_REC1]), .b_arcache(c_arcache[RD_REC1]),
        .b_arprot(c_arprot[RD_REC1]), .b_arqos(c_arqos[RD_REC1]),
        .b_arregion(c_arregion[RD_REC1]),
        .b_rdata(c_rdata[RD_REC1]), .b_rresp(c_rresp[RD_REC1]),
        .b_rlast(c_rlast[RD_REC1]), .b_rvalid(c_rvalid[RD_REC1]),
        .b_rready(c_rready[RD_REC1]),
        .m_axi_araddr(m_araddr[3]), .m_axi_arlen(m_arlen[3]),
        .m_axi_arsize(m_arsize[3]), .m_axi_arburst(m_arburst[3]),
        .m_axi_arlock(m_arlock[3]), .m_axi_arcache(m_arcache[3]),
        .m_axi_arprot(m_arprot[3]), .m_axi_arqos(m_arqos[3]),
        .m_axi_arregion(m_arregion[3]), .m_axi_arvalid(m_arvalid[3]),
        .m_axi_arready(m_arready[3]),
        .m_axi_rdata(m_rdata[3]), .m_axi_rresp(m_rresp[3]),
        .m_axi_rlast(m_rlast[3]), .m_axi_rvalid(m_rvalid[3]),
        .m_axi_rready(m_rready[3])
    );

    // HP0 write channel is unused. Drive a clean idle channel.
    assign m_awaddr[0]   = '0;
    assign m_awlen[0]    = '0;
    assign m_awsize[0]   = '0;
    assign m_awburst[0]  = '0;
    assign m_awlock[0]   = 1'b0;
    assign m_awcache[0]  = '0;
    assign m_awprot[0]   = '0;
    assign m_awqos[0]    = '0;
    assign m_awregion[0] = '0;
    assign m_awvalid[0]  = 1'b0;
    assign m_wdata[0]    = '0;
    assign m_wstrb[0]    = '0;
    assign m_wlast[0]    = 1'b0;
    assign m_wvalid[0]   = 1'b0;
    assign m_bready[0]   = 1'b0;

    // HP1 write: DMA result write (WR_S2MM -> client 0).
    // HP2 write: record write 0 (WR_REC0 -> client 1).
    // HP3 write: record write 1 (WR_REC1 -> client 2).
    generate
        for (genvar w = 0; w < N_WR; w++) begin : g_wr_direct
            localparam int PORT = w + 1;
            assign m_awaddr[PORT]   = c_awaddr[w];
            assign m_awlen[PORT]    = c_awlen[w];
            assign m_awsize[PORT]   = c_awsize[w];
            assign m_awburst[PORT]  = c_awburst[w];
            assign m_awlock[PORT]   = c_awlock[w];
            assign m_awcache[PORT]  = c_awcache[w];
            assign m_awprot[PORT]   = c_awprot[w];
            assign m_awqos[PORT]    = c_awqos[w];
            assign m_awregion[PORT] = c_awregion[w];
            assign m_awvalid[PORT]  = c_awvalid[w];
            assign c_awready[w]     = m_awready[PORT];
            assign m_wdata[PORT]    = c_wdata[w];
            assign m_wstrb[PORT]    = c_wstrb[w];
            assign m_wlast[PORT]    = c_wlast[w];
            assign m_wvalid[PORT]   = c_wvalid[w];
            assign c_wready[w]      = m_wready[PORT];
            assign c_bresp[w]       = m_bresp[PORT];
            assign c_bvalid[w]      = m_bvalid[PORT];
            assign m_bready[PORT]   = c_bready[w];
        end
    endgenerate

    // One counter tap per physical port.
    generate
        for (genvar p = 0; p < 4; p++) begin : g_mon
            stream_mon #(.AXI_AW(AXI_AW)) u_mon (
                .clk(clk), .clr(clr), .start(mon_start[p]),
                .arvalid(m_arvalid[p]), .arready(m_arready[p]), .arlen(m_arlen[p]),
                .rvalid(m_rvalid[p]), .rready(m_rready[p]), .rlast(m_rlast[p]),
                .awvalid(m_awvalid[p]), .awready(m_awready[p]), .awlen(m_awlen[p]),
                .wvalid(m_wvalid[p]), .wready(m_wready[p]), .wlast(m_wlast[p]),
                .bvalid(m_bvalid[p]), .bready(m_bready[p]),
                .rd_bytes_req(mon_rd_bytes_req[p]),
                .rd_bytes_got(mon_rd_bytes_got[p]),
                .wr_bytes_req(mon_wr_bytes_req[p]),
                .wr_bytes_got(mon_wr_bytes_got[p]),
                .rd_busy_cycles(mon_rd_busy_cycles[p]),
                .wr_busy_cycles(mon_wr_busy_cycles[p]),
                .rd_req_stall_cycles(mon_rd_req_stall_cycles[p]),
                .wr_req_stall_cycles(mon_wr_req_stall_cycles[p]),
                .r_master_stall_cycles(mon_r_master_stall_cycles[p]),
                .w_master_stall_cycles(mon_w_master_stall_cycles[p]),
                .b_stall_cycles(mon_b_stall_cycles[p]),
                .rd_outstanding(),
                .rd_max_outstanding(),
                .wr_outstanding(),
                .wr_max_outstanding()
            );
        end
    endgenerate

endmodule
