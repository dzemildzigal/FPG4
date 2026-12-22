`timescale 1ns/1ps
// stream_top.sv
//
// The top-level stream wrapper: one engine_top_s2, one dma_fold_core, one rec_rd_dual, and one
// stream_sched. All logical AXI4 masters reach the four physical HP ports through the scheduler.
// Each HP port carries one stream_mon inside stream_sched; the counters come out on the mon_* ports.
//
// Logical read map:
//   RD_DMA  client 0 : dma_fold_core activation read
//   RD_W1   client 1 : engine weight reader 1
//   RD_W2   client 2 : engine weight reader 2
//   RD_REC0 client 3 : rec_rd_dual channel 0
//   RD_W0   client 4 : engine weight reader 0
//   RD_REC1 client 5 : rec_rd_dual channel 1
// Logical write map:
//   WR_S2MM client 0 : dma_fold_core result write
//   WR_REC0 client 1 : engine record write channel 0
//   WR_REC1 client 2 : engine record write channel 1
//
// The DMA AXI4-Stream ports connect directly to the engine stream input and result output.
// The record read controls and consumer ports stay open for the future command controller.
module stream_top #(
    parameter int unsigned NLAYER   = 3,
    parameter int unsigned NLW      = 2,
    parameter int unsigned PW       = 7,
    parameter int unsigned RAW      = 32,
    parameter int unsigned AW       = 12,
    parameter int unsigned LANES    = 64,
    parameter int unsigned ACC_DEPTH = 0,
    parameter int unsigned AXI_AW   = 32,
    parameter int unsigned QDEPTH   = 16,
    parameter int unsigned NWORD    = 32,
    parameter int unsigned NSLOT    = 4,
    parameter int unsigned MAX_BURST = 64,
    parameter int unsigned MAX_OUT  = 8
)(
    input  logic        clk,
    input  logic        clr,

    // ---- engine AXI4-Lite slave (0x43C00000 window)
    input  logic [11:0] s_axil_awaddr,
    input  logic [2:0]  s_axil_awprot,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [11:0] s_axil_araddr,
    input  logic [2:0]  s_axil_arprot,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready,

    // ---- DMA AXI4-Lite slave (0x40400000 window)
    input  logic [11:0] s_dma_axil_awaddr,
    input  logic [2:0]  s_dma_axil_awprot,
    input  logic        s_dma_axil_awvalid,
    output logic        s_dma_axil_awready,
    input  logic [31:0] s_dma_axil_wdata,
    input  logic [3:0]  s_dma_axil_wstrb,
    input  logic        s_dma_axil_wvalid,
    output logic        s_dma_axil_wready,
    output logic [1:0]  s_dma_axil_bresp,
    output logic        s_dma_axil_bvalid,
    input  logic        s_dma_axil_bready,
    input  logic [11:0] s_dma_axil_araddr,
    input  logic [2:0]  s_dma_axil_arprot,
    input  logic        s_dma_axil_arvalid,
    output logic        s_dma_axil_arready,
    output logic [31:0] s_dma_axil_rdata,
    output logic [1:0]  s_dma_axil_rresp,
    output logic        s_dma_axil_rvalid,
    input  logic        s_dma_axil_rready,

    // ---- record read controller ports (for the future PL job controller)
    input  logic                           rec_start,
    input  logic [AXI_AW-1:0]              rec_base_addr,
    input  logic [AXI_AW-1:0]              rec_stride,
    input  logic [31:0]                    rec_nrec,
    input  logic [$clog2(NWORD)-1:0]       rec_rd_idx0,
    input  logic [$clog2(NWORD)-1:0]       rec_rd_idx1,
    input  logic                           rec_take0,
    input  logic                           rec_take1,
    output logic [63:0]                    rec_data0,
    output logic [63:0]                    rec_data1,
    output logic                           rec_valid0,
    output logic                           rec_valid1,
    output logic                           rec_busy,
    output logic                           rec_done,
    output logic                           rec_err,
    output logic [31:0]                    rec_beats,
    output logic [31:0]                    rec_bursts,

    // ---- engine stream observation
    output logic [31:0] axis_beats,
    output logic        axis_last_seen,

    // ---- monitor control and counters (one tap per HP port)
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
    output logic [3:0][31:0]            mon_b_stall_cycles,

    // ---- physical HP ports, four AXI4-MM masters (read and write channels are independent)
    output logic [3:0][AXI_AW-1:0] m_axi_araddr,
    output logic [3:0][7:0]        m_axi_arlen,
    output logic [3:0][2:0]        m_axi_arsize,
    output logic [3:0][1:0]        m_axi_arburst,
    output logic [3:0]             m_axi_arlock,
    output logic [3:0][3:0]        m_axi_arcache,
    output logic [3:0][2:0]        m_axi_arprot,
    output logic [3:0][3:0]        m_axi_arqos,
    output logic [3:0][3:0]        m_axi_arregion,
    output logic [3:0]             m_axi_arvalid,
    input  logic [3:0]             m_axi_arready,
    input  logic [3:0][63:0]       m_axi_rdata,
    input  logic [3:0][1:0]        m_axi_rresp,
    input  logic [3:0]             m_axi_rlast,
    input  logic [3:0]             m_axi_rvalid,
    output logic [3:0]             m_axi_rready,
    output logic [3:0][AXI_AW-1:0] m_axi_awaddr,
    output logic [3:0][7:0]        m_axi_awlen,
    output logic [3:0][2:0]        m_axi_awsize,
    output logic [3:0][1:0]        m_axi_awburst,
    output logic [3:0]             m_axi_awlock,
    output logic [3:0][3:0]        m_axi_awcache,
    output logic [3:0][2:0]        m_axi_awprot,
    output logic [3:0][3:0]        m_axi_awqos,
    output logic [3:0][3:0]        m_axi_awregion,
    output logic [3:0]             m_axi_awvalid,
    input  logic [3:0]             m_axi_awready,
    output logic [3:0][63:0]       m_axi_wdata,
    output logic [3:0][7:0]        m_axi_wstrb,
    output logic [3:0]             m_axi_wlast,
    output logic [3:0]             m_axi_wvalid,
    input  logic [3:0]             m_axi_wready,
    input  logic [3:0][1:0]        m_axi_bresp,
    input  logic [3:0]             m_axi_bvalid,
    output logic [3:0]             m_axi_bready
);

    // ---- the stream between DMA and engine
    logic [63:0] eng_s_axis_tdata;
    logic        eng_s_axis_tvalid;
    logic        eng_s_axis_tready;
    logic        eng_s_axis_tlast;
    logic [7:0]  eng_s_axis_tkeep;
    logic [63:0] eng_m_axis_result_tdata;
    logic        eng_m_axis_result_tvalid;
    logic        eng_m_axis_result_tready;
    logic        eng_m_axis_result_tlast;

    // dma_mm2s
    logic [AXI_AW-1:0] dma_mm2s_araddr;
    logic [8-1:0] dma_mm2s_arlen;
    logic [3-1:0] dma_mm2s_arsize;
    logic [2-1:0] dma_mm2s_arburst;
    logic  dma_mm2s_arlock;
    logic [4-1:0] dma_mm2s_arcache;
    logic [3-1:0] dma_mm2s_arprot;
    logic [4-1:0] dma_mm2s_arqos;
    logic [4-1:0] dma_mm2s_arregion;
    logic  dma_mm2s_arvalid;
    logic [64-1:0] dma_mm2s_rdata;
    logic [2-1:0] dma_mm2s_rresp;
    logic  dma_mm2s_rlast;
    logic  dma_mm2s_rvalid;
    logic  dma_mm2s_rready;
    // eng_w
    logic [AXI_AW-1:0] eng_w_araddr;
    logic [8-1:0] eng_w_arlen;
    logic [3-1:0] eng_w_arsize;
    logic [2-1:0] eng_w_arburst;
    logic  eng_w_arlock;
    logic [4-1:0] eng_w_arcache;
    logic [3-1:0] eng_w_arprot;
    logic [4-1:0] eng_w_arqos;
    logic [4-1:0] eng_w_arregion;
    logic  eng_w_arvalid;
    logic [64-1:0] eng_w_rdata;
    logic [2-1:0] eng_w_rresp;
    logic  eng_w_rlast;
    logic  eng_w_rvalid;
    logic  eng_w_rready;
    // eng_w1
    logic [AXI_AW-1:0] eng_w1_araddr;
    logic [8-1:0] eng_w1_arlen;
    logic [3-1:0] eng_w1_arsize;
    logic [2-1:0] eng_w1_arburst;
    logic  eng_w1_arlock;
    logic [4-1:0] eng_w1_arcache;
    logic [3-1:0] eng_w1_arprot;
    logic [4-1:0] eng_w1_arqos;
    logic [4-1:0] eng_w1_arregion;
    logic  eng_w1_arvalid;
    logic [64-1:0] eng_w1_rdata;
    logic [2-1:0] eng_w1_rresp;
    logic  eng_w1_rlast;
    logic  eng_w1_rvalid;
    logic  eng_w1_rready;
    // eng_w2
    logic [AXI_AW-1:0] eng_w2_araddr;
    logic [8-1:0] eng_w2_arlen;
    logic [3-1:0] eng_w2_arsize;
    logic [2-1:0] eng_w2_arburst;
    logic  eng_w2_arlock;
    logic [4-1:0] eng_w2_arcache;
    logic [3-1:0] eng_w2_arprot;
    logic [4-1:0] eng_w2_arqos;
    logic [4-1:0] eng_w2_arregion;
    logic  eng_w2_arvalid;
    logic [64-1:0] eng_w2_rdata;
    logic [2-1:0] eng_w2_rresp;
    logic  eng_w2_rlast;
    logic  eng_w2_rvalid;
    logic  eng_w2_rready;
    // rec_m0
    logic [AXI_AW-1:0] rec_m0_araddr;
    logic [8-1:0] rec_m0_arlen;
    logic [3-1:0] rec_m0_arsize;
    logic [2-1:0] rec_m0_arburst;
    logic  rec_m0_arlock;
    logic [4-1:0] rec_m0_arcache;
    logic [3-1:0] rec_m0_arprot;
    logic [4-1:0] rec_m0_arqos;
    logic [4-1:0] rec_m0_arregion;
    logic  rec_m0_arvalid;
    logic [64-1:0] rec_m0_rdata;
    logic [2-1:0] rec_m0_rresp;
    logic  rec_m0_rlast;
    logic  rec_m0_rvalid;
    logic  rec_m0_rready;
    // rec_m1
    logic [AXI_AW-1:0] rec_m1_araddr;
    logic [8-1:0] rec_m1_arlen;
    logic [3-1:0] rec_m1_arsize;
    logic [2-1:0] rec_m1_arburst;
    logic  rec_m1_arlock;
    logic [4-1:0] rec_m1_arcache;
    logic [3-1:0] rec_m1_arprot;
    logic [4-1:0] rec_m1_arqos;
    logic [4-1:0] rec_m1_arregion;
    logic  rec_m1_arvalid;
    logic [64-1:0] rec_m1_rdata;
    logic [2-1:0] rec_m1_rresp;
    logic  rec_m1_rlast;
    logic  rec_m1_rvalid;
    logic  rec_m1_rready;
    // dma_s2mm
    logic [AXI_AW-1:0] dma_s2mm_awaddr;
    logic [8-1:0] dma_s2mm_awlen;
    logic [3-1:0] dma_s2mm_awsize;
    logic [2-1:0] dma_s2mm_awburst;
    logic  dma_s2mm_awlock;
    logic [4-1:0] dma_s2mm_awcache;
    logic [3-1:0] dma_s2mm_awprot;
    logic [4-1:0] dma_s2mm_awqos;
    logic [4-1:0] dma_s2mm_awregion;
    logic  dma_s2mm_awvalid;
    logic [64-1:0] dma_s2mm_wdata;
    logic [8-1:0] dma_s2mm_wstrb;
    logic  dma_s2mm_wlast;
    logic  dma_s2mm_wvalid;
    logic  dma_s2mm_wready;
    logic [2-1:0] dma_s2mm_bresp;
    logic  dma_s2mm_bvalid;
    logic  dma_s2mm_bready;
    // eng_rec
    logic [AXI_AW-1:0] eng_rec_awaddr;
    logic [8-1:0] eng_rec_awlen;
    logic [3-1:0] eng_rec_awsize;
    logic [2-1:0] eng_rec_awburst;
    logic  eng_rec_awlock;
    logic [4-1:0] eng_rec_awcache;
    logic [3-1:0] eng_rec_awprot;
    logic [4-1:0] eng_rec_awqos;
    logic [4-1:0] eng_rec_awregion;
    logic  eng_rec_awvalid;
    logic [64-1:0] eng_rec_wdata;
    logic [8-1:0] eng_rec_wstrb;
    logic  eng_rec_wlast;
    logic  eng_rec_wvalid;
    logic  eng_rec_wready;
    logic [2-1:0] eng_rec_bresp;
    logic  eng_rec_bvalid;
    logic  eng_rec_bready;
    // eng_rec2
    logic [AXI_AW-1:0] eng_rec2_awaddr;
    logic [8-1:0] eng_rec2_awlen;
    logic [3-1:0] eng_rec2_awsize;
    logic [2-1:0] eng_rec2_awburst;
    logic  eng_rec2_awlock;
    logic [4-1:0] eng_rec2_awcache;
    logic [3-1:0] eng_rec2_awprot;
    logic [4-1:0] eng_rec2_awqos;
    logic [4-1:0] eng_rec2_awregion;
    logic  eng_rec2_awvalid;
    logic [64-1:0] eng_rec2_wdata;
    logic [8-1:0] eng_rec2_wstrb;
    logic  eng_rec2_wlast;
    logic  eng_rec2_wvalid;
    logic  eng_rec2_wready;
    logic [2-1:0] eng_rec2_bresp;
    logic  eng_rec2_bvalid;
    logic  eng_rec2_bready;

    // ---- logical read masters: 0 DMA act, 1 W1, 2 W2, 3 REC0, 4 W0, 5 REC1
    logic [5:0][AXI_AW-1:0] c_araddr;
    logic [5:0][7:0]        c_arlen;
    logic [5:0][2:0]        c_arsize;
    logic [5:0][1:0]        c_arburst;
    logic [5:0]             c_arlock;
    logic [5:0][3:0]        c_arcache;
    logic [5:0][2:0]        c_arprot;
    logic [5:0][3:0]        c_arqos;
    logic [5:0][3:0]        c_arregion;
    logic [5:0]             c_arvalid;
    logic [5:0]             c_arready;
    logic [5:0][63:0]       c_rdata;
    logic [5:0][1:0]        c_rresp;
    logic [5:0]             c_rlast;
    logic [5:0]             c_rvalid;
    logic [5:0]             c_rready;
    // ---- logical write masters: 0 DMA result, 1 record0, 2 record1
    logic [2:0][AXI_AW-1:0] c_awaddr;
    logic [2:0][7:0]        c_awlen;
    logic [2:0][2:0]        c_awsize;
    logic [2:0][1:0]        c_awburst;
    logic [2:0]             c_awlock;
    logic [2:0][3:0]        c_awcache;
    logic [2:0][2:0]        c_awprot;
    logic [2:0][3:0]        c_awqos;
    logic [2:0][3:0]        c_awregion;
    logic [2:0]             c_awvalid;
    logic [2:0]             c_awready;
    logic [2:0][63:0]       c_wdata;
    logic [2:0][7:0]        c_wstrb;
    logic [2:0]             c_wlast;
    logic [2:0]             c_wvalid;
    logic [2:0]             c_wready;
    logic [2:0][1:0]        c_bresp;
    logic [2:0]             c_bvalid;
    logic [2:0]             c_bready;

    assign c_araddr[0] = dma_mm2s_araddr;
    assign c_arlen[0] = dma_mm2s_arlen;
    assign c_arsize[0] = dma_mm2s_arsize;
    assign c_arburst[0] = dma_mm2s_arburst;
    assign c_arlock[0] = dma_mm2s_arlock;
    assign c_arcache[0] = dma_mm2s_arcache;
    assign c_arprot[0] = dma_mm2s_arprot;
    assign c_arqos[0] = dma_mm2s_arqos;
    assign c_arregion[0] = dma_mm2s_arregion;
    assign c_arvalid[0] = dma_mm2s_arvalid;
    assign dma_mm2s_arready = c_arready[0];
    assign dma_mm2s_rdata = c_rdata[0];
    assign dma_mm2s_rresp = c_rresp[0];
    assign dma_mm2s_rlast = c_rlast[0];
    assign dma_mm2s_rvalid = c_rvalid[0];
    assign c_rready[0] = dma_mm2s_rready;
    assign c_araddr[1] = eng_w1_araddr;
    assign c_arlen[1] = eng_w1_arlen;
    assign c_arsize[1] = eng_w1_arsize;
    assign c_arburst[1] = eng_w1_arburst;
    assign c_arlock[1] = eng_w1_arlock;
    assign c_arcache[1] = eng_w1_arcache;
    assign c_arprot[1] = eng_w1_arprot;
    assign c_arqos[1] = eng_w1_arqos;
    assign c_arregion[1] = eng_w1_arregion;
    assign c_arvalid[1] = eng_w1_arvalid;
    assign eng_w1_arready = c_arready[1];
    assign eng_w1_rdata = c_rdata[1];
    assign eng_w1_rresp = c_rresp[1];
    assign eng_w1_rlast = c_rlast[1];
    assign eng_w1_rvalid = c_rvalid[1];
    assign c_rready[1] = eng_w1_rready;
    assign c_araddr[2] = eng_w2_araddr;
    assign c_arlen[2] = eng_w2_arlen;
    assign c_arsize[2] = eng_w2_arsize;
    assign c_arburst[2] = eng_w2_arburst;
    assign c_arlock[2] = eng_w2_arlock;
    assign c_arcache[2] = eng_w2_arcache;
    assign c_arprot[2] = eng_w2_arprot;
    assign c_arqos[2] = eng_w2_arqos;
    assign c_arregion[2] = eng_w2_arregion;
    assign c_arvalid[2] = eng_w2_arvalid;
    assign eng_w2_arready = c_arready[2];
    assign eng_w2_rdata = c_rdata[2];
    assign eng_w2_rresp = c_rresp[2];
    assign eng_w2_rlast = c_rlast[2];
    assign eng_w2_rvalid = c_rvalid[2];
    assign c_rready[2] = eng_w2_rready;
    assign c_araddr[3] = rec_m0_araddr;
    assign c_arlen[3] = rec_m0_arlen;
    assign c_arsize[3] = rec_m0_arsize;
    assign c_arburst[3] = rec_m0_arburst;
    assign c_arlock[3] = rec_m0_arlock;
    assign c_arcache[3] = rec_m0_arcache;
    assign c_arprot[3] = rec_m0_arprot;
    assign c_arqos[3] = rec_m0_arqos;
    assign c_arregion[3] = rec_m0_arregion;
    assign c_arvalid[3] = rec_m0_arvalid;
    assign rec_m0_arready = c_arready[3];
    assign rec_m0_rdata = c_rdata[3];
    assign rec_m0_rresp = c_rresp[3];
    assign rec_m0_rlast = c_rlast[3];
    assign rec_m0_rvalid = c_rvalid[3];
    assign c_rready[3] = rec_m0_rready;
    assign c_araddr[4] = eng_w_araddr;
    assign c_arlen[4] = eng_w_arlen;
    assign c_arsize[4] = eng_w_arsize;
    assign c_arburst[4] = eng_w_arburst;
    assign c_arlock[4] = eng_w_arlock;
    assign c_arcache[4] = eng_w_arcache;
    assign c_arprot[4] = eng_w_arprot;
    assign c_arqos[4] = eng_w_arqos;
    assign c_arregion[4] = eng_w_arregion;
    assign c_arvalid[4] = eng_w_arvalid;
    assign eng_w_arready = c_arready[4];
    assign eng_w_rdata = c_rdata[4];
    assign eng_w_rresp = c_rresp[4];
    assign eng_w_rlast = c_rlast[4];
    assign eng_w_rvalid = c_rvalid[4];
    assign c_rready[4] = eng_w_rready;
    assign c_araddr[5] = rec_m1_araddr;
    assign c_arlen[5] = rec_m1_arlen;
    assign c_arsize[5] = rec_m1_arsize;
    assign c_arburst[5] = rec_m1_arburst;
    assign c_arlock[5] = rec_m1_arlock;
    assign c_arcache[5] = rec_m1_arcache;
    assign c_arprot[5] = rec_m1_arprot;
    assign c_arqos[5] = rec_m1_arqos;
    assign c_arregion[5] = rec_m1_arregion;
    assign c_arvalid[5] = rec_m1_arvalid;
    assign rec_m1_arready = c_arready[5];
    assign rec_m1_rdata = c_rdata[5];
    assign rec_m1_rresp = c_rresp[5];
    assign rec_m1_rlast = c_rlast[5];
    assign rec_m1_rvalid = c_rvalid[5];
    assign c_rready[5] = rec_m1_rready;
    assign c_awaddr[0] = dma_s2mm_awaddr;
    assign c_awlen[0] = dma_s2mm_awlen;
    assign c_awsize[0] = dma_s2mm_awsize;
    assign c_awburst[0] = dma_s2mm_awburst;
    assign c_awlock[0] = dma_s2mm_awlock;
    assign c_awcache[0] = dma_s2mm_awcache;
    assign c_awprot[0] = dma_s2mm_awprot;
    assign c_awqos[0] = dma_s2mm_awqos;
    assign c_awregion[0] = dma_s2mm_awregion;
    assign c_awvalid[0] = dma_s2mm_awvalid;
    assign dma_s2mm_awready = c_awready[0];
    assign c_wdata[0] = dma_s2mm_wdata;
    assign c_wstrb[0] = dma_s2mm_wstrb;
    assign c_wlast[0] = dma_s2mm_wlast;
    assign c_wvalid[0] = dma_s2mm_wvalid;
    assign dma_s2mm_wready = c_wready[0];
    assign dma_s2mm_bresp = c_bresp[0];
    assign dma_s2mm_bvalid = c_bvalid[0];
    assign c_bready[0] = dma_s2mm_bready;
    assign c_awaddr[1] = eng_rec_awaddr;
    assign c_awlen[1] = eng_rec_awlen;
    assign c_awsize[1] = eng_rec_awsize;
    assign c_awburst[1] = eng_rec_awburst;
    assign c_awlock[1] = eng_rec_awlock;
    assign c_awcache[1] = eng_rec_awcache;
    assign c_awprot[1] = eng_rec_awprot;
    assign c_awqos[1] = eng_rec_awqos;
    assign c_awregion[1] = eng_rec_awregion;
    assign c_awvalid[1] = eng_rec_awvalid;
    assign eng_rec_awready = c_awready[1];
    assign c_wdata[1] = eng_rec_wdata;
    assign c_wstrb[1] = eng_rec_wstrb;
    assign c_wlast[1] = eng_rec_wlast;
    assign c_wvalid[1] = eng_rec_wvalid;
    assign eng_rec_wready = c_wready[1];
    assign eng_rec_bresp = c_bresp[1];
    assign eng_rec_bvalid = c_bvalid[1];
    assign c_bready[1] = eng_rec_bready;
    assign c_awaddr[2] = eng_rec2_awaddr;
    assign c_awlen[2] = eng_rec2_awlen;
    assign c_awsize[2] = eng_rec2_awsize;
    assign c_awburst[2] = eng_rec2_awburst;
    assign c_awlock[2] = eng_rec2_awlock;
    assign c_awcache[2] = eng_rec2_awcache;
    assign c_awprot[2] = eng_rec2_awprot;
    assign c_awqos[2] = eng_rec2_awqos;
    assign c_awregion[2] = eng_rec2_awregion;
    assign c_awvalid[2] = eng_rec2_awvalid;
    assign eng_rec2_awready = c_awready[2];
    assign c_wdata[2] = eng_rec2_wdata;
    assign c_wstrb[2] = eng_rec2_wstrb;
    assign c_wlast[2] = eng_rec2_wlast;
    assign c_wvalid[2] = eng_rec2_wvalid;
    assign eng_rec2_wready = c_wready[2];
    assign eng_rec2_bresp = c_bresp[2];
    assign eng_rec2_bvalid = c_bvalid[2];
    assign c_bready[2] = eng_rec2_bready;

    engine_top_s2 #(
        .NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW), .AW(AW), .LANES(LANES), .ACC_DEPTH(ACC_DEPTH)
    ) u_engine (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(s_axil_awaddr),
        .s_axil_awprot(s_axil_awprot),
        .s_axil_awvalid(s_axil_awvalid),
        .s_axil_awready(s_axil_awready),
        .s_axil_wdata(s_axil_wdata),
        .s_axil_wstrb(s_axil_wstrb),
        .s_axil_wvalid(s_axil_wvalid),
        .s_axil_wready(s_axil_wready),
        .s_axil_bresp(s_axil_bresp),
        .s_axil_bvalid(s_axil_bvalid),
        .s_axil_bready(s_axil_bready),
        .s_axil_araddr(s_axil_araddr),
        .s_axil_arprot(s_axil_arprot),
        .s_axil_arvalid(s_axil_arvalid),
        .s_axil_arready(s_axil_arready),
        .s_axil_rdata(s_axil_rdata),
        .s_axil_rresp(s_axil_rresp),
        .s_axil_rvalid(s_axil_rvalid),
        .s_axil_rready(s_axil_rready),
        .s_axis_tdata(eng_s_axis_tdata),
        .s_axis_tvalid(eng_s_axis_tvalid),
        .s_axis_tready(eng_s_axis_tready),
        .s_axis_tlast(eng_s_axis_tlast),
        .s_axis_tkeep(eng_s_axis_tkeep),
        .axis_beats(axis_beats),
        .axis_last_seen(axis_last_seen),
        .m_axis_result_tdata(eng_m_axis_result_tdata),
        .m_axis_result_tvalid(eng_m_axis_result_tvalid),
        .m_axis_result_tready(eng_m_axis_result_tready),
        .m_axis_result_tlast(eng_m_axis_result_tlast),
        .m_axi_rec_awaddr(eng_rec_awaddr),
        .m_axi_rec_awlen(eng_rec_awlen),
        .m_axi_rec_awsize(eng_rec_awsize),
        .m_axi_rec_awburst(eng_rec_awburst),
        .m_axi_rec_awlock(eng_rec_awlock),
        .m_axi_rec_awcache(eng_rec_awcache),
        .m_axi_rec_awprot(eng_rec_awprot),
        .m_axi_rec_awqos(eng_rec_awqos),
        .m_axi_rec_awregion(eng_rec_awregion),
        .m_axi_rec_awvalid(eng_rec_awvalid),
        .m_axi_rec_awready(eng_rec_awready),
        .m_axi_rec_wdata(eng_rec_wdata),
        .m_axi_rec_wstrb(eng_rec_wstrb),
        .m_axi_rec_wlast(eng_rec_wlast),
        .m_axi_rec_wvalid(eng_rec_wvalid),
        .m_axi_rec_wready(eng_rec_wready),
        .m_axi_rec_bresp(eng_rec_bresp),
        .m_axi_rec_bvalid(eng_rec_bvalid),
        .m_axi_rec_bready(eng_rec_bready),
        .m_axi_rec2_awaddr(eng_rec2_awaddr),
        .m_axi_rec2_awlen(eng_rec2_awlen),
        .m_axi_rec2_awsize(eng_rec2_awsize),
        .m_axi_rec2_awburst(eng_rec2_awburst),
        .m_axi_rec2_awlock(eng_rec2_awlock),
        .m_axi_rec2_awcache(eng_rec2_awcache),
        .m_axi_rec2_awprot(eng_rec2_awprot),
        .m_axi_rec2_awqos(eng_rec2_awqos),
        .m_axi_rec2_awregion(eng_rec2_awregion),
        .m_axi_rec2_awvalid(eng_rec2_awvalid),
        .m_axi_rec2_awready(eng_rec2_awready),
        .m_axi_rec2_wdata(eng_rec2_wdata),
        .m_axi_rec2_wstrb(eng_rec2_wstrb),
        .m_axi_rec2_wlast(eng_rec2_wlast),
        .m_axi_rec2_wvalid(eng_rec2_wvalid),
        .m_axi_rec2_wready(eng_rec2_wready),
        .m_axi_rec2_bresp(eng_rec2_bresp),
        .m_axi_rec2_bvalid(eng_rec2_bvalid),
        .m_axi_rec2_bready(eng_rec2_bready),
        .m_axi_w_araddr(eng_w_araddr),
        .m_axi_w_arlen(eng_w_arlen),
        .m_axi_w_arsize(eng_w_arsize),
        .m_axi_w_arburst(eng_w_arburst),
        .m_axi_w_arlock(eng_w_arlock),
        .m_axi_w_arcache(eng_w_arcache),
        .m_axi_w_arprot(eng_w_arprot),
        .m_axi_w_arqos(eng_w_arqos),
        .m_axi_w_arregion(eng_w_arregion),
        .m_axi_w_arvalid(eng_w_arvalid),
        .m_axi_w_arready(eng_w_arready),
        .m_axi_w_rdata(eng_w_rdata),
        .m_axi_w_rresp(eng_w_rresp),
        .m_axi_w_rlast(eng_w_rlast),
        .m_axi_w_rvalid(eng_w_rvalid),
        .m_axi_w_rready(eng_w_rready),
        .m_axi_w1_araddr(eng_w1_araddr),
        .m_axi_w1_arlen(eng_w1_arlen),
        .m_axi_w1_arsize(eng_w1_arsize),
        .m_axi_w1_arburst(eng_w1_arburst),
        .m_axi_w1_arlock(eng_w1_arlock),
        .m_axi_w1_arcache(eng_w1_arcache),
        .m_axi_w1_arprot(eng_w1_arprot),
        .m_axi_w1_arqos(eng_w1_arqos),
        .m_axi_w1_arregion(eng_w1_arregion),
        .m_axi_w1_arvalid(eng_w1_arvalid),
        .m_axi_w1_arready(eng_w1_arready),
        .m_axi_w1_rdata(eng_w1_rdata),
        .m_axi_w1_rresp(eng_w1_rresp),
        .m_axi_w1_rlast(eng_w1_rlast),
        .m_axi_w1_rvalid(eng_w1_rvalid),
        .m_axi_w1_rready(eng_w1_rready),
        .m_axi_w2_araddr(eng_w2_araddr),
        .m_axi_w2_arlen(eng_w2_arlen),
        .m_axi_w2_arsize(eng_w2_arsize),
        .m_axi_w2_arburst(eng_w2_arburst),
        .m_axi_w2_arlock(eng_w2_arlock),
        .m_axi_w2_arcache(eng_w2_arcache),
        .m_axi_w2_arprot(eng_w2_arprot),
        .m_axi_w2_arqos(eng_w2_arqos),
        .m_axi_w2_arregion(eng_w2_arregion),
        .m_axi_w2_arvalid(eng_w2_arvalid),
        .m_axi_w2_arready(eng_w2_arready),
        .m_axi_w2_rdata(eng_w2_rdata),
        .m_axi_w2_rresp(eng_w2_rresp),
        .m_axi_w2_rlast(eng_w2_rlast),
        .m_axi_w2_rvalid(eng_w2_rvalid),
        .m_axi_w2_rready(eng_w2_rready)
    );

    // ---- DMA fold-in core: activation read on HP0, result write on HP1
    dma_fold_core u_dma (
        .clk(clk), .rst_n(~clr),
        .s_axi_lite_awaddr(s_dma_axil_awaddr),
        .s_axi_lite_awprot(s_dma_axil_awprot),
        .s_axi_lite_awvalid(s_dma_axil_awvalid),
        .s_axi_lite_awready(s_dma_axil_awready),
        .s_axi_lite_wdata(s_dma_axil_wdata),
        .s_axi_lite_wstrb(s_dma_axil_wstrb),
        .s_axi_lite_wvalid(s_dma_axil_wvalid),
        .s_axi_lite_wready(s_dma_axil_wready),
        .s_axi_lite_bresp(s_dma_axil_bresp),
        .s_axi_lite_bvalid(s_dma_axil_bvalid),
        .s_axi_lite_bready(s_dma_axil_bready),
        .s_axi_lite_araddr(s_dma_axil_araddr),
        .s_axi_lite_arprot(s_dma_axil_arprot),
        .s_axi_lite_arvalid(s_dma_axil_arvalid),
        .s_axi_lite_arready(s_dma_axil_arready),
        .s_axi_lite_rdata(s_dma_axil_rdata),
        .s_axi_lite_rresp(s_dma_axil_rresp),
        .s_axi_lite_rvalid(s_dma_axil_rvalid),
        .s_axi_lite_rready(s_dma_axil_rready),
        .m_axi_mm2s_araddr(dma_mm2s_araddr),
        .m_axi_mm2s_arlen(dma_mm2s_arlen),
        .m_axi_mm2s_arsize(dma_mm2s_arsize),
        .m_axi_mm2s_arburst(dma_mm2s_arburst),
        .m_axi_mm2s_arlock(dma_mm2s_arlock),
        .m_axi_mm2s_arcache(dma_mm2s_arcache),
        .m_axi_mm2s_arprot(dma_mm2s_arprot),
        .m_axi_mm2s_arqos(dma_mm2s_arqos),
        .m_axi_mm2s_arregion(dma_mm2s_arregion),
        .m_axi_mm2s_arvalid(dma_mm2s_arvalid),
        .m_axi_mm2s_arready(dma_mm2s_arready),
        .m_axi_mm2s_rdata(dma_mm2s_rdata),
        .m_axi_mm2s_rresp(dma_mm2s_rresp),
        .m_axi_mm2s_rlast(dma_mm2s_rlast),
        .m_axi_mm2s_rvalid(dma_mm2s_rvalid),
        .m_axi_mm2s_rready(dma_mm2s_rready),
        .m_axi_s2mm_awaddr(dma_s2mm_awaddr),
        .m_axi_s2mm_awlen(dma_s2mm_awlen),
        .m_axi_s2mm_awsize(dma_s2mm_awsize),
        .m_axi_s2mm_awburst(dma_s2mm_awburst),
        .m_axi_s2mm_awlock(dma_s2mm_awlock),
        .m_axi_s2mm_awcache(dma_s2mm_awcache),
        .m_axi_s2mm_awprot(dma_s2mm_awprot),
        .m_axi_s2mm_awqos(dma_s2mm_awqos),
        .m_axi_s2mm_awregion(dma_s2mm_awregion),
        .m_axi_s2mm_awvalid(dma_s2mm_awvalid),
        .m_axi_s2mm_awready(dma_s2mm_awready),
        .m_axi_s2mm_wdata(dma_s2mm_wdata),
        .m_axi_s2mm_wstrb(dma_s2mm_wstrb),
        .m_axi_s2mm_wlast(dma_s2mm_wlast),
        .m_axi_s2mm_wvalid(dma_s2mm_wvalid),
        .m_axi_s2mm_wready(dma_s2mm_wready),
        .m_axi_s2mm_bresp(dma_s2mm_bresp),
        .m_axi_s2mm_bvalid(dma_s2mm_bvalid),
        .m_axi_s2mm_bready(dma_s2mm_bready),
        // AXI4-Stream between DMA and engine
        .m_axis_mm2s_tdata(eng_s_axis_tdata),
        .m_axis_mm2s_tvalid(eng_s_axis_tvalid),
        .m_axis_mm2s_tready(eng_s_axis_tready),
        .m_axis_mm2s_tlast(eng_s_axis_tlast),
        .m_axis_mm2s_tkeep(eng_s_axis_tkeep),
        .s_axis_s2mm_tdata(eng_m_axis_result_tdata),
        .s_axis_s2mm_tvalid(eng_m_axis_result_tvalid),
        .s_axis_s2mm_tready(eng_m_axis_result_tready),
        .s_axis_s2mm_tlast(eng_m_axis_result_tlast)
    );

    // ---- record read pair: channel0 on HP2, channel1 on HP3
    rec_rd_dual #(.NWORD(NWORD), .AXI_AW(AXI_AW), .NSLOT(NSLOT), .MAX_BURST(MAX_BURST), .MAX_OUT(MAX_OUT)) u_rec_rd (
        .clk(clk), .clr(clr),
        .start(rec_start), .base_addr(rec_base_addr), .stride(rec_stride), .nrec(rec_nrec),
        .rd_idx0(rec_rd_idx0), .rd_data0(rec_data0), .rec_valid0(rec_valid0), .take0(rec_take0),
        .rd_idx1(rec_rd_idx1), .rd_data1(rec_data1), .rec_valid1(rec_valid1), .take1(rec_take1),
        .busy(rec_busy), .done(rec_done), .err(rec_err), .beats(rec_beats), .bursts(rec_bursts),
        .m_axi0_araddr(rec_m0_araddr),
        .m_axi0_arlen(rec_m0_arlen),
        .m_axi0_arsize(rec_m0_arsize),
        .m_axi0_arburst(rec_m0_arburst),
        .m_axi0_arlock(rec_m0_arlock),
        .m_axi0_arcache(rec_m0_arcache),
        .m_axi0_arprot(rec_m0_arprot),
        .m_axi0_arqos(rec_m0_arqos),
        .m_axi0_arregion(rec_m0_arregion),
        .m_axi0_arvalid(rec_m0_arvalid),
        .m_axi0_arready(rec_m0_arready),
        .m_axi0_rdata(rec_m0_rdata),
        .m_axi0_rresp(rec_m0_rresp),
        .m_axi0_rlast(rec_m0_rlast),
        .m_axi0_rvalid(rec_m0_rvalid),
        .m_axi0_rready(rec_m0_rready),
        .m_axi1_araddr(rec_m1_araddr),
        .m_axi1_arlen(rec_m1_arlen),
        .m_axi1_arsize(rec_m1_arsize),
        .m_axi1_arburst(rec_m1_arburst),
        .m_axi1_arlock(rec_m1_arlock),
        .m_axi1_arcache(rec_m1_arcache),
        .m_axi1_arprot(rec_m1_arprot),
        .m_axi1_arqos(rec_m1_arqos),
        .m_axi1_arregion(rec_m1_arregion),
        .m_axi1_arvalid(rec_m1_arvalid),
        .m_axi1_arready(rec_m1_arready),
        .m_axi1_rdata(rec_m1_rdata),
        .m_axi1_rresp(rec_m1_rresp),
        .m_axi1_rlast(rec_m1_rlast),
        .m_axi1_rvalid(rec_m1_rvalid),
        .m_axi1_rready(rec_m1_rready)
    );

    // ---- four HP ports, one stream_mon per port
    stream_sched #(.AXI_AW(AXI_AW), .N_RD(6), .N_WR(3), .QDEPTH(QDEPTH)) u_sched (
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
        .m_araddr(m_axi_araddr), .m_arlen(m_axi_arlen), .m_arsize(m_axi_arsize), .m_arburst(m_axi_arburst),
        .m_arlock(m_axi_arlock), .m_arcache(m_axi_arcache), .m_arprot(m_axi_arprot), .m_arqos(m_axi_arqos),
        .m_arregion(m_axi_arregion), .m_arvalid(m_axi_arvalid), .m_arready(m_axi_arready),
        .m_rdata(m_axi_rdata), .m_rresp(m_axi_rresp), .m_rlast(m_axi_rlast), .m_rvalid(m_axi_rvalid),
        .m_rready(m_axi_rready),
        .m_awaddr(m_axi_awaddr), .m_awlen(m_axi_awlen), .m_awsize(m_axi_awsize), .m_awburst(m_axi_awburst),
        .m_awlock(m_axi_awlock), .m_awcache(m_axi_awcache), .m_awprot(m_axi_awprot), .m_awqos(m_axi_awqos),
        .m_awregion(m_axi_awregion), .m_awvalid(m_axi_awvalid), .m_awready(m_axi_awready),
        .m_wdata(m_axi_wdata), .m_wstrb(m_axi_wstrb), .m_wlast(m_axi_wlast), .m_wvalid(m_axi_wvalid),
        .m_wready(m_axi_wready), .m_bresp(m_axi_bresp), .m_bvalid(m_axi_bvalid), .m_bready(m_axi_bready),
        .mon_start(mon_start),
        .mon_rd_bytes_req(mon_rd_bytes_req), .mon_rd_bytes_got(mon_rd_bytes_got),
        .mon_wr_bytes_req(mon_wr_bytes_req), .mon_wr_bytes_got(mon_wr_bytes_got),
        .mon_rd_busy_cycles(mon_rd_busy_cycles), .mon_wr_busy_cycles(mon_wr_busy_cycles),
        .mon_rd_req_stall_cycles(mon_rd_req_stall_cycles), .mon_wr_req_stall_cycles(mon_wr_req_stall_cycles),
        .mon_r_master_stall_cycles(mon_r_master_stall_cycles), .mon_w_master_stall_cycles(mon_w_master_stall_cycles),
        .mon_b_stall_cycles(mon_b_stall_cycles)
    );

endmodule
