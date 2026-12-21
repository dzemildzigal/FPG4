`timescale 1ns/1ps
// rec_wr_dual: two independent 64-bit AXI4 record write masters.
//
// The two physical HP write ports give the training path two words per clock of write capacity.
// Channel 0 writes the backward gradient records. Channel 1 writes the optimizer state records
// (or any other record stream). Each channel owns its own base address, its own four record buffers,
// and its own AXI master. A channel accepts one 64-bit word each clock from its own producer.
//
// With both channels active, aggregate write capacity is 16 bytes per clock: two words per clock.
// The status counters report each channel separately and summed.

module rec_wr_dual #(
    parameter int unsigned AW     = 32,
    parameter int unsigned NWORD  = 12,
    parameter int unsigned AXI_AW = 32
)(
    input  logic               clk,
    input  logic               clr,

    // channel 0 producer
    input  logic               start0,
    input  logic [AXI_AW-1:0]  base_addr0,
    input  logic               wr_en0,
    input  logic [AW-1:0]      wr_addr0,
    input  logic [63:0]        wr_data0,

    // channel 1 producer
    input  logic               start1,
    input  logic [AXI_AW-1:0]  base_addr1,
    input  logic               wr_en1,
    input  logic [AW-1:0]      wr_addr1,
    input  logic [63:0]        wr_data1,

    // master 0 (existing HP2 port)
    output logic [AXI_AW-1:0]  m_axi_awaddr0,
    output logic [7:0]         m_axi_awlen0,
    output logic [2:0]         m_axi_awsize0,
    output logic [1:0]         m_axi_awburst0,
    output logic               m_axi_awlock0,
    output logic [3:0]         m_axi_awcache0,
    output logic [2:0]         m_axi_awprot0,
    output logic [3:0]         m_axi_awqos0,
    output logic [3:0]         m_axi_awregion0,
    output logic               m_axi_awvalid0,
    input  logic               m_axi_awready0,
    output logic [63:0]        m_axi_wdata0,
    output logic [7:0]         m_axi_wstrb0,
    output logic               m_axi_wlast0,
    output logic               m_axi_wvalid0,
    input  logic               m_axi_wready0,
    input  logic [1:0]         m_axi_bresp0,
    input  logic               m_axi_bvalid0,
    output logic               m_axi_bready0,

    // master 1 (second HP write port)
    output logic [AXI_AW-1:0]  m_axi_awaddr1,
    output logic [7:0]         m_axi_awlen1,
    output logic [2:0]         m_axi_awsize1,
    output logic [1:0]         m_axi_awburst1,
    output logic               m_axi_awlock1,
    output logic [3:0]         m_axi_awcache1,
    output logic [2:0]         m_axi_awprot1,
    output logic [3:0]         m_axi_awqos1,
    output logic [3:0]         m_axi_awregion1,
    output logic               m_axi_awvalid1,
    input  logic               m_axi_awready1,
    output logic [63:0]        m_axi_wdata1,
    output logic [7:0]         m_axi_wstrb1,
    output logic               m_axi_wlast1,
    output logic               m_axi_wvalid1,
    input  logic               m_axi_wready1,
    input  logic [1:0]         m_axi_bresp1,
    input  logic               m_axi_bvalid1,
    output logic               m_axi_bready1,

    // per-channel status and aggregate status
    output logic               busy0,
    output logic               busy1,
    output logic               wr_stall0,
    output logic               wr_stall1,
    output logic [31:0]        words0,
    output logic [31:0]        words1,
    output logic [31:0]        bursts0,
    output logic [31:0]        bursts1,
    output logic               ovf0,
    output logic               ovf1,
    output logic               berr0,
    output logic               berr1,
    output logic               busy,
    output logic [31:0]        words,
    output logic [31:0]        bursts,
    output logic               ovf,
    output logic               berr
);

    rec_axi_wr #(.AW(AW), .NWORD(NWORD), .AXI_AW(AXI_AW)) u_rec0 (
        .clk(clk), .clr(clr), .start(start0), .base_addr(base_addr0),
        .wr_en(wr_en0), .wr_addr(wr_addr0), .wr_data(wr_data0),
        .m_axi_awaddr(m_axi_awaddr0), .m_axi_awlen(m_axi_awlen0), .m_axi_awsize(m_axi_awsize0),
        .m_axi_awburst(m_axi_awburst0), .m_axi_awlock(m_axi_awlock0), .m_axi_awcache(m_axi_awcache0),
        .m_axi_awprot(m_axi_awprot0), .m_axi_awqos(m_axi_awqos0), .m_axi_awregion(m_axi_awregion0),
        .m_axi_awvalid(m_axi_awvalid0), .m_axi_awready(m_axi_awready0),
        .m_axi_wdata(m_axi_wdata0), .m_axi_wstrb(m_axi_wstrb0), .m_axi_wlast(m_axi_wlast0),
        .m_axi_wvalid(m_axi_wvalid0), .m_axi_wready(m_axi_wready0),
        .m_axi_bresp(m_axi_bresp0), .m_axi_bvalid(m_axi_bvalid0), .m_axi_bready(m_axi_bready0),
        .busy(busy0), .wr_stall(wr_stall0), .words(words0), .bursts(bursts0), .ovf(ovf0), .berr(berr0));

    rec_axi_wr #(.AW(AW), .NWORD(NWORD), .AXI_AW(AXI_AW)) u_rec1 (
        .clk(clk), .clr(clr), .start(start1), .base_addr(base_addr1),
        .wr_en(wr_en1), .wr_addr(wr_addr1), .wr_data(wr_data1),
        .m_axi_awaddr(m_axi_awaddr1), .m_axi_awlen(m_axi_awlen1), .m_axi_awsize(m_axi_awsize1),
        .m_axi_awburst(m_axi_awburst1), .m_axi_awlock(m_axi_awlock1), .m_axi_awcache(m_axi_awcache1),
        .m_axi_awprot(m_axi_awprot1), .m_axi_awqos(m_axi_awqos1), .m_axi_awregion(m_axi_awregion1),
        .m_axi_awvalid(m_axi_awvalid1), .m_axi_awready(m_axi_awready1),
        .m_axi_wdata(m_axi_wdata1), .m_axi_wstrb(m_axi_wstrb1), .m_axi_wlast(m_axi_wlast1),
        .m_axi_wvalid(m_axi_wvalid1), .m_axi_wready(m_axi_wready1),
        .m_axi_bresp(m_axi_bresp1), .m_axi_bvalid(m_axi_bvalid1), .m_axi_bready(m_axi_bready1),
        .busy(busy1), .wr_stall(wr_stall1), .words(words1), .bursts(bursts1), .ovf(ovf1), .berr(berr1));

    assign busy   = busy0 || busy1;
    assign words  = words0 + words1;
    assign bursts = bursts0 + bursts1;
    assign ovf    = ovf0 || ovf1;
    assign berr   = berr0 || berr1;

endmodule
