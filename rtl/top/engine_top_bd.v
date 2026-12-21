// engine_top_bd.v
//
// A thin wrapper, and its only job is to be plain Verilog.
//
// WHY. Vivado 2024.1 refuses a SystemVerilog module as a block design module reference:
// `Reference 'engine_top' contains top file ... of type SystemVerilog. This type is not allowed as the top file in the
// reference.` This file is plain Verilog-2001, so the packager has nothing to misread.
//
// THE RULE OF THIS FILE: it must stay a PASS THROUGH. Every port here appears on `engine_top` with the same name and the
// same width. If `engine_top` ever gains a port, this file gains it on the same day or the block design silently drives
// a port that does not exist.
//
// THE ADDRESS WIDTH IS TWELVE BITS: the whole 4K page at 0x43C00000. Addresses 0x000..0x0FC reach the inference register
// file; 0x100..0x2FC the training descriptor table; 0x300..0x3FC the training status, ack, record read and operand
// window fill. The block design's address segment is 4K, so all of it is reachable from the processing system.
//
// THE PARAMETER DEFAULTS ARE THE BUILD. A module reference takes the wrapper's defaults, so NLAYER=2, AW=12 and the
// rest here are what the bitstream contains.
`timescale 1ns/1ps

module engine_top_bd #(
    parameter integer NLAYER = 3,
    parameter integer NLW    = 2,
    parameter integer PW     = 7,
    parameter integer RAW    = 32,
    parameter integer AW     = 12,
    parameter integer LANES  = 64,
    parameter integer ACC_DEPTH = 0
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clk, ASSOCIATED_BUSIF s_axil:s_axis:m_axis_result:m_axi_rec:m_axi_rec2:m_axi_w:m_axi_w1:m_axi_w2, ASSOCIATED_RESET clr, FREQ_HZ 100000000, FREQ_TOLERANCE_HZ 0, PHASE 0.0, CLK_DOMAIN fwd_clk, INSERT_VIP 0" *)
    input  wire        clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 clr RST" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clr, POLARITY ACTIVE_HIGH, INSERT_VIP 0" *)
    input  wire        clr,

    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axil, PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 12, NUM_READ_OUTSTANDING 2, NUM_WRITE_OUTSTANDING 2, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE READ_WRITE, HAS_BURST 0, HAS_LOCK 0, HAS_PROT 1, HAS_CACHE 0, HAS_QOS 0, HAS_REGION 0, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 1, PHASE 0.0, CLK_DOMAIN fwd_clk, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWADDR" *)
    input  wire [11:0] s_axil_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWPROT" *)
    input  wire [2:0]  s_axil_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWVALID" *)
    input  wire        s_axil_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWREADY" *)
    output wire        s_axil_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WDATA" *)
    input  wire [31:0] s_axil_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WSTRB" *)
    input  wire [3:0]  s_axil_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WVALID" *)
    input  wire        s_axil_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WREADY" *)
    output wire        s_axil_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BRESP" *)
    output wire [1:0]  s_axil_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BVALID" *)
    output wire        s_axil_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BREADY" *)
    input  wire        s_axil_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARADDR" *)
    input  wire [11:0] s_axil_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARPROT" *)
    input  wire [2:0]  s_axil_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARVALID" *)
    input  wire        s_axil_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARREADY" *)
    output wire        s_axil_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RDATA" *)
    output wire [31:0] s_axil_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RRESP" *)
    output wire [1:0]  s_axil_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RVALID" *)
    output wire        s_axil_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RREADY" *)
    input  wire        s_axil_rready,

    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axis, TDATA_NUM_BYTES 8, TDEST_WIDTH 0, TID_WIDTH 0, TUSER_WIDTH 0, HAS_TLAST 1, HAS_TKEEP 1, HAS_TSTRB 0, HAS_TREADY 1, PHASE 0.0, CLK_DOMAIN fwd_clk, LAYERED_METADATA undef, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TDATA" *)
    input  wire [63:0] s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TVALID" *)
    input  wire        s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TREADY" *)
    output wire        s_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TLAST" *)
    input  wire        s_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TKEEP" *)
    input  wire [7:0]  s_axis_tkeep,
    output wire [31:0] axis_beats,
    output wire        axis_last_seen,

    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axis_result, TDATA_NUM_BYTES 8, TDEST_WIDTH 0, TID_WIDTH 0, TUSER_WIDTH 0, HAS_TLAST 1, HAS_TKEEP 0, HAS_TSTRB 0, HAS_TREADY 1, PHASE 0.0, CLK_DOMAIN fwd_clk, LAYERED_METADATA undef, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TDATA" *)
    output wire [63:0] m_axis_result_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TVALID" *)
    output wire        m_axis_result_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TREADY" *)
    input  wire        m_axis_result_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TLAST" *)
    output wire        m_axis_result_tlast,

    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_rec, PROTOCOL AXI4, DATA_WIDTH 64, ADDR_WIDTH 32, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE WRITE_ONLY, HAS_BURST 1, HAS_LOCK 1, HAS_PROT 1, HAS_CACHE 1, HAS_QOS 1, HAS_REGION 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 256, NUM_READ_OUTSTANDING 1, NUM_WRITE_OUTSTANDING 1, PHASE 0.0, CLK_DOMAIN fwd_clk, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWADDR" *)
    output wire [31:0] m_axi_rec_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWLEN" *)
    output wire [7:0]  m_axi_rec_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWSIZE" *)
    output wire [2:0]  m_axi_rec_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWBURST" *)
    output wire [1:0]  m_axi_rec_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWLOCK" *)
    output wire        m_axi_rec_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWCACHE" *)
    output wire [3:0]  m_axi_rec_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWPROT" *)
    output wire [2:0]  m_axi_rec_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWQOS" *)
    output wire [3:0]  m_axi_rec_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWREGION" *)
    output wire [3:0]  m_axi_rec_awregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWVALID" *)
    output wire        m_axi_rec_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec AWREADY" *)
    input  wire        m_axi_rec_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec WDATA" *)
    output wire [63:0] m_axi_rec_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec WSTRB" *)
    output wire [7:0]  m_axi_rec_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec WLAST" *)
    output wire        m_axi_rec_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec WVALID" *)
    output wire        m_axi_rec_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec WREADY" *)
    input  wire        m_axi_rec_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec BRESP" *)
    input  wire [1:0]  m_axi_rec_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec BVALID" *)
    input  wire        m_axi_rec_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec BREADY" *)
    output wire        m_axi_rec_bready,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_rec2, PROTOCOL AXI4, DATA_WIDTH 64, ADDR_WIDTH 32, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE WRITE_ONLY, HAS_BURST 1, HAS_LOCK 1, HAS_PROT 1, HAS_CACHE 1, HAS_QOS 1, HAS_REGION 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 256, NUM_READ_OUTSTANDING 1, NUM_WRITE_OUTSTANDING 1, PHASE 0.0, CLK_DOMAIN fwd_clk, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWADDR" *)
    output wire [31:0] m_axi_rec2_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWLEN" *)
    output wire [7:0]  m_axi_rec2_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWSIZE" *)
    output wire [2:0]  m_axi_rec2_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWBURST" *)
    output wire [1:0]  m_axi_rec2_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWLOCK" *)
    output wire        m_axi_rec2_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWCACHE" *)
    output wire [3:0]  m_axi_rec2_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWPROT" *)
    output wire [2:0]  m_axi_rec2_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWQOS" *)
    output wire [3:0]  m_axi_rec2_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWREGION" *)
    output wire [3:0]  m_axi_rec2_awregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWVALID" *)
    output wire        m_axi_rec2_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 AWREADY" *)
    input  wire        m_axi_rec2_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 WDATA" *)
    output wire [63:0] m_axi_rec2_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 WSTRB" *)
    output wire [7:0]  m_axi_rec2_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 WLAST" *)
    output wire        m_axi_rec2_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 WVALID" *)
    output wire        m_axi_rec2_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 WREADY" *)
    input  wire        m_axi_rec2_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 BRESP" *)
    input  wire [1:0]  m_axi_rec2_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 BVALID" *)
    input  wire        m_axi_rec2_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rec2 BREADY" *)
    output wire        m_axi_rec2_bready,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_w, PROTOCOL AXI4, DATA_WIDTH 64, ADDR_WIDTH 32, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE READ_ONLY, HAS_BURST 1, HAS_LOCK 1, HAS_PROT 1, HAS_CACHE 1, HAS_QOS 1, HAS_REGION 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 256, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 1, PHASE 0.0, CLK_DOMAIN fwd_clk, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARADDR" *)
    output wire [31:0] m_axi_w_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARLEN" *)
    output wire [7:0]  m_axi_w_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARSIZE" *)
    output wire [2:0]  m_axi_w_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARBURST" *)
    output wire [1:0]  m_axi_w_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARLOCK" *)
    output wire        m_axi_w_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARCACHE" *)
    output wire [3:0]  m_axi_w_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARPROT" *)
    output wire [2:0]  m_axi_w_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARQOS" *)
    output wire [3:0]  m_axi_w_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARREGION" *)
    output wire [3:0]  m_axi_w_arregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARVALID" *)
    output wire        m_axi_w_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w ARREADY" *)
    input  wire        m_axi_w_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w RDATA" *)
    input  wire [63:0] m_axi_w_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w RRESP" *)
    input  wire [1:0]  m_axi_w_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w RLAST" *)
    input  wire        m_axi_w_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w RVALID" *)
    input  wire        m_axi_w_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w RREADY" *)
    output wire        m_axi_w_rready
,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_w1, PROTOCOL AXI4, DATA_WIDTH 64, ADDR_WIDTH 32, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE READ_ONLY, HAS_BURST 1, HAS_LOCK 1, HAS_PROT 1, HAS_CACHE 1, HAS_QOS 1, HAS_REGION 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 256, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 1, PHASE 0.0, CLK_DOMAIN fwd_ps_0_FCLK_CLK0, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARADDR" *)
    output wire [31:0] m_axi_w1_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARLEN" *)
    output wire [7:0]  m_axi_w1_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARSIZE" *)
    output wire [2:0]  m_axi_w1_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARBURST" *)
    output wire [1:0]  m_axi_w1_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARLOCK" *)
    output wire        m_axi_w1_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARCACHE" *)
    output wire [3:0]  m_axi_w1_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARPROT" *)
    output wire [2:0]  m_axi_w1_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARQOS" *)
    output wire [3:0]  m_axi_w1_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARREGION" *)
    output wire [3:0]  m_axi_w1_arregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARVALID" *)
    output wire        m_axi_w1_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 ARREADY" *)
    input  wire        m_axi_w1_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 RDATA" *)
    input  wire [63:0] m_axi_w1_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 RRESP" *)
    input  wire [1:0]  m_axi_w1_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 RLAST" *)
    input  wire        m_axi_w1_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 RVALID" *)
    input  wire        m_axi_w1_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w1 RREADY" *)
    output wire        m_axi_w1_rready
,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_w2, PROTOCOL AXI4, DATA_WIDTH 64, ADDR_WIDTH 32, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE READ_ONLY, HAS_BURST 1, HAS_LOCK 1, HAS_PROT 1, HAS_CACHE 1, HAS_QOS 1, HAS_REGION 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 256, NUM_READ_OUTSTANDING 4, NUM_WRITE_OUTSTANDING 1, PHASE 0.0, CLK_DOMAIN fwd_ps_0_FCLK_CLK0, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARADDR" *)
    output wire [31:0] m_axi_w2_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARLEN" *)
    output wire [7:0]  m_axi_w2_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARSIZE" *)
    output wire [2:0]  m_axi_w2_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARBURST" *)
    output wire [1:0]  m_axi_w2_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARLOCK" *)
    output wire        m_axi_w2_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARCACHE" *)
    output wire [3:0]  m_axi_w2_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARPROT" *)
    output wire [2:0]  m_axi_w2_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARQOS" *)
    output wire [3:0]  m_axi_w2_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARREGION" *)
    output wire [3:0]  m_axi_w2_arregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARVALID" *)
    output wire        m_axi_w2_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 ARREADY" *)
    input  wire        m_axi_w2_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 RDATA" *)
    input  wire [63:0] m_axi_w2_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 RRESP" *)
    input  wire [1:0]  m_axi_w2_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 RLAST" *)
    input  wire        m_axi_w2_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 RVALID" *)
    input  wire        m_axi_w2_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_w2 RREADY" *)
    output wire        m_axi_w2_rready
);

    engine_top_s2 #(
        .NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW), .AW(AW), .LANES(LANES), .ACC_DEPTH(ACC_DEPTH)
    ) u_engine_top (
        .clk(clk),
        .clr(clr),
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
        .s_axis_tdata(s_axis_tdata),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast),
        .s_axis_tkeep(s_axis_tkeep),
        .axis_beats(axis_beats),
        .axis_last_seen(axis_last_seen),
        .m_axis_result_tdata(m_axis_result_tdata),
        .m_axis_result_tvalid(m_axis_result_tvalid),
        .m_axis_result_tready(m_axis_result_tready),
        .m_axis_result_tlast(m_axis_result_tlast),
        .m_axi_rec_awaddr(m_axi_rec_awaddr),
        .m_axi_rec_awlen(m_axi_rec_awlen),
        .m_axi_rec_awsize(m_axi_rec_awsize),
        .m_axi_rec_awburst(m_axi_rec_awburst),
        .m_axi_rec_awlock(m_axi_rec_awlock),
        .m_axi_rec_awcache(m_axi_rec_awcache),
        .m_axi_rec_awprot(m_axi_rec_awprot),
        .m_axi_rec_awqos(m_axi_rec_awqos),
        .m_axi_rec_awregion(m_axi_rec_awregion),
        .m_axi_rec_awvalid(m_axi_rec_awvalid),
        .m_axi_rec_awready(m_axi_rec_awready),
        .m_axi_rec_wdata(m_axi_rec_wdata),
        .m_axi_rec_wstrb(m_axi_rec_wstrb),
        .m_axi_rec_wlast(m_axi_rec_wlast),
        .m_axi_rec_wvalid(m_axi_rec_wvalid),
        .m_axi_rec_wready(m_axi_rec_wready),
        .m_axi_rec_bresp(m_axi_rec_bresp),
        .m_axi_rec_bvalid(m_axi_rec_bvalid),
        .m_axi_rec_bready(m_axi_rec_bready),
        .m_axi_rec2_awaddr(m_axi_rec2_awaddr),
        .m_axi_rec2_awlen(m_axi_rec2_awlen),
        .m_axi_rec2_awsize(m_axi_rec2_awsize),
        .m_axi_rec2_awburst(m_axi_rec2_awburst),
        .m_axi_rec2_awlock(m_axi_rec2_awlock),
        .m_axi_rec2_awcache(m_axi_rec2_awcache),
        .m_axi_rec2_awprot(m_axi_rec2_awprot),
        .m_axi_rec2_awqos(m_axi_rec2_awqos),
        .m_axi_rec2_awregion(m_axi_rec2_awregion),
        .m_axi_rec2_awvalid(m_axi_rec2_awvalid),
        .m_axi_rec2_awready(m_axi_rec2_awready),
        .m_axi_rec2_wdata(m_axi_rec2_wdata),
        .m_axi_rec2_wstrb(m_axi_rec2_wstrb),
        .m_axi_rec2_wlast(m_axi_rec2_wlast),
        .m_axi_rec2_wvalid(m_axi_rec2_wvalid),
        .m_axi_rec2_wready(m_axi_rec2_wready),
        .m_axi_rec2_bresp(m_axi_rec2_bresp),
        .m_axi_rec2_bvalid(m_axi_rec2_bvalid),
        .m_axi_rec2_bready(m_axi_rec2_bready),
        .m_axi_w_araddr(m_axi_w_araddr),
        .m_axi_w_arlen(m_axi_w_arlen),
        .m_axi_w_arsize(m_axi_w_arsize),
        .m_axi_w_arburst(m_axi_w_arburst),
        .m_axi_w_arlock(m_axi_w_arlock),
        .m_axi_w_arcache(m_axi_w_arcache),
        .m_axi_w_arprot(m_axi_w_arprot),
        .m_axi_w_arqos(m_axi_w_arqos),
        .m_axi_w_arregion(m_axi_w_arregion),
        .m_axi_w_arvalid(m_axi_w_arvalid),
        .m_axi_w_arready(m_axi_w_arready),
        .m_axi_w_rdata(m_axi_w_rdata),
        .m_axi_w_rresp(m_axi_w_rresp),
        .m_axi_w_rlast(m_axi_w_rlast),
        .m_axi_w_rvalid(m_axi_w_rvalid),
        .m_axi_w_rready(m_axi_w_rready),
        .m_axi_w1_araddr(m_axi_w1_araddr),
        .m_axi_w1_arlen(m_axi_w1_arlen),
        .m_axi_w1_arsize(m_axi_w1_arsize),
        .m_axi_w1_arburst(m_axi_w1_arburst),
        .m_axi_w1_arlock(m_axi_w1_arlock),
        .m_axi_w1_arcache(m_axi_w1_arcache),
        .m_axi_w1_arprot(m_axi_w1_arprot),
        .m_axi_w1_arqos(m_axi_w1_arqos),
        .m_axi_w1_arregion(m_axi_w1_arregion),
        .m_axi_w1_arvalid(m_axi_w1_arvalid),
        .m_axi_w1_arready(m_axi_w1_arready),
        .m_axi_w1_rdata(m_axi_w1_rdata),
        .m_axi_w1_rresp(m_axi_w1_rresp),
        .m_axi_w1_rlast(m_axi_w1_rlast),
        .m_axi_w1_rvalid(m_axi_w1_rvalid),
        .m_axi_w1_rready(m_axi_w1_rready),
        .m_axi_w2_araddr(m_axi_w2_araddr),
        .m_axi_w2_arlen(m_axi_w2_arlen),
        .m_axi_w2_arsize(m_axi_w2_arsize),
        .m_axi_w2_arburst(m_axi_w2_arburst),
        .m_axi_w2_arlock(m_axi_w2_arlock),
        .m_axi_w2_arcache(m_axi_w2_arcache),
        .m_axi_w2_arprot(m_axi_w2_arprot),
        .m_axi_w2_arqos(m_axi_w2_arqos),
        .m_axi_w2_arregion(m_axi_w2_arregion),
        .m_axi_w2_arvalid(m_axi_w2_arvalid),
        .m_axi_w2_arready(m_axi_w2_arready),
        .m_axi_w2_rdata(m_axi_w2_rdata),
        .m_axi_w2_rresp(m_axi_w2_rresp),
        .m_axi_w2_rlast(m_axi_w2_rlast),
        .m_axi_w2_rvalid(m_axi_w2_rvalid),
        .m_axi_w2_rready(m_axi_w2_rready)
    );

endmodule
