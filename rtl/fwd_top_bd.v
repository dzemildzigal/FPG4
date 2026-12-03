// fwd_top_bd.v
//
// A thin wrapper, and its only job is to be plain Verilog.
//
// WHY. Vivado 2024.1 refuses a SystemVerilog module as a block design module reference:
// `Reference 'fwd_top' contains top file ... of type SystemVerilog. This type is not allowed as the top file in the
// reference.` Packaging it as an IP then refused to infer the AXI4-Lite write channel and named the missing signals
// `AWVALID AWREADY WDATA WVALID WREADY BVALID BREADY`, which I did not explain. This file is plain Verilog-2001, so
// the packager has nothing to misread, and the forty lines of ports below are the whole cost.
//
// THE RULE OF THIS FILE: it must stay a PASS THROUGH. Every port here appears on `fwd_top` with the same name and the
// same width. If `fwd_top` ever gains a port, this file gains it on the same day or the block design silently drives
// a port that does not exist.
`timescale 1ns/1ps

module fwd_top_bd #(
    parameter integer P_EXP     = 40,
    // THESE MUST MATCH `fwd_top`, AND THEY DID NOT. The inner module's defaults went to eleven bits and two thousand
    // blocks so the ring could hold twenty four windows, and this file kept ten bits and one thousand. A wrapper that
    // overrides a parameter makes the inner default irrelevant, so the built design still had a thousand block memory
    // and the ring wrapped at address one thousand and twenty four: the twenty four window run wrote over the weight
    // blocks and over window zero, and the accumulators came back twenty four times too large. Every run with four
    // windows was correct, which is why it hid: four windows end at block nine hundred and seventy nine.
    parameter integer AW        = 11,
    parameter integer DEPTH     = 2048,
    parameter integer LANES     = 4
)(
    // THE INTERFACE ATTRIBUTES ARE WHAT THE BLOCK DESIGN READS. Without them Vivado refuses with
    // "[BD 41-51] Could not find bus definition for the interface: s_axil", because a module reference carries no bus
    // metadata unless the RTL declares it. UG994 lists these attributes as supported by the Module Reference flow, so
    // the whole IP packaging path that failed five ways is not needed at all.
    //
    // ONE ATTRIBUTE PER PORT, and the interface PARAMETER on the first port of each interface. Writing the group of
    // attributes in one block above the list, which is what I tried first, is silently wrong: Verilog accepts it and
    // then no interface is built.
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clk, ASSOCIATED_BUSIF s_axil:s_axis:m_axis_result, ASSOCIATED_RESET clr, FREQ_HZ 100000000, FREQ_TOLERANCE_HZ 0, PHASE 0.0, CLK_DOMAIN fwd_clk, INSERT_VIP 0" *)
    input  wire        clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 clr RST" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clr, POLARITY ACTIVE_HIGH, INSERT_VIP 0" *)
    input  wire        clr,

    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axil, PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 8, NUM_READ_OUTSTANDING 2, NUM_WRITE_OUTSTANDING 2, FREQ_HZ 100000000, ID_WIDTH 0, AWUSER_WIDTH 0, ARUSER_WIDTH 0, WUSER_WIDTH 0, RUSER_WIDTH 0, BUSER_WIDTH 0, READ_WRITE_MODE READ_WRITE, HAS_BURST 0, HAS_LOCK 0, HAS_PROT 1, HAS_CACHE 0, HAS_QOS 0, HAS_REGION 0, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 1, PHASE 0.0, CLK_DOMAIN fwd_clk, HAS_FIFO 0, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWADDR" *)
    input  wire [7:0] s_axil_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWPROT" *)
    input  wire [2:0] s_axil_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWVALID" *)
    input  wire       s_axil_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWREADY" *)
    output wire       s_axil_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WDATA" *)
    input  wire [31:0] s_axil_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WSTRB" *)
    input  wire [3:0] s_axil_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WVALID" *)
    input  wire       s_axil_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WREADY" *)
    output wire       s_axil_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BRESP" *)
    output wire [1:0] s_axil_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BVALID" *)
    output wire       s_axil_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BREADY" *)
    input  wire       s_axil_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARADDR" *)
    input  wire [7:0] s_axil_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARPROT" *)
    input  wire [2:0] s_axil_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARVALID" *)
    input  wire       s_axil_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARREADY" *)
    output wire       s_axil_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RDATA" *)
    output wire [31:0] s_axil_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RRESP" *)
    output wire [1:0] s_axil_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RVALID" *)
    output wire       s_axil_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RREADY" *)
    input  wire       s_axil_rready,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axis, TDATA_NUM_BYTES 4, TDEST_WIDTH 0, TID_WIDTH 0, TUSER_WIDTH 0, HAS_TLAST 1, HAS_TKEEP 1, HAS_TSTRB 0, HAS_TREADY 1, PHASE 0.0, CLK_DOMAIN fwd_clk, LAYERED_METADATA undef, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TDATA" *)
    input  wire [31:0] s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TVALID" *)
    input  wire       s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TREADY" *)
    output wire       s_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TLAST" *)
    input  wire       s_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TKEEP" *)
    input  wire [3:0] s_axis_tkeep,
    output wire [31:0] axis_beats,
    output wire        axis_last_seen,

    // THE RESULTS STREAM, OUT TO THE S2MM CHANNEL. Thirty two bits per clock, the low half of one accumulator at a
    // time, in lane order, with `tlast` on the last word of the last image. HAS_TKEEP is 0 because every word is a whole
    // word: there is no partial last beat to describe.
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axis_result, TDATA_NUM_BYTES 4, TDEST_WIDTH 0, TID_WIDTH 0, TUSER_WIDTH 0, HAS_TLAST 1, HAS_TKEEP 0, HAS_TSTRB 0, HAS_TREADY 1, PHASE 0.0, CLK_DOMAIN fwd_clk, LAYERED_METADATA undef, INSERT_VIP 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TDATA" *)
    output wire [31:0] m_axis_result_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TVALID" *)
    output wire        m_axis_result_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TREADY" *)
    input  wire        m_axis_result_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_result TLAST" *)
    output wire        m_axis_result_tlast
);

    fwd_top #(
        .AW(AW), .DEPTH(DEPTH), .LANES(LANES), .P_EXP(P_EXP)
    ) u_fwd_top (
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
        .m_axis_result_tlast(m_axis_result_tlast)
    );

endmodule
