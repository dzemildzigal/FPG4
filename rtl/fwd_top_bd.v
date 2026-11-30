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
    parameter integer AW        = 10,
    parameter integer DEPTH     = 1024,
    parameter integer LANES     = 4
)(
    input  wire        clk,
    input  wire        clr,

    input  wire [5:0]  s_axil_awaddr,
    input  wire [2:0]  s_axil_awprot,
    input  wire        s_axil_awvalid,
    output wire        s_axil_awready,
    input  wire [31:0] s_axil_wdata,
    input  wire [3:0]  s_axil_wstrb,
    input  wire        s_axil_wvalid,
    output wire        s_axil_wready,
    output wire [1:0]  s_axil_bresp,
    output wire        s_axil_bvalid,
    input  wire        s_axil_bready,

    input  wire [5:0]  s_axil_araddr,
    input  wire [2:0]  s_axil_arprot,
    input  wire        s_axil_arvalid,
    output wire        s_axil_arready,
    output wire [31:0] s_axil_rdata,
    output wire [1:0]  s_axil_rresp,
    output wire        s_axil_rvalid,
    input  wire        s_axil_rready,

    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,
    output wire [31:0] axis_beats,
    output wire        axis_last_seen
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
        .axis_beats(axis_beats),
        .axis_last_seen(axis_last_seen)
    );

endmodule
