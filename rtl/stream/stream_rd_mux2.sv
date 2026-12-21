`timescale 1ns/1ps
// stream_rd_mux2: connect one of two AXI4 read masters to one physical read port.
//
// The stream scheduler selects the weight reader or the record reader for a physical HP read port.
// The controller changes `sel` only while both clients are idle. Data, response and last are shared;
// valid and ready are gated to the selected client so the other client sees no transaction.

module stream_rd_mux2 #(
    parameter int unsigned AXI_AW = 32
)(
    input  logic                 sel,

    // client A: weight reader
    input  logic                 a_arvalid,
    output logic                 a_arready,
    input  logic [AXI_AW-1:0]    a_araddr,
    input  logic [7:0]           a_arlen,
    input  logic [2:0]           a_arsize,
    input  logic [1:0]           a_arburst,
    input  logic                 a_arlock,
    input  logic [3:0]           a_arcache,
    input  logic [2:0]           a_arprot,
    input  logic [3:0]           a_arqos,
    input  logic [3:0]           a_arregion,
    output logic [63:0]          a_rdata,
    output logic [1:0]           a_rresp,
    output logic                 a_rlast,
    output logic                 a_rvalid,
    input  logic                 a_rready,

    // client B: record reader
    input  logic                 b_arvalid,
    output logic                 b_arready,
    input  logic [AXI_AW-1:0]    b_araddr,
    input  logic [7:0]           b_arlen,
    input  logic [2:0]           b_arsize,
    input  logic [1:0]           b_arburst,
    input  logic                 b_arlock,
    input  logic [3:0]           b_arcache,
    input  logic [2:0]           b_arprot,
    input  logic [3:0]           b_arqos,
    input  logic [3:0]           b_arregion,
    output logic [63:0]          b_rdata,
    output logic [1:0]           b_rresp,
    output logic                 b_rlast,
    output logic                 b_rvalid,
    input  logic                 b_rready,

    // physical AXI4 read master
    output logic [AXI_AW-1:0]    m_axi_araddr,
    output logic [7:0]           m_axi_arlen,
    output logic [2:0]           m_axi_arsize,
    output logic [1:0]           m_axi_arburst,
    output logic                 m_axi_arlock,
    output logic [3:0]           m_axi_arcache,
    output logic [2:0]           m_axi_arprot,
    output logic [3:0]           m_axi_arqos,
    output logic [3:0]           m_axi_arregion,
    output logic                 m_axi_arvalid,
    input  logic                 m_axi_arready,
    input  logic [63:0]          m_axi_rdata,
    input  logic [1:0]           m_axi_rresp,
    input  logic                 m_axi_rlast,
    input  logic                 m_axi_rvalid,
    output logic                 m_axi_rready
);

    assign m_axi_araddr   = sel ? b_araddr   : a_araddr;
    assign m_axi_arlen    = sel ? b_arlen    : a_arlen;
    assign m_axi_arsize   = sel ? b_arsize   : a_arsize;
    assign m_axi_arburst  = sel ? b_arburst  : a_arburst;
    assign m_axi_arlock   = sel ? b_arlock   : a_arlock;
    assign m_axi_arcache  = sel ? b_arcache  : a_arcache;
    assign m_axi_arprot   = sel ? b_arprot   : a_arprot;
    assign m_axi_arqos    = sel ? b_arqos    : a_arqos;
    assign m_axi_arregion = sel ? b_arregion : a_arregion;
    assign m_axi_arvalid  = sel ? b_arvalid  : a_arvalid;

    assign a_arready = !sel && m_axi_arready;
    assign b_arready =  sel && m_axi_arready;

    assign a_rdata  = m_axi_rdata;
    assign b_rdata  = m_axi_rdata;
    assign a_rresp  = m_axi_rresp;
    assign b_rresp  = m_axi_rresp;
    assign a_rlast  = m_axi_rlast;
    assign b_rlast  = m_axi_rlast;
    assign a_rvalid = !sel && m_axi_rvalid;
    assign b_rvalid =  sel && m_axi_rvalid;
    assign m_axi_rready = sel ? b_rready : a_rready;

endmodule
