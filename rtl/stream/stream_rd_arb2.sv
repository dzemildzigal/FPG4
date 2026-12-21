`timescale 1ns/1ps
// stream_rd_arb2.sv
//
// Zero-bubble read-port arbiter for two AXI4 read masters sharing one physical port.
//
// AXI4 with ID width 0 returns all read bursts in the order the slave accepts their AR requests.
// This block forwards AR requests from client A and client B in round-robin order and records the
// owner and beat count of every accepted burst in a small response-order queue. The R channel routes
// each returning beat to the queue-head owner. AR requests for the next client can enter the physical
// port while the previous client's R beats are still draining, so the physical R channel stays at one
// beat per clock across a client handoff.
//
// The arbiter holds the selected AR request stable while `arvalid` is high and `arready` is low.
// A client ready bit can stall the physical R channel while its data beat is held.

module stream_rd_arb2 #(
    parameter int unsigned AXI_AW = 32,
    parameter int unsigned QDEPTH = 16
)(
    input  logic                clk,
    input  logic                clr,

    // ---- client A
    input  logic                a_arvalid,
    output logic                a_arready,
    input  logic [AXI_AW-1:0]   a_araddr,
    input  logic [7:0]          a_arlen,
    input  logic [2:0]          a_arsize,
    input  logic [1:0]          a_arburst,
    input  logic                a_arlock,
    input  logic [3:0]          a_arcache,
    input  logic [2:0]          a_arprot,
    input  logic [3:0]          a_arqos,
    input  logic [3:0]          a_arregion,
    output logic [63:0]         a_rdata,
    output logic [1:0]          a_rresp,
    output logic                a_rlast,
    output logic                a_rvalid,
    input  logic                a_rready,

    // ---- client B
    input  logic                b_arvalid,
    output logic                b_arready,
    input  logic [AXI_AW-1:0]   b_araddr,
    input  logic [7:0]          b_arlen,
    input  logic [2:0]          b_arsize,
    input  logic [1:0]          b_arburst,
    input  logic                b_arlock,
    input  logic [3:0]          b_arcache,
    input  logic [2:0]          b_arprot,
    input  logic [3:0]          b_arqos,
    input  logic [3:0]          b_arregion,
    output logic [63:0]         b_rdata,
    output logic [1:0]          b_rresp,
    output logic                b_rlast,
    output logic                b_rvalid,
    input  logic                b_rready,

    // ---- physical AXI4 read master
    output logic [AXI_AW-1:0]   m_axi_araddr,
    output logic [7:0]          m_axi_arlen,
    output logic [2:0]          m_axi_arsize,
    output logic [1:0]          m_axi_arburst,
    output logic                m_axi_arlock,
    output logic [3:0]          m_axi_arcache,
    output logic [2:0]          m_axi_arprot,
    output logic [3:0]          m_axi_arqos,
    output logic [3:0]          m_axi_arregion,
    output logic                m_axi_arvalid,
    input  logic                m_axi_arready,
    input  logic [63:0]         m_axi_rdata,
    input  logic [1:0]          m_axi_rresp,
    input  logic                m_axi_rlast,
    input  logic                m_axi_rvalid,
    output logic                m_axi_rready
);

    localparam int unsigned QW  = $clog2(QDEPTH);
    localparam int unsigned QCW = $clog2(QDEPTH + 1);

    // Response-order queue: one entry per accepted AR burst.
    logic        q_client [0:QDEPTH-1];
    logic [8:0]  q_left   [0:QDEPTH-1];
    logic [QW-1:0] q_wp, q_rp;
    logic [QCW-1:0] q_count;

    logic          rr_q;          // 0 selects A first, 1 selects B first
    logic          ar_lock_q;
    logic          ar_lock_b_q;
    logic          sel_b_c;
    logic          grant_valid_c;
    logic          q_empty;
    logic          q_full;
    logic          can_issue;
    logic          ar_fire;
    logic          r_fire;
    logic          r_pop;

    assign q_empty = (q_count == '0);
    assign q_full  = (q_count == QCW'(QDEPTH));

    always_comb begin
        if (ar_lock_q) begin
            sel_b_c      = ar_lock_b_q;
            grant_valid_c = ar_lock_b_q ? b_arvalid : a_arvalid;
        end else begin
            if (a_arvalid && b_arvalid) begin
                sel_b_c = rr_q;
            end else begin
                sel_b_c = b_arvalid;
            end
            grant_valid_c = a_arvalid || b_arvalid;
        end
    end

    assign can_issue = grant_valid_c && !q_full;

    assign m_axi_arvalid  = can_issue;
    assign m_axi_araddr   = sel_b_c ? b_araddr   : a_araddr;
    assign m_axi_arlen    = sel_b_c ? b_arlen    : a_arlen;
    assign m_axi_arsize   = sel_b_c ? b_arsize   : a_arsize;
    assign m_axi_arburst  = sel_b_c ? b_arburst  : a_arburst;
    assign m_axi_arlock   = sel_b_c ? b_arlock   : a_arlock;
    assign m_axi_arcache  = sel_b_c ? b_arcache  : a_arcache;
    assign m_axi_arprot   = sel_b_c ? b_arprot   : a_arprot;
    assign m_axi_arqos    = sel_b_c ? b_arqos    : a_arqos;
    assign m_axi_arregion = sel_b_c ? b_arregion : a_arregion;

    assign a_arready = m_axi_arready && can_issue && !sel_b_c;
    assign b_arready = m_axi_arready && can_issue &&  sel_b_c;
    assign ar_fire   = m_axi_arvalid && m_axi_arready;

    // ---- R channel routing by response-order queue head
    assign a_rvalid = m_axi_rvalid && !q_empty && !q_client[q_rp];
    assign b_rvalid = m_axi_rvalid && !q_empty &&  q_client[q_rp];
    assign a_rdata  = m_axi_rdata;
    assign b_rdata  = m_axi_rdata;
    assign a_rresp  = m_axi_rresp;
    assign b_rresp  = m_axi_rresp;
    assign a_rlast  = m_axi_rlast;
    assign b_rlast  = m_axi_rlast;

    assign m_axi_rready = q_empty ? 1'b0 : (q_client[q_rp] ? b_rready : a_rready);
    assign r_fire = m_axi_rvalid && m_axi_rready;
    assign r_pop  = r_fire && (q_left[q_rp] == 9'd1);

    always_ff @(posedge clk) begin
        if (clr) begin
            q_wp        <= '0;
            q_rp        <= '0;
            q_count     <= '0;
            rr_q        <= 1'b0;
            ar_lock_q   <= 1'b0;
            ar_lock_b_q <= 1'b0;
        end else begin
            if (ar_fire) begin
                q_client[q_wp] <= sel_b_c;
                q_left[q_wp]   <= 9'(m_axi_arlen) + 9'd1;
                q_wp           <= q_wp + (QW)'(1);
                rr_q           <= ~sel_b_c;
                ar_lock_q      <= 1'b0;
            end else if (m_axi_arvalid && !m_axi_arready && !ar_lock_q) begin
                ar_lock_q   <= 1'b1;
                ar_lock_b_q <= sel_b_c;
            end

            if (r_fire) begin
                if (q_left[q_rp] == 9'd1) begin
                    q_rp <= q_rp + (QW)'(1);
                end else begin
                    q_left[q_rp] <= q_left[q_rp] - 9'd1;
                end
            end

            case ({ar_fire, r_pop})
                2'b10: q_count <= q_count + (QCW)'(1);
                2'b01: q_count <= q_count - (QCW)'(1);
                default: ;
            endcase
        end
    end

endmodule
