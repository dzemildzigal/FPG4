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

    localparam int unsigned QCW = $clog2(QDEPTH + 1);

    // Registered physical AR request. Accepting a client request loads this register and
    // pushes its queue entry on the same edge, so the physical AR payload comes directly
    // from flip-flops and the arbiter select never fans out to the output pins.
    logic                  out_valid_q;
    logic [AXI_AW-1:0]     out_addr_q;
    logic [7:0]            out_len_q;
    logic [2:0]            out_size_q;
    logic [1:0]            out_burst_q;
    logic                  out_lock_q;
    logic [3:0]            out_cache_q;
    logic [2:0]            out_prot_q;
    logic [3:0]            out_qos_q;
    logic [3:0]            out_region_q;

    // Response-order queue: one entry per accepted AR burst. Entry 0 is the head.
    // Popping shifts the entries down, so the head beat count and owner are direct
    // flip-flop outputs and never pass through an indexed array mux. q_len stores the
    // AXI arlen value (beats minus one), so a value of zero marks the last beat.
    logic          q_client [0:QDEPTH-1];
    logic [7:0]    q_len    [0:QDEPTH-1];
    logic [QCW-1:0] q_count;
    logic [QDEPTH:0] tail_oh;
    logic [QDEPTH-1:0] push_oh;
    logic          head_last_q;

    logic          rr_q;          // 0 selects A first, 1 selects B first
    logic          sel_b_c;
    logic          grant_valid_c;
    logic          q_empty_q;
    logic          q_full_q;
    logic          ar_fire;
    logic          r_fire;
    logic          r_pop;
    logic          reg_free;
    logic          accept;
    logic          accept_empty;
    logic [7:0]    len_sel;
    logic          len_zero_a, len_zero_b, len_zero_sel;

    assign push_oh = r_pop ? tail_oh[QDEPTH:1] : tail_oh[QDEPTH-1:0];

    always_comb begin
        if (a_arvalid && b_arvalid) begin
            sel_b_c = rr_q;
        end else begin
            sel_b_c = b_arvalid;
        end
        grant_valid_c = a_arvalid || b_arvalid;
    end

    assign m_axi_arvalid = out_valid_q;
    assign m_axi_araddr  = out_addr_q;
    assign m_axi_arlen   = out_len_q;
    assign m_axi_arsize  = out_size_q;
    assign m_axi_arburst = out_burst_q;
    assign m_axi_arlock  = out_lock_q;
    assign m_axi_arcache = out_cache_q;
    assign m_axi_arprot  = out_prot_q;
    assign m_axi_arqos   = out_qos_q;
    assign m_axi_arregion = out_region_q;

    assign ar_fire  = out_valid_q && m_axi_arready;
    assign reg_free = !out_valid_q || ar_fire;
    assign accept   = grant_valid_c && (!q_full_q || r_pop) && reg_free;
    assign accept_empty = grant_valid_c && reg_free;
    assign len_sel  = sel_b_c ? b_arlen : a_arlen;
    assign len_zero_a = (a_arlen == 8'd0);
    assign len_zero_b = (b_arlen == 8'd0);
    assign len_zero_sel = sel_b_c ? len_zero_b : len_zero_a;

    assign a_arready = accept && !sel_b_c;
    assign b_arready = accept &&  sel_b_c;

    // ---- R channel routing by the queue head
    assign a_rvalid = m_axi_rvalid && !q_empty_q && !q_client[0];
    assign b_rvalid = m_axi_rvalid && !q_empty_q &&  q_client[0];
    assign a_rdata  = m_axi_rdata;
    assign b_rdata  = m_axi_rdata;
    assign a_rresp  = m_axi_rresp;
    assign b_rresp  = m_axi_rresp;
    assign a_rlast  = m_axi_rlast;
    assign b_rlast  = m_axi_rlast;

    assign m_axi_rready = q_empty_q ? 1'b0 : (q_client[0] ? b_rready : a_rready);
    assign r_fire = m_axi_rvalid && m_axi_rready;
    assign r_pop  = r_fire && head_last_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            q_count     <= '0;
            q_empty_q   <= 1'b1;
            q_full_q    <= 1'b0;
            rr_q        <= 1'b0;
            tail_oh     <= {{QDEPTH{1'b0}}, 1'b1};
            head_last_q <= 1'b0;
            out_valid_q <= 1'b0;
            out_addr_q  <= '0;
            out_len_q   <= '0;
            out_size_q  <= '0;
            out_burst_q <= '0;
            out_lock_q  <= 1'b0;
            out_cache_q <= '0;
            out_prot_q  <= '0;
            out_qos_q   <= '0;
            out_region_q <= '0;
        end else begin
            if (accept) begin
                out_valid_q  <= 1'b1;
                out_addr_q   <= sel_b_c ? b_araddr   : a_araddr;
                out_len_q    <= sel_b_c ? b_arlen    : a_arlen;
                out_size_q   <= sel_b_c ? b_arsize   : a_arsize;
                out_burst_q  <= sel_b_c ? b_arburst  : a_arburst;
                out_lock_q   <= sel_b_c ? b_arlock   : a_arlock;
                out_cache_q  <= sel_b_c ? b_arcache  : a_arcache;
                out_prot_q   <= sel_b_c ? b_arprot   : a_arprot;
                out_qos_q    <= sel_b_c ? b_arqos    : a_arqos;
                out_region_q <= sel_b_c ? b_arregion : a_arregion;
                rr_q         <= ~sel_b_c;
            end else if (ar_fire) begin
                out_valid_q <= 1'b0;
            end

            if (r_pop) begin
                for (int i = 0; i < QDEPTH-1; i++) begin
                    q_client[i] <= q_client[i+1];
                    q_len[i]    <= q_len[i+1];
                end
                if (q_count > QCW'(1)) begin
                    head_last_q <= (q_len[1] == 8'd0);
                end else if (accept_empty) begin
                    head_last_q <= len_zero_sel;
                end else begin
                    head_last_q <= 1'b0;
                end
            end else if (r_fire) begin
                q_len[0]    <= q_len[0] - 8'd1;
                head_last_q <= (q_len[0] == 8'd1);
            end else if (q_empty_q) begin
                if (accept_empty) head_last_q <= len_zero_sel;
                else              head_last_q <= 1'b0;
            end

            if (accept) begin
                for (int i = 0; i < QDEPTH; i++) begin
                    if (push_oh[i]) begin
                        q_client[i] <= sel_b_c;
                        q_len[i]    <= len_sel;
                    end
                end
            end

            case ({accept, r_pop})
                2'b10: begin
                    q_count   <= q_count + (QCW)'(1);
                    q_empty_q <= 1'b0;
                    if (q_count == QCW'(QDEPTH-1)) q_full_q <= 1'b1;
                    tail_oh   <= {tail_oh[QDEPTH-1:0], 1'b0};
                end
                2'b01: begin
                    q_count   <= q_count - (QCW)'(1);
                    q_full_q  <= 1'b0;
                    if (q_count == QCW'(1)) q_empty_q <= 1'b1;
                    tail_oh   <= {1'b0, tail_oh[QDEPTH:1]};
                end
                default: ;
            endcase
        end
    end

endmodule
