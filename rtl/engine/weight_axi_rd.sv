// weight_axi_rd.sv
//
// The AXI4 read master that streams packed weight groups from DDR into the fabric (docs/rtl-plan.md 5.191.5).
//
// One master reads one contiguous byte range as a stream of 64-bit beats. It starts at a byte address, takes a beat
// count, and splits the range into INCR bursts of at most MAX_BURST beats that never cross a 4 KB boundary. Up to
// OUTSTANDING bursts may be in flight at once. All bursts use one ID and one outstanding response stream, so AXI
// returns the beats in order and the master needs no reorder buffer.
//
// The data path is a pass-through: `rvalid` is `beat_valid`, `rready` is `beat_ready` while the transfer is active.
// Backpressure from the unpacker or lane window therefore stalls the read channel directly and never drops a beat.
// `err` sticks high if any R response is not OKAY.
//
// Address arithmetic has no multiply: a burst of L beats advances the address by L << 3.
`timescale 1ns/1ps

module weight_axi_rd
  import fpg4_pkg::*;
#(
    parameter int unsigned AXI_AW     = 32,
    parameter int unsigned MAX_BURST  = 16,
    parameter int unsigned OUTSTANDING = 4
)(
    input  logic               clk,
    input  logic               clr,

    input  logic               start,
    input  logic [AXI_AW-1:0]  base_addr,
    input  logic [31:0]        n_beats,

    output logic               beat_valid,
    input  logic               beat_ready,
    output logic [63:0]        beat_data,
    output logic               beat_last,

    output logic               busy,
    output logic               done,
    output logic [31:0]        beats,
    output logic [31:0]        bursts,
    output logic               err,

    // ---- AXI4 read master
    output logic [AXI_AW-1:0]  m_axi_araddr,
    output logic [7:0]         m_axi_arlen,
    output logic [2:0]         m_axi_arsize,
    output logic [1:0]         m_axi_arburst,
    output logic               m_axi_arlock,
    output logic [3:0]         m_axi_arcache,
    output logic [2:0]         m_axi_arprot,
    output logic [3:0]         m_axi_arqos,
    output logic [3:0]         m_axi_arregion,
    output logic               m_axi_arvalid,
    input  logic               m_axi_arready,
    input  logic [63:0]        m_axi_rdata,
    input  logic [1:0]         m_axi_rresp,
    input  logic               m_axi_rlast,
    input  logic               m_axi_rvalid,
    output logic               m_axi_rready
);

    logic               active_q, done_q, err_q;
    logic [AXI_AW-1:0]  addr_q;
    logic [AXI_AW-1:0]  araddr_q;
    logic [7:0]         arlen_q;
    logic               arvalid_q;
    logic [15:0]        issue_left_q;
    logic [31:0]        total_q;
    logic [31:0]        recv_q;
    logic [31:0]        bursts_q;
    localparam int unsigned OW = $clog2(OUTSTANDING + 2);
    logic [OW-1:0]      out_q;

    // Burst length for the next AR: min(MAX_BURST, beats left to issue, beats to the 4 KB page end).
    logic [12:0]        page_left;
    logic [9:0]         beats_4k;
    logic [6:0]         len_c;
    always_comb begin
        page_left = 13'd4096 - {1'b0, addr_q[11:0]};
        beats_4k  = page_left[12:3];
        len_c     = 7'(MAX_BURST);
        if (issue_left_q < 16'(len_c)) len_c = issue_left_q[6:0];
        if (beats_4k < 10'(len_c))     len_c = beats_4k[6:0];
        if (len_c == 7'd0)             len_c = 7'd1;
    end

    assign beat_valid = active_q && m_axi_rvalid;
    assign beat_data  = m_axi_rdata;
    assign beat_last  = beat_valid && ((recv_q + 32'd1) == total_q);
    assign m_axi_rready = active_q && beat_ready;

    wire ar_hs = arvalid_q && m_axi_arready;
    wire rl_hs = m_axi_rvalid && m_axi_rready && m_axi_rlast;

    assign busy   = active_q;
    assign done   = done_q;
    assign beats  = recv_q;
    assign bursts = bursts_q;
    assign err    = err_q;

    assign m_axi_araddr   = araddr_q;
    assign m_axi_arlen    = arlen_q;
    assign m_axi_arsize   = 3'b011;          // 8 bytes per beat
    assign m_axi_arburst  = 2'b01;           // INCR
    assign m_axi_arlock   = 1'b0;
    assign m_axi_arcache  = 4'b0011;
    assign m_axi_arprot   = 3'b000;
    assign m_axi_arqos    = 4'b0000;
    assign m_axi_arregion = 4'b0000;
    assign m_axi_arvalid  = arvalid_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            active_q     <= 1'b0;
            done_q       <= 1'b0;
            err_q        <= 1'b0;
            addr_q       <= '0;
            araddr_q     <= '0;
            arlen_q      <= 8'd0;
            arvalid_q    <= 1'b0;
            issue_left_q <= 32'd0;
            total_q      <= 32'd0;
            recv_q       <= 32'd0;
            bursts_q     <= 32'd0;
            out_q        <= '0;
        end else begin
            done_q <= 1'b0;

            if (start && !active_q) begin
                if (n_beats == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                    err_q    <= 1'b0;
                    recv_q   <= 32'd0;
                    bursts_q <= 32'd0;
                    out_q    <= '0;
                end else begin
                    active_q     <= 1'b1;
                    err_q        <= 1'b0;
                    addr_q       <= base_addr;
                    issue_left_q <= n_beats[15:0];
                    total_q      <= n_beats;
                    recv_q       <= 32'd0;
                    bursts_q     <= 32'd0;
                    out_q        <= '0;
                    arvalid_q    <= 1'b0;
                end
            end else if (active_q) begin
                // ---------------------------------------------------------------- AR side
                if (arvalid_q) begin
                    if (m_axi_arready) begin
                        arvalid_q    <= 1'b0;
                        bursts_q     <= bursts_q + 32'd1;
                        issue_left_q <= issue_left_q - (16'(arlen_q) + 16'd1);
                        // L = arlen + 1; byte step = L << 3, no multiply.
                        addr_q <= addr_q + AXI_AW'({arlen_q, 3'b000}) + AXI_AW'(8);
                    end
                end else if ((issue_left_q != 16'd0) && (int'(out_q) < OUTSTANDING)) begin
                    arvalid_q <= 1'b1;
                    araddr_q  <= addr_q;
                    arlen_q   <= 8'(len_c) - 8'd1;
                end

                // ---------------------------------------------------------------- R side
                if (m_axi_rvalid && m_axi_rready) begin
                    recv_q <= recv_q + 32'd1;
                    if (m_axi_rresp != 2'b00) err_q <= 1'b1;
                    // The last response of the last burst closes the transfer. This does not
                    // depend on the diagnostic recv/total counters, so synthesis drops them when
                    // beats and beat_last are unconnected.
                    if (m_axi_rlast && (out_q == OW'(1)) && (issue_left_q == 16'd0) && !arvalid_q) begin
                        active_q  <= 1'b0;
                        done_q    <= 1'b1;
                        arvalid_q <= 1'b0;
                    end
                end

                // Outstanding burst count. An AR handshake and an R last beat can occur on
                // the same clock. Handle both together so neither update hides the other.
                case ({ar_hs, rl_hs})
                    2'b10: out_q <= out_q + OW'(1);
                    2'b01: out_q <= out_q - OW'(1);
                    default: ;
                endcase
            end
        end
    end

endmodule
