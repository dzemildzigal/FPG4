`timescale 1ns/1ps
// rec_axi_wr.sv
//
// THE RECORD WRITER TO DDR: one gradient record of twelve words becomes one AXI4 burst write at the record's own
// address in DDR (ADR-049).
//
// WHY THIS REPLACES THE FABRIC RECORD BUFFER. `engine_top` held `rec_mem`, 4,096 words of 64 bits, = 7.5 block RAMs
// (7 RAMB36 + 1 RAMB18), and the host read it word by word through AXI-Lite. ADR-049 says the state lives in DDR as
// fixed-stride records, and ADR-041 says the state streams from DDR. This block is the bridge: it takes the word
// stream the two `grad_rec` writers already make (`dwr_en`, `dwr_addr`, `dwr_data`), and writes each word to
// `base_addr + dwr_addr * 8` with an AXI4 write master.
//
// THE BURST IS ONE RECORD. `grad_rec` writes a record as twelve consecutive addresses (sixteen 48-bit values =
// 768 bits = 12 words). The writer counts twelve words per record, latches the record's byte address from the first
// word's `wr_addr`, buffers the twelve words, and issues one INCR burst of twelve 8-byte beats. A record that would
// cross a 4 KB boundary splits into two bursts at the boundary, because AXI forbids a burst that crosses it.
//
// TWO BUFFERS, PING-PONG. While the AXI side sends the record in one buffer, the writers can fill the other. A third
// record that arrives while both are still full is dropped and `ovf` sticks high, because a silently lost gradient is
// worse than a visible one; in the real schedule a record arrives at most once per eighteen clocks and a burst takes
// about fifteen, so two buffers are the whole margin.
//
// THE ADDRESS IS THE WORD INDEX FROM THE DESCRIPTOR. `base_addr` is the host-written DDR byte address of word 0; the
// records keep the layout their descriptors already declare (`rec_base`, `rec_stride`, `goff`), so the host and the
// future optimizer walker read them at the same addresses as before.
//
// NO ID, NO OUTSTANDING, ONE TRANSACTION AT A TIME. The slave is the processing system's HP port through an AXI4 to
// AXI3 protocol converter; the conversion is data-only (DATA_WIDTH 64, ADDR_WIDTH 32, ID_WIDTH 0). Ordering is
// therefore the FSM's own: AW, then the W beats, then the B response.

module rec_axi_wr
  import fpg4_pkg::*;
#(
    parameter int unsigned AW     = 32,       // word index width from the record writers (RAW)
    parameter int unsigned NWORD  = 12,       // words per gradient record (16 values of 48 bits)
    parameter int unsigned AXI_AW = 32        // byte address width on the AXI master
)(
    input  logic               clk,
    input  logic               clr,
    input  logic               start,         // one clock at the step start: latch `base_addr`
    input  logic [AXI_AW-1:0]  base_addr,     // DDR byte address of record word 0

    input  logic               wr_en,
    input  logic [AW-1:0]      wr_addr,
    input  logic [63:0]        wr_data,

    output logic [AXI_AW-1:0]  m_axi_awaddr,
    output logic [7:0]         m_axi_awlen,
    output logic [2:0]         m_axi_awsize,
    output logic [1:0]         m_axi_awburst,
    output logic               m_axi_awlock,
    output logic [3:0]         m_axi_awcache,
    output logic [2:0]         m_axi_awprot,
    output logic [3:0]         m_axi_awqos,
    output logic [3:0]         m_axi_awregion,
    output logic               m_axi_awvalid,
    input  logic               m_axi_awready,
    output logic [63:0]        m_axi_wdata,
    output logic [7:0]         m_axi_wstrb,
    output logic               m_axi_wlast,
    output logic               m_axi_wvalid,
    input  logic               m_axi_wready,
    input  logic [1:0]         m_axi_bresp,
    input  logic               m_axi_bvalid,
    output logic               m_axi_bready,

    output logic               busy,
    output logic               wr_stall,     // both buffers hold unsent records: the record writers pause
    output logic [31:0]        words,
    output logic [31:0]        bursts,
    output logic               ovf,           // sticky: a record arrived with both buffers full
    output logic               berr           // sticky: an AXI write response was not OKAY
);

    localparam int unsigned DEPTH = 32;       // two buffers of sixteen word slots (NWORD <= 16)

    // ------------------------------------------------------------------ the two record buffers
    logic [63:0]       wbuf [0:DEPTH-1];
    logic [1:0]        full_q;
    logic [AXI_AW-1:0] rec_addr_q [0:1];
    logic [AXI_AW-1:0] base_q;
    logic              wsel_q, rsel_q;
    logic [3:0]        wcnt_q;
    logic              drop_q;

    logic [AXI_AW-1:0] wr_byte;
    logic              wr_start_word, wr_last_word, wr_take;

    assign wr_byte       = base_q + AXI_AW'({wr_addr[AXI_AW-4:0], 3'b000});
    assign wr_start_word = (wcnt_q == 4'd0);
    assign wr_last_word  = (wcnt_q == 4'(NWORD - 1));
    // At word 0 the buffer must be free; for the remaining words `drop_q` remembers that decision.
    assign wr_take       = wr_start_word ? !full_q[wsel_q] : !drop_q;

    always_ff @(posedge clk) begin
        if (wr_en && wr_take) wbuf[{wsel_q, wcnt_q}] <= wr_data;
    end

    logic rec_commit;
    assign rec_commit = wr_en && wr_last_word && wr_take;

    always_ff @(posedge clk) begin
        if (clr) begin
            base_q      <= '0;
            wsel_q      <= 1'b0;
            wcnt_q      <= '0;
            drop_q      <= 1'b0;
            ovf         <= 1'b0;
            rec_addr_q[0] <= '0;
            rec_addr_q[1] <= '0;
        end else begin
            if (start) base_q <= base_addr;
            if (wr_en) begin
                if (wr_start_word) begin
                    drop_q <= full_q[wsel_q];
                    if (full_q[wsel_q]) ovf <= 1'b1;
                    rec_addr_q[wsel_q] <= wr_byte;
                end
                if (wr_last_word) begin
                    // A DROPPED RECORD DOES NOT ADVANCE THE WRITE BUFFER. Toggling `wsel_q` for a record that was
                    // never stored moved the writer to the OTHER slot while the reader still waited on the full one,
                    // and the reader then sat on an empty slot forever (tb_rec_axi_wr case 4 to 5).
                    if (!wr_take) ovf <= 1'b1;
                    else          wsel_q <= ~wsel_q;
                    wcnt_q <= 4'd0;
                    drop_q <= 1'b0;
                end else begin
                    wcnt_q <= wcnt_q + 4'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------ the AXI4 write master
    typedef enum logic [1:0] {B_IDLE, B_AW, B_W, B_B} bstate_e;
    bstate_e           bst_q;
    logic [AXI_AW-1:0] awaddr_q;
    logic [7:0]        beats_q;               // beats in the burst being issued
    logic [3:0]        bidx_q;                // word index inside the record
    logic [3:0]        bbeat_q;               // beat index inside the burst
    logic              last_burst_q;          // the burst that just finished carried the record's last word
    logic [31:0]       words_q, bursts_q;

    logic [12:0]       off13;
    logic [7:0]        first_beats;
    assign off13 = {1'b0, rec_addr_q[rsel_q][11:0]};
    assign first_beats = ((off13 + 13'(NWORD * 8)) > 13'd4096)
                         ? 8'((13'd4096 - off13) >> 3)
                         : 8'(NWORD);

    logic rec_release;
    assign rec_release = (bst_q == B_B) && m_axi_bvalid && last_burst_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            full_q <= 2'b00;
        end else begin
            if (rec_commit)  full_q[wsel_q] <= 1'b1;
            if (rec_release) full_q[rsel_q] <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            bst_q    <= B_IDLE;
            awaddr_q <= '0;
            beats_q  <= '0;
            bidx_q   <= '0;
            bbeat_q  <= '0;
            last_burst_q <= 1'b0;
            rsel_q   <= 1'b0;
            words_q  <= '0;
            bursts_q <= '0;
            berr     <= 1'b0;
        end else begin
            case (bst_q)
                B_IDLE: begin
                    if (full_q[rsel_q]) begin
                        awaddr_q <= rec_addr_q[rsel_q];
                        beats_q  <= first_beats;
                        bidx_q   <= 4'd0;
                        bbeat_q  <= 4'd0;
                        bst_q    <= B_AW;
                    end
                end
                B_AW: begin
                    if (m_axi_awready) begin
                        bursts_q <= bursts_q + 32'd1;
                        bst_q    <= B_W;
                    end
                end
                B_W: begin
                    if (m_axi_wready) begin
                        words_q <= words_q + 32'd1;
                        if (8'(bbeat_q) == (beats_q - 8'd1)) begin
                            // THIS BURST'S LAST BEAT. Every burst has its own B response before the next one, so the
                            // FSM goes to B_B either way; `last_burst_q` says whether the record is finished.
                            if (bidx_q == 4'(NWORD - 1)) begin
                                last_burst_q <= 1'b1;
                            end else begin
                                // the record crossed 4 KB: the rest goes in one more burst at the next boundary
                                last_burst_q <= 1'b0;
                                awaddr_q <= awaddr_q + AXI_AW'({beats_q, 3'b000});
                                bidx_q   <= bidx_q + 4'd1;
                                beats_q  <= 8'(NWORD) - (8'(bidx_q) + 8'd1);
                                bbeat_q  <= 4'd0;
                            end
                            bst_q <= B_B;
                        end else begin
                            bbeat_q <= bbeat_q + 4'd1;
                            bidx_q  <= bidx_q + 4'd1;
                        end
                    end
                end
                B_B: begin
                    if (m_axi_bvalid) begin
                        if (m_axi_bresp != 2'b00) berr <= 1'b1;
                        if (last_burst_q) begin
                            rsel_q <= ~rsel_q;
                            bst_q  <= B_IDLE;
                        end else begin
                            bst_q  <= B_AW;          // the remaining part of the split record
                        end
                    end
                end
                default: bst_q <= B_IDLE;
            endcase
        end
    end

    assign m_axi_awaddr   = awaddr_q;
    assign m_axi_awlen    = beats_q - 8'd1;
    assign m_axi_awsize   = 3'b011;           // 8 bytes a beat
    assign m_axi_awburst  = 2'b01;            // incrementing
    assign m_axi_awlock   = 1'b0;
    assign m_axi_awcache  = 4'b0011;          // the same value the DMA's own AXI master carries
    assign m_axi_awprot   = 3'b000;
    assign m_axi_awqos    = 4'b0000;
    assign m_axi_awregion = 4'b0000;
    assign m_axi_awvalid  = (bst_q == B_AW);
    assign m_axi_wdata    = wbuf[{rsel_q, bidx_q}];
    assign m_axi_wstrb    = 8'hFF;
    assign m_axi_wlast    = (bst_q == B_W) && (8'(bbeat_q) == (beats_q - 8'd1));
    assign m_axi_wvalid   = (bst_q == B_W);
    assign m_axi_bready   = (bst_q == B_B);

    assign busy     = (bst_q != B_IDLE) || (full_q != 2'b00) || (wcnt_q != 4'd0);
    // The writer slot is still full: the producer must not start the next record (mid-record the slot was free at
    // word 0 and cannot become full under the writer, so this is only seen at a record boundary).
    assign wr_stall = full_q[wsel_q];
    assign words    = words_q;
    assign bursts = bursts_q;

endmodule
