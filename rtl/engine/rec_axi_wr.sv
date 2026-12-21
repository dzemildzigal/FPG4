`timescale 1ns/1ps
// rec_axi_wr.sv
//
// THE RECORD WRITER TO DDR: one gradient record of twelve words becomes one AXI4 burst write at the record's own
// address in DDR (ADR-049).
//
// FOUR RECORD BUFFERS, PIPELINED AXI WRITE PATH. Word 0 of a record latches the record address, the twelve words
// fill one buffer, and a record that arrives while all four buffers are occupied is dropped and `ovf` sticks high.
// Four buffers hide the planner and AW latency so the W channel can stay busy on every clock. The path uses
// independent AW, W and B pointers:
//   * the planner turns each full record into one or two burst descriptors at a 4 KB boundary;
//   * the AW channel issues descriptors with up to four responses outstanding;
//   * the W channel streams the twelve beats without waiting for B;
//   * B responses retire independently and set `berr` on a non-OKAY response.
// A buffer becomes free after its last W beat, so record production can continue while responses are in flight.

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
    output logic               wr_stall,     // the target buffer is occupied at a record boundary
    output logic [31:0]        words,
    output logic [31:0]        bursts,
    output logic               ovf,           // sticky: a record arrived with both buffers full
    output logic               berr           // sticky: an AXI write response was not OKAY
);

    localparam int unsigned DEPTH = 64;       // four buffers of sixteen word slots (NWORD <= 16)
    localparam int unsigned DDEPTH = 8;       // burst descriptor ring (four records, at most two bursts each)

    // ------------------------------------------------------------------ the four record buffers
    logic [63:0]       wbuf [0:DEPTH-1];
    logic [3:0]        full_q;                // record ready for the burst planner
    logic [3:0]        busy_slot;             // record occupies a slot from commit until last W beat
    logic [AXI_AW-1:0] rec_addr_q [0:3];
    logic [AXI_AW-1:0] base_q;
    logic [1:0]        wsel_q;                // fill slot
    logic [3:0]        wcnt_q;
    logic              drop_q;

    logic [AXI_AW-1:0] wr_byte;
    logic              wr_start_word, wr_last_word, wr_take;
    logic              slot_free;

    assign wr_byte       = base_q + AXI_AW'({wr_addr[AXI_AW-4:0], 3'b000});
    assign wr_start_word = (wcnt_q == 4'd0);
    assign wr_last_word  = (wcnt_q == 4'(NWORD - 1));
    assign slot_free     = !busy_slot[wsel_q];
    assign wr_take       = wr_start_word ? slot_free : !drop_q;

    always_ff @(posedge clk) begin
        if (wr_en && wr_take) wbuf[{wsel_q, wcnt_q}] <= wr_data;
    end

    logic rec_commit;
    assign rec_commit = wr_en && wr_last_word && wr_take;

    // ------------------------------------------------------------------ burst descriptor ring
    // A descriptor is one AXI INCR burst. A record that crosses 4 KB produces two descriptors.
    logic [AXI_AW-1:0] desc_addr [0:DDEPTH-1];
    logic [4:0]        desc_len  [0:DDEPTH-1]; // beats in this burst
    logic [3:0]        desc_start[0:DDEPTH-1]; // word offset inside the record
    logic [1:0]        desc_slot [0:DDEPTH-1];
    logic              desc_last [0:DDEPTH-1]; // last burst of the record
    logic [3:0]        push_q, aw_q, wp_q;     // ring pointers, low bits index the ring
    logic              plan_split_q;
    logic [AXI_AW-1:0] plan_addr_q;
    logic [4:0]        plan_beats_q;
    logic [1:0]        plan_slot_q;
    logic [1:0]        pplan_q;

    logic [3:0]        pend_w;
    logic [3:0]        pend_aw;
    assign pend_w  = push_q - wp_q;
    assign pend_aw = push_q - aw_q;

    // split calculation for the record at pplan_q
    logic [12:0]       off13;
    logic [9:0]        page_beats;
    logic [4:0]        first_beats;
    always_comb begin
        off13 = {1'b0, rec_addr_q[pplan_q][11:0]};
        page_beats = 10'((13'd4096 - off13) >> 3);
        first_beats = 5'(NWORD);
        if (page_beats < 10'(NWORD)) first_beats = page_beats[4:0];
        if (first_beats == 5'd0) first_beats = 5'd1;
    end

    // ------------------------------------------------------------------ AW channel
    localparam logic [3:0] MAX_OUT = 4'd4;
    logic [3:0] b_out_q;
    logic [31:0] words_q, bursts_q;
    logic       aw_fire;
    logic       b_fire;

    assign aw_fire = m_axi_awvalid && m_axi_awready;
    assign b_fire  = m_axi_bvalid && m_axi_bready;
    assign m_axi_awvalid = (pend_aw != 4'd0) && (b_out_q < MAX_OUT);
    assign m_axi_awaddr  = desc_addr[aw_q[2:0]];
    assign m_axi_awlen   = 8'(desc_len[aw_q[2:0]]) - 8'd1;
    assign m_axi_awsize  = 3'b011;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;
    assign m_axi_awregion= 4'b0000;
    assign m_axi_bready  = 1'b1;

    // ------------------------------------------------------------------ W channel
    logic              w_active_q;
    logic [3:0]        wbeat_q;
    logic [1:0]        w_slot_q;
    logic [3:0]        w_start_q;
    logic [4:0]        w_len_q;
    logic              w_last_q;
    logic              w_fire;
    logic              w_last_fire;
    logic [3:0]        wp_next;
    assign wp_next = wp_q + 4'd1;

    assign m_axi_wvalid = w_active_q;
    assign m_axi_wdata  = wbuf[{w_slot_q, 4'(w_start_q + wbeat_q)}];
    assign m_axi_wstrb  = 8'hFF;
    assign m_axi_wlast  = w_active_q && (wbeat_q == 4'(w_len_q - 5'd1));
    assign w_fire       = m_axi_wvalid && m_axi_wready;
    assign w_last_fire  = w_fire && m_axi_wlast;

    // ------------------------------------------------------------------ storage/control update
    always_ff @(posedge clk) begin
        if (clr) begin
            base_q       <= '0;
            wsel_q       <= 2'd0;
            wcnt_q       <= '0;
            drop_q       <= 1'b0;
            ovf          <= 1'b0;
            berr         <= 1'b0;
            full_q       <= 4'b0000;
            busy_slot    <= 4'b0000;
            rec_addr_q[0] <= '0;
            rec_addr_q[1] <= '0;
            rec_addr_q[2] <= '0;
            rec_addr_q[3] <= '0;
            push_q       <= 4'd0;
            aw_q         <= 4'd0;
            wp_q         <= 4'd0;
            pplan_q      <= 2'd0;
            plan_split_q <= 1'b0;
            plan_addr_q  <= '0;
            plan_beats_q <= 5'd0;
            plan_slot_q  <= 2'd0;
            w_active_q   <= 1'b0;
            wbeat_q      <= 4'd0;
            w_slot_q     <= 2'd0;
            w_start_q    <= 4'd0;
            w_len_q      <= 5'd0;
            w_last_q     <= 1'b0;
            b_out_q      <= 4'd0;
            words_q      <= 32'd0;
            bursts_q     <= 32'd0;
        end else begin
            if (start) base_q <= base_addr;

            // ---- fill side
            if (wr_en) begin
                if (wr_start_word) begin
                    drop_q <= !slot_free;
                    if (!slot_free) ovf <= 1'b1;
                    else rec_addr_q[wsel_q] <= wr_byte;
                end
                if (wr_last_word) begin
                    if (!wr_take) ovf <= 1'b1;
                    else begin
                        full_q[wsel_q]    <= 1'b1;
                        busy_slot[wsel_q] <= 1'b1;
                        wsel_q            <= wsel_q + 2'd1;
                    end
                    wcnt_q <= 4'd0;
                    drop_q <= 1'b0;
                end else begin
                    wcnt_q <= wcnt_q + 4'd1;
                end
            end

            // ---- planner: turn one full record into one or two burst descriptors
            // Reserve room in the descriptor ring for both W and AW; W can run ahead of AW when
            // responses are in flight, and the ring must not overwrite an unissued AW descriptor.
            if (plan_split_q) begin
                if ((pend_w < 4'(DDEPTH)) && (pend_aw < 4'(DDEPTH))) begin
                    desc_addr[push_q[2:0]]  <= plan_addr_q;
                    desc_len[push_q[2:0]]   <= plan_beats_q;
                    desc_start[push_q[2:0]] <= 4'(NWORD) - 4'(plan_beats_q);
                    desc_slot[push_q[2:0]]  <= plan_slot_q;
                    desc_last[push_q[2:0]]  <= 1'b1;
                    push_q      <= push_q + 4'd1;
                    full_q[plan_slot_q] <= 1'b0;
                    pplan_q     <= pplan_q + 2'd1;
                    plan_split_q <= 1'b0;
                end
            end else if (full_q[pplan_q] && (pend_w < 4'(DDEPTH)) && (pend_aw < 4'(DDEPTH))) begin
                desc_addr[push_q[2:0]]  <= rec_addr_q[pplan_q];
                desc_len[push_q[2:0]]   <= first_beats;
                desc_start[push_q[2:0]] <= 4'd0;
                desc_slot[push_q[2:0]]  <= pplan_q;
                desc_last[push_q[2:0]]  <= (first_beats == 5'(NWORD));
                push_q <= push_q + 4'd1;
                if (first_beats == 5'(NWORD)) begin
                    full_q[pplan_q] <= 1'b0;
                    pplan_q <= pplan_q + 2'd1;
                end else begin
                    plan_split_q <= 1'b1;
                    plan_addr_q  <= rec_addr_q[pplan_q] + AXI_AW'({first_beats, 3'b000});
                    plan_beats_q <= 5'(NWORD) - first_beats;
                    plan_slot_q  <= pplan_q;
                end
            end

            // ---- AW handshake and B responses
            if (aw_fire) begin
                aw_q     <= aw_q + 4'd1;
                bursts_q <= bursts_q + 32'd1;
            end
            case ({aw_fire, b_fire})
                2'b10: b_out_q <= b_out_q + 4'd1;
                2'b01: b_out_q <= b_out_q - 4'd1;
                default: ;
            endcase
            if (b_fire && (m_axi_bresp != 2'b00)) berr <= 1'b1;

            // ---- W channel: stream beats with no idle clock between ready descriptors
            if (w_active_q) begin
                if (w_fire) begin
                    words_q <= words_q + 32'd1;
                    if (m_axi_wlast) begin
                        wp_q <= wp_next;
                        if (w_last_q) busy_slot[w_slot_q] <= 1'b0;
                        // Start the next descriptor on the same edge when it is already pushed and
                        // its AW is done or fires on this edge.
                        if ((aw_q != wp_next) || aw_fire) begin
                            w_active_q <= 1'b1;
                            wbeat_q    <= 4'd0;
                            w_slot_q   <= desc_slot[wp_next[2:0]];
                            w_start_q  <= desc_start[wp_next[2:0]];
                            w_len_q    <= desc_len[wp_next[2:0]];
                            w_last_q   <= desc_last[wp_next[2:0]];
                        end else begin
                            w_active_q <= 1'b0;
                            wbeat_q    <= 4'd0;
                        end
                    end else begin
                        wbeat_q <= wbeat_q + 4'd1;
                    end
                end
            end else if (wp_q != push_q) begin
                w_active_q <= 1'b1;
                wbeat_q    <= 4'd0;
                w_slot_q   <= desc_slot[wp_q[2:0]];
                w_start_q  <= desc_start[wp_q[2:0]];
                w_len_q    <= desc_len[wp_q[2:0]];
                w_last_q   <= desc_last[wp_q[2:0]];
            end
        end
    end

    assign busy     = (busy_slot != 4'b0000) || (full_q != 4'b0000) || (wcnt_q != 4'd0) ||
                      (pend_w != 4'd0) || (plan_split_q) || (b_out_q != 4'd0);
    assign wr_stall = (wcnt_q == 4'd0) && busy_slot[wsel_q];
    assign words    = words_q;
    assign bursts   = bursts_q;

endmodule
