`timescale 1ns/1ps
// rec_axi_rd.sv
//
// STREAMED RECORD READER FROM DDR WITH PING-PONG BRAM SLOTS.
//
// The optimizer reads one record per weight block. A record is NWORD consecutive 64-bit words at
// byte address base + rec*stride. This block reads records ahead of the optimizer and stores them in
// NSLOT buffers in one simple dual-port block RAM. The read side of the RAM presents the oldest full
// record to the optimizer while the AXI side fills the next slots.
//
// The AXI read channel runs several bursts in flight:
//   * every record is one AXI INCR burst, or more bursts when it crosses a 4 KB page or MAX_BURST;
//   * a three-stage planner computes each burst without a long combinational path;
//   * an 8-entry AR descriptor FIFO keeps the AR channel valid while the planner works ahead;
//   * the R channel writes beats in arrival order; one ID gives ordered responses;
//   * reserved slots cap the number of records in flight, so the R channel never overruns the RAM.

module rec_axi_rd
  import fpg4_pkg::*;
#(
    parameter int unsigned NWORD     = 32,  // 64-bit words per record
    parameter int unsigned AXI_AW    = 32,  // byte address width
    parameter int unsigned NSLOT     = 4,   // number of record slots in the read buffer
    parameter int unsigned MAX_BURST = 64,  // beats per AXI burst, <= 256
    parameter int unsigned MAX_OUT   = 8    // maximum bursts in flight
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [AXI_AW-1:0]    base_addr,   // byte address of record 0
    input  logic [AXI_AW-1:0]    stride,      // byte distance between records
    input  logic [31:0]          nrec,        // records to read

    // Consumer word port: rd_data is the RAM output registered from rd_idx on the previous clock.
    input  logic [$clog2(NWORD)-1:0] rd_idx,
    output logic [63:0]          rd_data,
    output logic                 rec_valid,
    input  logic                 take,

    output logic                 busy,
    output logic                 done,
    output logic                 err,          // sticky: non-OKAY read response
    output logic [31:0]          beats,
    output logic [31:0]          bursts,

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

    localparam int unsigned SW   = $clog2(NSLOT);
    localparam int unsigned IW   = $clog2(NWORD);
    localparam int unsigned AFD  = 8;                 // AR descriptor FIFO depth
    localparam int unsigned AFW  = $clog2(AFD);
    localparam int unsigned DD   = (MAX_OUT < 8) ? 8 : MAX_OUT;
    localparam int unsigned DW   = $clog2(DD);
    localparam int unsigned MEMD = NSLOT * NWORD;
    localparam int unsigned MAW  = $clog2(MEMD);

    // ------------------------------------------------------------------ record storage
    (* ram_style = "block" *) logic [63:0] mem [0:MEMD-1];
    logic [63:0] rd_data_q;
    logic [AXI_AW-1:0] stride_q;

    // ------------------------------------------------------------------ slot accounting
    logic [SW:0] reserved_q;    // slots reserved by the planner, not taken yet
    logic [SW:0] full_q;        // full slots waiting for the consumer
    logic [SW-1:0] rptr_q;      // slot presented to the consumer
    logic [SW-1:0] fill_slot_q; // slot the R channel is filling
    logic [IW-1:0] wcnt_q;      // word index inside the filling record

    // ------------------------------------------------------------------ record walk state
    logic [AXI_AW-1:0] rec_addr_q; // byte address of the next record
    logic [31:0]       issue_rec_q;
    logic [31:0]       nrec_q;
    logic              plan_active_q;
    logic [AXI_AW-1:0] plan_addr_q;
    logic [IW:0]       plan_rem_q;

    logic              active_q, done_q, err_q;
    logic [31:0]       beats_q, bursts_q;

    // ------------------------------------------------------------------ three-stage burst planner (PL_PAGE folded into PL_IDLE)
    typedef enum logic [1:0] {PL_IDLE, PL_LEN, PL_PUSH} pl_state_t;
    pl_state_t pl_q;
    logic [AXI_AW-1:0] p_addr_q;
    logic [IW:0]       p_rem_q;
    logic              p_first_q;
    logic [9:0]        p_page_q;
    logic [7:0]        p_len_q;

    // ------------------------------------------------------------------ AR descriptor FIFO
    logic [AXI_AW-1:0] af_addr [0:AFD-1];
    logic [7:0]        af_len  [0:AFD-1]; // AXI arlen = beats - 1
    logic              af_last [0:AFD-1]; // burst completes a record
    logic [AFW:0]      af_wp, af_rp, af_count;
    logic              pl_push;
    logic              pl_first_push;

    // ------------------------------------------------------------------ response descriptor queue
    logic d_last [0:DD-1];
    logic [DW:0] d_wp, d_rp, d_count;
    logic ar_fire, r_fire, r_last_fire, take_fire, rec_done_r;
    logic d_push, d_pop;

    // ------------------------------------------------------------------ planner inputs
    logic [AXI_AW-1:0] cur_addr_c;
    logic [IW:0]       cur_rem_c;
    logic              cur_first_c;
    logic              can_start_c;
    logic [12:0]       page_left_c;
    logic [15:0]       len_stage_c;
    logic              complete_c;
    logic [4:0]        total_bursts_c;

    always_comb begin
        cur_first_c = !plan_active_q;
        cur_addr_c  = plan_active_q ? plan_addr_q : rec_addr_q;
        cur_rem_c   = plan_active_q ? plan_rem_q : (IW+1)'(NWORD);
        page_left_c = 13'd4096 - {1'b0, cur_addr_c[11:0]};

        len_stage_c = 16'(MAX_BURST);
        if (16'(p_rem_q) < len_stage_c)  len_stage_c = 16'(p_rem_q);
        if (16'(p_page_q) < len_stage_c) len_stage_c = 16'(p_page_q);
        if (len_stage_c == 16'd0)        len_stage_c = 16'd1;
        complete_c = (16'(p_rem_q) == 16'(p_len_q));

        total_bursts_c = 5'(d_count) + 5'(af_count);
        can_start_c = active_q && (pl_q == PL_IDLE) &&
                      (af_count < (AFW+1)'(AFD)) &&
                      (total_bursts_c < 5'(MAX_OUT)) &&
                      (plan_active_q ||
                       ((issue_rec_q < nrec_q) && (reserved_q < (SW+1)'(NSLOT))));
    end

    assign pl_push       = (pl_q == PL_PUSH);
    assign pl_first_push = pl_push && p_first_q;

    assign m_axi_arvalid  = active_q && (af_count != '0);
    assign m_axi_araddr   = af_addr[af_rp[AFW-1:0]];
    assign m_axi_arlen    = af_len[af_rp[AFW-1:0]];
    assign m_axi_arsize   = 3'b011;
    assign m_axi_arburst  = 2'b01;
    assign m_axi_arlock   = 1'b0;
    assign m_axi_arcache  = 4'b0011;
    assign m_axi_arprot   = 3'b000;
    assign m_axi_arqos    = 4'b0000;
    assign m_axi_arregion = 4'b0000;

    assign m_axi_rready = active_q;

    assign ar_fire     = m_axi_arvalid && m_axi_arready;
    assign r_fire      = m_axi_rvalid && m_axi_rready;
    assign r_last_fire = r_fire && m_axi_rlast;
    assign d_push      = ar_fire;
    assign d_pop       = r_last_fire && (d_count != '0);
    assign rec_done_r  = d_pop && d_last[d_rp[DW-1:0]];

    assign rec_valid = (full_q != '0);
    assign take_fire = take && rec_valid;

    // ------------------------------------------------------------------ block RAM port A: write beats
    wire [MAW-1:0] waddr_c = MAW'(fill_slot_q) * MAW'(NWORD) + MAW'(wcnt_q);
    always_ff @(posedge clk) begin
        if (r_fire) mem[waddr_c] <= m_axi_rdata;
    end

    // ------------------------------------------------------------------ block RAM port B: consumer word
    wire [MAW-1:0] raddr_c = MAW'(rptr_q) * MAW'(NWORD) + MAW'(rd_idx);
    always_ff @(posedge clk) begin
        rd_data_q <= mem[raddr_c];
    end
    assign rd_data = rd_data_q;

    // ------------------------------------------------------------------ control
    always_ff @(posedge clk) begin
        if (clr) begin
            active_q      <= 1'b0;
            done_q        <= 1'b0;
            err_q         <= 1'b0;
            stride_q      <= '0;
            nrec_q        <= 32'd0;
            rec_addr_q    <= '0;
            issue_rec_q   <= 32'd0;
            plan_active_q <= 1'b0;
            plan_addr_q   <= '0;
            plan_rem_q    <= '0;
            pl_q          <= PL_IDLE;
            p_addr_q      <= '0;
            p_rem_q       <= '0;
            p_first_q     <= 1'b0;
            p_page_q      <= '0;
            p_len_q       <= '0;
            reserved_q    <= '0;
            full_q        <= '0;
            rptr_q        <= '0;
            fill_slot_q   <= '0;
            wcnt_q        <= '0;
            af_wp         <= '0;
            af_rp         <= '0;
            af_count      <= '0;
            d_wp          <= '0;
            d_rp          <= '0;
            d_count       <= '0;
            beats_q       <= 32'd0;
            bursts_q      <= 32'd0;
            for (int i = 0; i < AFD; i++) begin
                af_addr[i] <= '0;
                af_len[i]  <= 8'd0;
                af_last[i] <= 1'b0;
            end
            for (int i = 0; i < DD; i++) d_last[i] <= 1'b0;
        end else begin
            done_q <= 1'b0;

            if (start && !active_q) begin
                err_q         <= 1'b0;
                stride_q      <= stride;
                nrec_q        <= nrec;
                rec_addr_q    <= base_addr;
                issue_rec_q   <= 32'd0;
                plan_active_q <= 1'b0;
                plan_addr_q   <= '0;
                plan_rem_q    <= '0;
                pl_q          <= PL_IDLE;
                p_addr_q      <= '0;
                p_rem_q       <= '0;
                p_first_q     <= 1'b0;
                p_page_q      <= '0;
                p_len_q       <= '0;
                reserved_q    <= '0;
                full_q        <= '0;
                rptr_q        <= '0;
                fill_slot_q   <= '0;
                wcnt_q        <= '0;
                af_wp         <= '0;
                af_rp         <= '0;
                af_count      <= '0;
                d_wp          <= '0;
                d_rp          <= '0;
                d_count       <= '0;
                beats_q       <= 32'd0;
                bursts_q      <= 32'd0;
                if (nrec == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    active_q <= 1'b1;
                end
            end else if (active_q) begin
                // ---- three-stage planner: PL_PAGE is folded into PL_IDLE
                case (pl_q)
                    PL_IDLE: begin
                        if (can_start_c) begin
                            p_addr_q  <= cur_addr_c;
                            p_rem_q   <= cur_rem_c;
                            p_first_q <= cur_first_c;
                            p_page_q  <= page_left_c[12:3];
                            pl_q      <= PL_LEN;
                        end
                    end
                    PL_LEN: begin
                        p_len_q <= len_stage_c[7:0];
                        pl_q    <= PL_PUSH;
                    end
                    PL_PUSH: begin
                        af_addr[af_wp[AFW-1:0]] <= p_addr_q;
                        af_len[af_wp[AFW-1:0]]  <= 8'(p_len_q) - 8'd1;
                        af_last[af_wp[AFW-1:0]] <= complete_c;
                        af_wp <= af_wp + (AFW+1)'(1);

                        if (complete_c) begin
                            plan_active_q <= 1'b0;
                            issue_rec_q   <= issue_rec_q + 32'd1;
                            rec_addr_q    <= rec_addr_q + stride_q;
                        end else begin
                            plan_active_q <= 1'b1;
                            plan_addr_q   <= p_addr_q + (AXI_AW'(p_len_q) << 3);
                            plan_rem_q    <= p_rem_q - (IW+1)'(p_len_q);
                        end
                        pl_q <= PL_IDLE;
                    end
                    default: pl_q <= PL_IDLE;
                endcase

                // ---- AR handshake: move descriptor into the response queue
                if (ar_fire) begin
                    bursts_q <= bursts_q + 32'd1;
                    d_last[d_wp[DW-1:0]] <= af_last[af_rp[AFW-1:0]];
                    d_wp   <= d_wp + (DW+1)'(1);
                    af_rp  <= af_rp + (AFW+1)'(1);
                end

                // ---- R beat: store into the current fill slot
                if (r_fire) begin
                    beats_q <= beats_q + 32'd1;
                    if (m_axi_rresp != 2'b00) err_q <= 1'b1;
                    if (m_axi_rlast) begin
                        if (d_count != '0 && d_last[d_rp[DW-1:0]]) begin
                            wcnt_q      <= '0;
                            fill_slot_q <= fill_slot_q + (SW)'(1);
                        end else begin
                            wcnt_q <= wcnt_q + (IW)'(1);
                        end
                    end else begin
                        wcnt_q <= wcnt_q + (IW)'(1);
                    end
                end

                // ---- AR descriptor FIFO occupancy
                case ({pl_push, ar_fire})
                    2'b10: af_count <= af_count + (AFW+1)'(1);
                    2'b01: af_count <= af_count - (AFW+1)'(1);
                    default: ;
                endcase

                // ---- response descriptor queue pointers
                if (d_pop) d_rp <= d_rp + (DW+1)'(1);
                case ({d_push, d_pop})
                    2'b10: d_count <= d_count + (DW+1)'(1);
                    2'b01: d_count <= d_count - (DW+1)'(1);
                    default: ;
                endcase

                // ---- slot occupancy: reserve on the first planned burst, release on take
                if (take_fire) rptr_q <= rptr_q + (SW)'(1);
                case ({pl_first_push, take_fire})
                    2'b10: reserved_q <= reserved_q + (SW+1)'(1);
                    2'b01: reserved_q <= reserved_q - (SW+1)'(1);
                    default: ;
                endcase
                case ({rec_done_r, take_fire})
                    2'b10: full_q <= full_q + (SW+1)'(1);
                    2'b01: full_q <= full_q - (SW+1)'(1);
                    default: ;
                endcase

                // ---- completion: all records planned, issued, returned, and taken
                if ((issue_rec_q == nrec_q) && (reserved_q == '0) &&
                    (d_count == '0) && (af_count == '0) &&
                    (pl_q == PL_IDLE) && !plan_active_q) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end
            end
        end
    end

    assign busy   = active_q;
    assign done   = done_q;
    assign err    = err_q;
    assign beats  = beats_q;
    assign bursts = bursts_q;

endmodule
