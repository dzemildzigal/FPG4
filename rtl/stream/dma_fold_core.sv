// dma_fold_core.sv
//
// The two AXI4-MM stream masters that replace the Xilinx AXI DMA IP block.
//
// ONE READ MASTER (M_AXI_MM2S -> M_AXIS_MM2S):
//   It reads a contiguous 64-bit-beat range from DDR into a 64-entry FIFO and presents the beats as an
//   AXI4-Stream to the engine's activation front end. It issues up to four INCR bursts in flight, each up to
//   64 beats and never crossing a 4 KB page.
//
// ONE WRITE MASTER (S_AXIS_S2MM <- M_AXI_S2MM):
//   It takes the engine's result stream into a 64-entry FIFO and writes the beats to DDR as INCR bursts of up
//   to 64 beats. It keeps up to four bursts outstanding and splits at 4 KB boundaries.
//
// Both sides of the DDR boundary are AXI4-MM. The AXI4-Stream pins are the internal PL stream to/from the
// engine. The host configures the two transfers through the AXI4-Lite register map below.
//
// REGISTER MAP (offsets from the 0x40400000 AXI-Lite base):
//   0x00 CTRL      W  bit0 start read, bit1 start write
//   0x04 STATUS    R  [0] act_busy [1] act_done [2] act_err [3] res_busy [4] res_done [5] res_err
//                     [6] act_fifo_empty [7] act_fifo_full [8] res_fifo_empty [9] res_fifo_full
//                     [23:16] act_fifo_count [31:24] res_fifo_count
//   0x08 ACT_BASE  R/W byte address of the first activation beat
//   0x0C ACT_BEATS R/W number of 64-bit beats to read
//   0x10 RES_BASE  R/W byte address of the first result beat
//   0x14 RES_BEATS R/W number of 64-bit beats to write
//   0x18 ACT_RECV  R  beats received from DDR
//   0x1C RES_SENT  R  beats written to DDR
//   0x20 ACT_BURSTS R bursts requested
//   0x24 RES_BURSTS R bursts requested
//   0x28 ACT_DONE_BEATS R same as ACT_RECV (stable after done)
//   0x2C RES_DONE_BEATS R same as RES_SENT (stable after done)
`timescale 1ns/1ps

module dma_fold_core (
    input  logic        clk,
    input  logic        rst_n,

    // ---- AXI4-Lite slave
    input  logic [11:0] s_axi_lite_awaddr,
    input  logic [2:0]  s_axi_lite_awprot,
    input  logic        s_axi_lite_awvalid,
    output logic        s_axi_lite_awready,
    input  logic [31:0] s_axi_lite_wdata,
    input  logic [3:0]  s_axi_lite_wstrb,
    input  logic        s_axi_lite_wvalid,
    output logic        s_axi_lite_wready,
    output logic [1:0]  s_axi_lite_bresp,
    output logic        s_axi_lite_bvalid,
    input  logic        s_axi_lite_bready,
    input  logic [11:0] s_axi_lite_araddr,
    input  logic [2:0]  s_axi_lite_arprot,
    input  logic        s_axi_lite_arvalid,
    output logic        s_axi_lite_arready,
    output logic [31:0] s_axi_lite_rdata,
    output logic [1:0]  s_axi_lite_rresp,
    output logic        s_axi_lite_rvalid,
    input  logic        s_axi_lite_rready,

    // ---- AXI4 read master: M_AXI_MM2S (64-bit, INCR, up to 64 beats)
    output logic [31:0] m_axi_mm2s_araddr,
    output logic [7:0]  m_axi_mm2s_arlen,
    output logic [2:0]  m_axi_mm2s_arsize,
    output logic [1:0]  m_axi_mm2s_arburst,
    output logic        m_axi_mm2s_arlock,
    output logic [3:0]  m_axi_mm2s_arcache,
    output logic [2:0]  m_axi_mm2s_arprot,
    output logic [3:0]  m_axi_mm2s_arqos,
    output logic [3:0]  m_axi_mm2s_arregion,
    output logic        m_axi_mm2s_arvalid,
    input  logic        m_axi_mm2s_arready,
    input  logic [63:0] m_axi_mm2s_rdata,
    input  logic [1:0]  m_axi_mm2s_rresp,
    input  logic        m_axi_mm2s_rlast,
    input  logic        m_axi_mm2s_rvalid,
    output logic        m_axi_mm2s_rready,

    // ---- AXI4 write master: M_AXI_S2MM (64-bit, INCR, up to 64 beats)
    output logic [31:0] m_axi_s2mm_awaddr,
    output logic [7:0]  m_axi_s2mm_awlen,
    output logic [2:0]  m_axi_s2mm_awsize,
    output logic [1:0]  m_axi_s2mm_awburst,
    output logic        m_axi_s2mm_awlock,
    output logic [3:0]  m_axi_s2mm_awcache,
    output logic [2:0]  m_axi_s2mm_awprot,
    output logic [3:0]  m_axi_s2mm_awqos,
    output logic [3:0]  m_axi_s2mm_awregion,
    output logic        m_axi_s2mm_awvalid,
    input  logic        m_axi_s2mm_awready,
    output logic [63:0] m_axi_s2mm_wdata,
    output logic [7:0]  m_axi_s2mm_wstrb,
    output logic        m_axi_s2mm_wlast,
    output logic        m_axi_s2mm_wvalid,
    input  logic        m_axi_s2mm_wready,
    input  logic [1:0]  m_axi_s2mm_bresp,
    input  logic        m_axi_s2mm_bvalid,
    output logic        m_axi_s2mm_bready,

    // ---- AXI4-Stream master to the engine's input front end
    output logic [63:0] m_axis_mm2s_tdata,
    output logic        m_axis_mm2s_tvalid,
    input  logic        m_axis_mm2s_tready,
    output logic        m_axis_mm2s_tlast,
    output logic [7:0]  m_axis_mm2s_tkeep,

    // ---- AXI4-Stream slave from the engine's result output
    input  logic [63:0] s_axis_s2mm_tdata,
    input  logic        s_axis_s2mm_tvalid,
    output logic        s_axis_s2mm_tready,
    input  logic        s_axis_s2mm_tlast
);

    localparam logic [5:0] FIFO_DEPTH = 6'd64;
    localparam logic [7:0] MAX_BURST  = 8'd64;

    // ------------------------------------------------------------------ AXI4-Lite slave
    logic        aw_held, w_held, bvalid_q;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;
    wire         do_write = aw_held && w_held;
    logic        rvalid_q;
    logic [11:0] ar_addr_q;

    assign s_axi_lite_awready = !aw_held && !bvalid_q;
    assign s_axi_lite_wready  = !w_held  && !bvalid_q;
    assign s_axi_lite_bvalid  = bvalid_q;
    assign s_axi_lite_bresp   = 2'b00;
    assign s_axi_lite_arready = !rvalid_q;
    assign s_axi_lite_rvalid  = rvalid_q;
    assign s_axi_lite_rresp   = 2'b00;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_held   <= 1'b0;
            w_held    <= 1'b0;
            bvalid_q  <= 1'b0;
            aw_addr_q <= 12'd0;
            w_data_q  <= 32'd0;
            w_strb_q  <= 4'd0;
            rvalid_q  <= 1'b0;
            ar_addr_q <= 12'd0;
        end else begin
            if (s_axi_lite_awvalid && s_axi_lite_awready) begin
                aw_held   <= 1'b1;
                aw_addr_q <= s_axi_lite_awaddr;
            end
            if (s_axi_lite_wvalid && s_axi_lite_wready) begin
                w_held   <= 1'b1;
                w_data_q <= s_axi_lite_wdata;
                w_strb_q <= s_axi_lite_wstrb;
            end
            if (do_write) begin
                aw_held  <= 1'b0;
                w_held   <= 1'b0;
                bvalid_q <= 1'b1;
            end else if (bvalid_q && s_axi_lite_bready) begin
                bvalid_q <= 1'b0;
            end

            if (s_axi_lite_arvalid && s_axi_lite_arready) begin
                ar_addr_q <= s_axi_lite_araddr;
                rvalid_q  <= 1'b1;
            end else if (rvalid_q && s_axi_lite_rready) begin
                rvalid_q <= 1'b0;
            end
        end
    end

    // register storage
    logic [31:0] act_base_q, act_beats_q, res_base_q, res_beats_q;

    wire start_act = do_write && (aw_addr_q[11:2] == 10'd0) && w_data_q[0];
    wire start_res = do_write && (aw_addr_q[11:2] == 10'd0) && w_data_q[1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_base_q  <= 32'd0;
            act_beats_q <= 32'd0;
            res_base_q  <= 32'd0;
            res_beats_q <= 32'd0;
        end else if (do_write) begin
            case (aw_addr_q[11:2])
                10'd2: act_base_q  <= w_data_q;
                10'd3: act_beats_q <= w_data_q;
                10'd4: res_base_q  <= w_data_q;
                10'd5: res_beats_q <= w_data_q;
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------ activation read master and FIFO
    (* ram_style = "distributed" *) logic [63:0] afifo_mem [0:63];
    (* ram_style = "distributed" *) logic        afifo_last[0:63];
    logic [5:0]  afifo_wptr, afifo_rptr;
    logic [6:0]  afifo_count;

    logic        act_active_q, act_done_q, act_err_q;
    logic [31:0] act_addr_q, act_issue_left_q, act_total_q, act_recv_q;
    logic [15:0] act_bursts_q;
    logic [3:0]  act_out_q;
    logic        act_arvalid_q;
    logic [31:0] act_araddr_q;
    logic [7:0]  act_arlen_q;

    logic [12:0] act_page_left;
    logic [9:0]  act_beats4k;
    logic [7:0]  act_len_c;
    always_comb begin
        act_page_left = 13'd4096 - {1'b0, act_addr_q[11:0]};
        act_beats4k   = act_page_left[12:3];
        act_len_c     = MAX_BURST;
        if (act_issue_left_q < {24'd0, MAX_BURST})
            act_len_c = act_issue_left_q[7:0];
        if (act_beats4k < {2'b00, act_len_c})
            act_len_c = act_beats4k[7:0];
        if (act_len_c == 8'd0)
            act_len_c = 8'd1;
    end

    wire afifo_full  = (afifo_count == 7'd64);
    wire afifo_empty = (afifo_count == 7'd0);
    assign m_axi_mm2s_rready = act_active_q && !afifo_full;
    wire afifo_push = m_axi_mm2s_rvalid && m_axi_mm2s_rready;
    assign m_axis_mm2s_tvalid = !afifo_empty;
    assign m_axis_mm2s_tdata  = afifo_mem[afifo_rptr];
    assign m_axis_mm2s_tlast  = afifo_last[afifo_rptr];
    assign m_axis_mm2s_tkeep  = 8'hFF;
    wire afifo_pop = m_axis_mm2s_tvalid && m_axis_mm2s_tready;

    wire act_ar_fire = act_arvalid_q && m_axi_mm2s_arready;
    wire act_rlast_fire = m_axi_mm2s_rvalid && m_axi_mm2s_rready && m_axi_mm2s_rlast;

    assign m_axi_mm2s_araddr   = act_araddr_q;
    assign m_axi_mm2s_arlen    = act_arlen_q;
    assign m_axi_mm2s_arsize   = 3'b011;
    assign m_axi_mm2s_arburst  = 2'b01;
    assign m_axi_mm2s_arlock   = 1'b0;
    assign m_axi_mm2s_arcache  = 4'b0011;
    assign m_axi_mm2s_arprot   = 3'b000;
    assign m_axi_mm2s_arqos    = 4'b0000;
    assign m_axi_mm2s_arregion = 4'b0000;
    assign m_axi_mm2s_arvalid  = act_arvalid_q;

    always_ff @(posedge clk) begin
        if (afifo_push) begin
            afifo_mem[afifo_wptr]  <= m_axi_mm2s_rdata;
            afifo_last[afifo_wptr] <= ((act_recv_q + 32'd1) == act_total_q);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            afifo_wptr       <= 6'd0;
            afifo_rptr       <= 6'd0;
            afifo_count      <= 7'd0;
            act_active_q     <= 1'b0;
            act_done_q       <= 1'b0;
            act_err_q        <= 1'b0;
            act_addr_q       <= 32'd0;
            act_issue_left_q <= 32'd0;
            act_total_q      <= 32'd0;
            act_recv_q       <= 32'd0;
            act_bursts_q     <= 16'd0;
            act_out_q        <= 4'd0;
            act_arvalid_q    <= 1'b0;
            act_araddr_q     <= 32'd0;
            act_arlen_q      <= 8'd0;
        end else if (start_act) begin
            afifo_wptr       <= 6'd0;
            afifo_rptr       <= 6'd0;
            afifo_count      <= 7'd0;
            act_active_q     <= (act_beats_q != 32'd0);
            act_done_q       <= (act_beats_q == 32'd0);
            act_err_q        <= 1'b0;
            act_addr_q       <= act_base_q;
            act_issue_left_q <= act_beats_q;
            act_total_q      <= act_beats_q;
            act_recv_q       <= 32'd0;
            act_bursts_q     <= 16'd0;
            act_out_q        <= 4'd0;
            act_arvalid_q    <= 1'b0;
            act_araddr_q     <= 32'd0;
            act_arlen_q      <= 8'd0;
        end else begin
            // FIFO push and pop
            if (afifo_push) begin
                afifo_wptr <= afifo_wptr + 6'd1;
                if (m_axi_mm2s_rresp != 2'b00) act_err_q <= 1'b1;
            end
            if (afifo_pop)
                afifo_rptr <= afifo_rptr + 6'd1;
            case ({afifo_push, afifo_pop})
                2'b10: afifo_count <= afifo_count + 7'd1;
                2'b01: afifo_count <= afifo_count - 7'd1;
                default: ;
            endcase

            if (act_active_q) begin
                if (afifo_push)
                    act_recv_q <= act_recv_q + 32'd1;

                // AR channel
                if (act_arvalid_q) begin
                    if (m_axi_mm2s_arready) begin
                        act_arvalid_q    <= 1'b0;
                        act_bursts_q     <= act_bursts_q + 16'd1;
                        act_issue_left_q <= act_issue_left_q - {24'd0, act_arlen_q} - 32'd1;
                        act_addr_q       <= act_addr_q + ({24'd0, act_arlen_q} << 3) + 32'd8;
                    end
                end else if ((act_issue_left_q != 32'd0) && (act_out_q < 4'd4)) begin
                    act_arvalid_q <= 1'b1;
                    act_araddr_q  <= act_addr_q;
                    act_arlen_q   <= act_len_c - 8'd1;
                end

                // outstanding burst count
                case ({act_ar_fire, act_rlast_fire})
                    2'b10: act_out_q <= act_out_q + 4'd1;
                    2'b01: act_out_q <= act_out_q - 4'd1;
                    default: ;
                endcase

                // transfer complete when every beat has arrived and every burst has closed
                if ((act_issue_left_q == 32'd0) && (act_out_q == 4'd0) &&
                    !act_arvalid_q && (act_recv_q == act_total_q)) begin
                    act_active_q <= 1'b0;
                    act_done_q   <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------ result write master and FIFO
    (* ram_style = "distributed" *) logic [63:0] rfifo_mem [0:63];
    logic [5:0]  rfifo_wptr, rfifo_rptr;
    logic [6:0]  rfifo_count;

    logic        res_active_q, res_done_q, res_err_q;
    logic [31:0] res_addr_q, res_total_q, res_recv_q, res_left_q, res_sent_q;
    logic        res_in_done_q;
    logic [15:0] res_bursts_q;
    logic [3:0]  res_out_q;
    logic        res_awvalid_q;
    logic [31:0] res_awaddr_q;
    logic [7:0]  res_awlen_q;
    logic        res_w_active_q;
    logic [7:0]  res_w_left_q;
    logic        res_nxt_valid_q;
    logic [7:0]  res_nxt_left_q;

    logic [12:0] res_page_left;
    logic [9:0]  res_beats4k;
    logic [7:0]  res_len_c;
    always_comb begin
        res_page_left = 13'd4096 - {1'b0, res_addr_q[11:0]};
        res_beats4k   = res_page_left[12:3];
        res_len_c     = MAX_BURST;
        if (!(|res_left_q[31:6]))
            res_len_c = {1'b0, res_left_q[5:0]};
        if (res_beats4k < {2'b00, res_len_c})
            res_len_c = res_beats4k[7:0];
        if (res_len_c == 8'd0)
            res_len_c = 8'd1;
    end

    wire rfifo_full  = (rfifo_count == 7'd64);
    wire rfifo_empty = (rfifo_count == 7'd0);
    assign s_axis_s2mm_tready = res_active_q && !rfifo_full && !res_in_done_q;
    wire rfifo_push = s_axis_s2mm_tvalid && s_axis_s2mm_tready;
    assign m_axi_s2mm_wvalid = res_w_active_q && !rfifo_empty;
    assign m_axi_s2mm_wdata  = rfifo_mem[rfifo_rptr];
    assign m_axi_s2mm_wstrb  = 8'hFF;
    assign m_axi_s2mm_wlast  = res_w_active_q && (res_w_left_q == 8'd1);
    wire rfifo_pop = m_axi_s2mm_wvalid && m_axi_s2mm_wready;

    wire res_aw_fire = res_awvalid_q && m_axi_s2mm_awready;
    wire res_b_fire  = m_axi_s2mm_bvalid && m_axi_s2mm_bready;

    wire res_left_done = (res_left_q == 32'd0);
    wire res_left_small16 = (res_left_q[31:4] == 28'd0) && (rfifo_count >= res_left_q[6:0]);
    wire res_aw_take = res_awvalid_q && m_axi_s2mm_awready;
    wire res_issue_ok = !res_awvalid_q && !res_nxt_valid_q && !res_left_done &&
                        (res_out_q < 4'd4) &&
                        ((rfifo_count >= 7'd16) || res_in_done_q || res_left_small16);

    assign m_axi_s2mm_awaddr   = res_awaddr_q;
    assign m_axi_s2mm_awlen    = res_awlen_q;
    assign m_axi_s2mm_awsize   = 3'b011;
    assign m_axi_s2mm_awburst  = 2'b01;
    assign m_axi_s2mm_awlock   = 1'b0;
    assign m_axi_s2mm_awcache  = 4'b0011;
    assign m_axi_s2mm_awprot   = 3'b000;
    assign m_axi_s2mm_awqos    = 4'b0000;
    assign m_axi_s2mm_awregion = 4'b0000;
    assign m_axi_s2mm_awvalid  = res_awvalid_q;
    assign m_axi_s2mm_bready   = 1'b1;

    always_ff @(posedge clk) begin
        if (rfifo_push)
            rfifo_mem[rfifo_wptr] <= s_axis_s2mm_tdata;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rfifo_wptr      <= 6'd0;
            rfifo_rptr      <= 6'd0;
            rfifo_count     <= 7'd0;
            res_active_q    <= 1'b0;
            res_done_q      <= 1'b0;
            res_err_q       <= 1'b0;
            res_addr_q      <= 32'd0;
            res_total_q     <= 32'd0;
            res_recv_q      <= 32'd0;
            res_left_q      <= 32'd0;
            res_in_done_q   <= 1'b0;
            res_sent_q      <= 32'd0;
            res_bursts_q    <= 16'd0;
            res_out_q       <= 4'd0;
            res_awvalid_q   <= 1'b0;
            res_awaddr_q    <= 32'd0;
            res_awlen_q     <= 8'd0;
            res_w_active_q  <= 1'b0;
            res_w_left_q    <= 8'd0;
            res_nxt_valid_q <= 1'b0;
            res_nxt_left_q  <= 8'd0;
        end else if (start_res) begin
            rfifo_wptr      <= 6'd0;
            rfifo_rptr      <= 6'd0;
            rfifo_count     <= 7'd0;
            res_active_q    <= (res_beats_q != 32'd0);
            res_done_q      <= (res_beats_q == 32'd0);
            res_err_q       <= 1'b0;
            res_addr_q      <= res_base_q;
            res_total_q     <= res_beats_q;
            res_recv_q      <= 32'd0;
            res_left_q      <= res_beats_q;
            res_in_done_q   <= 1'b0;
            res_sent_q      <= 32'd0;
            res_bursts_q    <= 16'd0;
            res_out_q       <= 4'd0;
            res_awvalid_q   <= 1'b0;
            res_awaddr_q    <= 32'd0;
            res_awlen_q     <= 8'd0;
            res_w_active_q  <= 1'b0;
            res_w_left_q    <= 8'd0;
            res_nxt_valid_q <= 1'b0;
            res_nxt_left_q  <= 8'd0;
        end else begin
            // FIFO push and pop
            if (rfifo_push) begin
                rfifo_wptr <= rfifo_wptr + 6'd1;
            end
            if (rfifo_pop)
                rfifo_rptr <= rfifo_rptr + 6'd1;
            case ({rfifo_push, rfifo_pop})
                2'b10: rfifo_count <= rfifo_count + 7'd1;
                2'b01: rfifo_count <= rfifo_count - 7'd1;
                default: ;
            endcase

            if (res_active_q) begin
                if (rfifo_push) begin
                    res_recv_q <= res_recv_q + 32'd1;
                    if ((res_recv_q + 32'd1) == res_total_q) res_in_done_q <= 1'b1;
                end

                // AW channel: issue descriptors as soon as a slot is free. The W channel
                // holds the active burst and one prefetched burst, so the next AW runs while
                // the current burst streams. This keeps W valid on every clock across bursts.
                if (res_awvalid_q) begin
                    if (m_axi_s2mm_awready) begin
                        res_awvalid_q  <= 1'b0;
                        res_left_q     <= res_left_q - {24'd0, res_awlen_q} - 32'd1;
                        res_addr_q     <= res_addr_q + ({24'd0, res_awlen_q} << 3) + 32'd8;
                        res_bursts_q   <= res_bursts_q + 16'd1;
                    end
                end else if (res_issue_ok) begin
                    res_awvalid_q <= 1'b1;
                    res_awaddr_q  <= res_addr_q;
                    res_awlen_q   <= res_len_c - 8'd1;
                end

                // W channel
                if (res_w_active_q) begin
                    if (rfifo_pop) begin
                        res_sent_q <= res_sent_q + 32'd1;
                        if (res_w_left_q == 8'd1) begin
                            if (res_nxt_valid_q) begin
                                res_w_left_q    <= res_nxt_left_q;
                                res_nxt_valid_q <= 1'b0;
                            end else if (res_aw_take) begin
                                res_w_left_q    <= res_awlen_q + 8'd1;
                            end else begin
                                res_w_active_q <= 1'b0;
                                res_w_left_q   <= 8'd0;
                            end
                        end else begin
                            res_w_left_q <= res_w_left_q - 8'd1;
                        end
                    end
                end else if (res_aw_take) begin
                    res_w_active_q <= 1'b1;
                    res_w_left_q   <= res_awlen_q + 8'd1;
                end

                if (res_aw_take && res_w_active_q &&
                    !(rfifo_pop && (res_w_left_q == 8'd1))) begin
                    res_nxt_valid_q <= 1'b1;
                    res_nxt_left_q  <= res_awlen_q + 8'd1;
                end

                // outstanding bursts and B responses
                case ({res_aw_fire, res_b_fire})
                    2'b10: res_out_q <= res_out_q + 4'd1;
                    2'b01: res_out_q <= res_out_q - 4'd1;
                    default: ;
                endcase
                if (res_b_fire && (res_out_q != 4'd0) && (m_axi_s2mm_bresp != 2'b00))
                    res_err_q <= 1'b1;

                if (res_in_done_q && (res_sent_q == res_total_q) && res_left_done &&
                    !res_awvalid_q && !res_w_active_q && !res_nxt_valid_q &&
                    (res_out_q == 4'd0)) begin
                    res_active_q <= 1'b0;
                    res_done_q   <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------ read mux
    logic [31:0] read_data_c;
    always_comb begin
        read_data_c = 32'd0;
        case (ar_addr_q[11:2])
            10'd0: read_data_c = 32'd0;
            10'd1: read_data_c = {2'd0, rfifo_count, afifo_count, 6'd0,
                                  rfifo_full, rfifo_empty, afifo_full, afifo_empty,
                                  res_err_q, res_done_q, res_active_q,
                                  act_err_q, act_done_q, act_active_q};
            10'd2: read_data_c = act_base_q;
            10'd3: read_data_c = act_beats_q;
            10'd4: read_data_c = res_base_q;
            10'd5: read_data_c = res_beats_q;
            10'd6: read_data_c = act_recv_q;
            10'd7: read_data_c = res_sent_q;
            10'd8: read_data_c = {16'd0, act_bursts_q};
            10'd9: read_data_c = {16'd0, res_bursts_q};
            10'd10: read_data_c = act_recv_q;
            10'd11: read_data_c = res_sent_q;
            default: read_data_c = 32'd0;
        endcase
    end
    assign s_axi_lite_rdata = read_data_c;

endmodule
