// out_stream512.sv
//
// Wide output packer: walks the accumulator read-out requests and writes one 512-bit beat
// for every 16-lane block. One 64-lane row is four 512-bit beats. The block source returns
// four blocks per row, so a continuous request stream gives one beat per clock.
//
// The existing 64-bit out_stream spends 32 clocks sending one row and waits for each request
// before asking for the next row. This block reserves four FIFO slots per request and asks
// for the next row every four clocks, so the output beat stream has no gaps when the sink is
// ready. A small eight-entry FIFO absorbs sink backpressure from the DDR writer.
`timescale 1ns/1ps

module out_stream512
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 12,
    parameter int unsigned LANES = 64,
    parameter int unsigned BLOCK = 16
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    stall,
    input  logic                    start,
    input  logic [15:0]             img_n,
    input  logic [AW-1:0]           acc_words,
    input  logic [AW-1:0]           base,
    input  logic                    ends_packet,
    output logic                    o_req,
    output logic [AW-1:0]           o_addr,
    input  logic                    o_valid,
    input  logic [1:0]              o_blk,
    input  logic signed [ACC_W:0]   o_sum[BLOCK],
    input  logic                    o_relu,
    output logic                    m_valid,
    output logic [511:0]            m_data,
    output logic                    m_last,
    input  logic                    m_ready,
    output logic                    busy,
    output logic [31:0]             sent,
    output logic [31:0]             stalls,
    output logic [31:0]             clocks_busy
);

    localparam int unsigned NBLK = LANES / BLOCK;
    localparam int unsigned FD   = 8;

    logic [511:0] in_beat;
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            in_beat[i*32 +: 32] = act_low32(o_sum[i][ACC_W], o_sum[i][ACC_W-1],
                                             o_sum[i][31:0], o_relu);
        end
    end

    logic [511:0] fmem [0:FD-1];
    logic         ffinal [0:FD-1];
    logic [2:0]   wptr_q, rptr_q;
    logic [3:0]   fcount_q;
    logic [3:0]   pending_q;      // blocks reserved by issued requests and not yet received
    logic [4:0]   used_q;

    logic [2:0]   gap_q;
    logic         active_q;
    logic         ends_packet_q;
    logic [15:0]  img_left_q;
    logic [AW-1:0] w_left_q;
    logic [AW-1:0] addr_q;

    logic [1:0]   ql_wptr_q, ql_rptr_q;
    logic         rowlast_q [0:3];
    logic [23:0]  sent_q;
    logic [15:0]  stalls_q;
    logic [15:0]  busy_q;

    logic         push, pop, req_fire, last_req;
    assign used_q  = 5'(fcount_q) + 5'(pending_q);
    assign push    = o_valid;
    assign pop     = m_valid && m_ready;
    assign m_valid = (fcount_q != 4'd0);
    assign m_data  = fmem[rptr_q];
    assign m_last  = m_valid && ffinal[rptr_q] && ends_packet_q;
    assign busy    = active_q;

    assign last_req = (img_left_q == 16'd1) && (w_left_q == AW'(1));
    assign req_fire = active_q && (img_left_q != 16'd0) && (gap_q == 3'd0) &&
                      !stall && (used_q + 5'(NBLK) <= 5'(FD));

    logic rowlast_head;
    assign rowlast_head = rowlast_q[ql_rptr_q];

    always_ff @(posedge clk) begin
        if (clr) begin
            o_req        <= 1'b0;
            o_addr       <= '0;
            wptr_q       <= 3'd0;
            rptr_q       <= 3'd0;
            fcount_q     <= 4'd0;
            pending_q    <= 4'd0;
            gap_q        <= 3'd0;
            active_q     <= 1'b0;
            ends_packet_q <= 1'b0;
            img_left_q   <= 16'd0;
            w_left_q     <= '0;
            addr_q       <= '0;
            ql_wptr_q    <= 2'd0;
            ql_rptr_q    <= 2'd0;
            sent_q       <= 24'd0;
            stalls_q     <= 16'd0;
            busy_q       <= 16'd0;
            for (int i = 0; i < FD; i++) begin
                fmem[i]   <= 512'd0;
                ffinal[i] <= 1'b0;
            end
            for (int i = 0; i < 4; i++) rowlast_q[i] <= 1'b0;
        end else begin
            o_req <= 1'b0;
            if (active_q) busy_q <= busy_q + 16'd1;

            if (start && !active_q) begin
                active_q      <= (img_n != 16'd0) && (acc_words != '0);
                ends_packet_q <= ends_packet;
                img_left_q    <= img_n;
                w_left_q      <= acc_words;
                addr_q        <= base;
                gap_q         <= 3'd0;
                pending_q     <= 4'd0;
                fcount_q      <= 4'd0;
                wptr_q        <= 3'd0;
                rptr_q        <= 3'd0;
                ql_wptr_q     <= 2'd0;
                ql_rptr_q     <= 2'd0;
                sent_q        <= 24'd0;
                stalls_q      <= 16'd0;
                busy_q        <= 16'd0;
            end

            if (active_q && !start) begin
                if (gap_q != 3'd0) gap_q <= gap_q - 3'd1;
                if (req_fire) begin
                    o_req   <= 1'b1;
                    o_addr  <= addr_q;
                    addr_q  <= addr_q + AW'(1);
                    gap_q   <= 3'd3;
                    rowlast_q[ql_wptr_q] <= last_req;
                    ql_wptr_q <= ql_wptr_q + 2'd1;
                    if (w_left_q == AW'(1)) begin
                        w_left_q   <= acc_words;
                        img_left_q <= img_left_q - 16'd1;
                    end else begin
                        w_left_q <= w_left_q - AW'(1);
                    end
                end else if (stall && (img_left_q != 16'd0) && (gap_q == 3'd0) &&
                             (used_q + 5'(NBLK) <= 5'(FD))) begin
                    stalls_q <= stalls_q + 16'd1;
                end

                // Block arrival from the read-out path.
                if (push) begin
                    fmem[wptr_q] <= in_beat;
                    ffinal[wptr_q] <= (o_blk == 2'(NBLK - 1)) && rowlast_head;
                    wptr_q <= wptr_q + 3'd1;
                    if (o_blk == 2'(NBLK - 1)) ql_rptr_q <= ql_rptr_q + 2'd1;
                end
                if (pop) begin
                    rptr_q <= rptr_q + 3'd1;
                    sent_q <= sent_q + 24'(BLOCK);
                    if (ffinal[rptr_q]) active_q <= 1'b0;
                end

                // FIFO count and pending reservation.
                case ({push, pop})
                    2'b10: fcount_q <= fcount_q + 4'd1;
                    2'b01: fcount_q <= fcount_q - 4'd1;
                    default: fcount_q <= fcount_q;
                endcase
                case ({req_fire, push})
                    2'b10: pending_q <= pending_q + 4'(NBLK);
                    2'b01: pending_q <= pending_q - 4'd1;
                    2'b11: pending_q <= pending_q + 4'(NBLK) - 4'd1;
                    default: pending_q <= pending_q;
                endcase
            end
        end
    end

    assign sent        = {8'd0, sent_q};
    assign stalls      = {16'd0, stalls_q};
    assign clocks_busy = {16'd0, busy_q};

endmodule
