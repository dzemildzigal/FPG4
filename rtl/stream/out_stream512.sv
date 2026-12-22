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
    output logic [AW-1:0]           o_addr_in,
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
    logic [4:0]   used_q;         // reserved or buffered beats, registered to shorten req_fire

    logic [2:0]   gap_q;
    logic         active_q;
    logic [AW-1:0] next_addr_in_q;
    logic         ends_packet_q;
    logic [15:0]  img_left_q;
    logic         img_one_q, w_one_q;
    logic [AW-1:0] w_left_q;
    logic [AW-1:0] addr_q;

    logic [1:0]   ql_wptr_q, ql_rptr_q;
    logic         rowlast_q [0:3];
    logic [23:0]  sent_q;
    logic [15:0]  stalls_q;
    logic [15:0]  busy_q;

    // Output register stage. The FIFO read and the final marker use one register before the
    // port, which removes the 4.674 ns FIFO-to-port path at the 4.000 ns probe. The stage holds
    // one beat and loads the next beat in the same clock that the sink accepts the current one.
    logic                     m_valid_q, m_last_q, m_final_q;
    logic [511:0]             m_data_q;
    logic                     push, load_out, consume, req_now, req_q, last_req;
    assign push    = o_valid;
    assign consume = m_valid_q && m_ready;
    assign load_out = (fcount_q != 4'd0) && (!m_valid_q || m_ready);
    assign m_valid = m_valid_q;
    assign m_data  = m_data_q;
    assign m_last  = m_valid_q && m_last_q;
    assign busy    = active_q;
    // The request pulse and its address use the registered request decision and the current
    // counters directly. This keeps the path into the request run at the old clock while the
    // decision path is registered.
    assign o_req   = req_q;
    assign o_addr  = addr_q;
    assign o_addr_in = next_addr_in_q;

    assign last_req = img_one_q && w_one_q;
    assign req_now = active_q && (img_left_q != 16'd0) && (gap_q == 3'd0) &&
                     !stall && (used_q <= 5'(FD - NBLK));

    logic rowlast_head;
    assign rowlast_head = rowlast_q[ql_rptr_q];

    always_ff @(posedge clk) begin
        if (clr) begin
            next_addr_in_q <= '0;
            used_q       <= 5'd0;
            req_q        <= 1'b0;
            wptr_q       <= 3'd0;
            rptr_q       <= 3'd0;
            fcount_q     <= 4'd0;
            pending_q    <= 4'd0;
            gap_q        <= 3'd0;
            active_q     <= 1'b0;
            ends_packet_q <= 1'b0;
            img_left_q   <= 16'd0;
            img_one_q    <= 1'b0;
            w_one_q      <= 1'b0;
            w_left_q     <= '0;
            addr_q       <= '0;
            ql_wptr_q    <= 2'd0;
            ql_rptr_q    <= 2'd0;
            sent_q       <= 24'd0;
            stalls_q     <= 16'd0;
            busy_q       <= 16'd0;
            m_valid_q    <= 1'b0;
            m_last_q     <= 1'b0;
            m_final_q    <= 1'b0;
            m_data_q     <= 512'd0;
            for (int i = 0; i < FD; i++) begin
                fmem[i]   <= 512'd0;
                ffinal[i] <= 1'b0;
            end
            for (int i = 0; i < 4; i++) rowlast_q[i] <= 1'b0;
        end else begin
            if (active_q) busy_q <= busy_q + 16'd1;

            if (start && !active_q) begin
                active_q      <= (img_n != 16'd0) && (acc_words != '0);
                ends_packet_q <= ends_packet;
                img_left_q    <= img_n;
                img_one_q     <= (img_n == 16'd1);
                w_one_q       <= (acc_words == AW'(1));
                w_left_q      <= acc_words;
                addr_q        <= base;
                next_addr_in_q <= '0;
                used_q        <= 5'd0;
                req_q         <= 1'b0;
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
                m_valid_q     <= 1'b0;
                m_last_q      <= 1'b0;
                m_final_q     <= 1'b0;
            end

            if (active_q && !start) begin
                if (gap_q != 3'd0) gap_q <= gap_q - 3'd1;
                req_q <= req_now;
                if (req_now) gap_q <= 3'd3;
                if (stall && active_q && (img_left_q != 16'd0) && (gap_q == 3'd0) &&
                    (used_q <= 5'(FD - NBLK))) begin
                    stalls_q <= stalls_q + 16'd1;
                end
                if (req_q) begin
                    addr_q     <= addr_q + AW'(1);
                    rowlast_q[ql_wptr_q] <= last_req;
                    ql_wptr_q <= ql_wptr_q + 2'd1;
                    if (w_one_q) begin
                        w_left_q       <= acc_words;
                        w_one_q        <= (acc_words == AW'(1));
                        next_addr_in_q <= '0;
                        if (img_left_q == 16'd1) begin
                            img_left_q <= 16'd0;
                            img_one_q  <= 1'b0;
                        end else begin
                            img_left_q <= img_left_q - 16'd1;
                            img_one_q  <= (img_left_q == 16'd2);
                        end
                    end else begin
                        w_left_q       <= w_left_q - AW'(1);
                        w_one_q        <= (w_left_q == AW'(2));
                        next_addr_in_q <= next_addr_in_q + AW'(1);
                    end
                end

                // Block arrival from the read-out path.
                if (push) begin
                    fmem[wptr_q] <= in_beat;
                    ffinal[wptr_q] <= (o_blk == 2'(NBLK - 1)) && rowlast_head;
                    wptr_q <= wptr_q + 3'd1;
                    if (o_blk == 2'(NBLK - 1)) ql_rptr_q <= ql_rptr_q + 2'd1;
                end
                // Output register: load the next FIFO beat when the register is free or the
                // sink accepts the current beat in this clock.
                if (load_out) begin
                    m_data_q  <= fmem[rptr_q];
                    m_final_q <= ffinal[rptr_q];
                    m_last_q  <= ffinal[rptr_q] && ends_packet_q;
                    m_valid_q <= 1'b1;
                    rptr_q    <= rptr_q + 3'd1;
                end else if (consume) begin
                    m_valid_q <= 1'b0;
                end
                if (consume) begin
                    sent_q <= sent_q + 24'(BLOCK);
                    if (m_final_q) active_q <= 1'b0;
                end

                // FIFO count and pending reservation. `used_q` tracks fcount + pending with
                // direct updates: a request reserves NBLK beats and a load removes one FIFO beat.
                case ({push, load_out})
                    2'b10: fcount_q <= fcount_q + 4'd1;
                    2'b01: fcount_q <= fcount_q - 4'd1;
                    default: fcount_q <= fcount_q;
                endcase
                case ({req_q, push})
                    2'b10: pending_q <= pending_q + 4'(NBLK);
                    2'b01: pending_q <= pending_q - 4'd1;
                    2'b11: pending_q <= pending_q + 4'(NBLK) - 4'd1;
                    default: pending_q <= pending_q;
                endcase
                case ({req_q, load_out})
                    2'b10: used_q <= used_q + 5'(NBLK);
                    2'b01: used_q <= used_q - 5'd1;
                    2'b11: used_q <= used_q + 5'(NBLK) - 5'd1;
                    default: used_q <= used_q;
                endcase
            end
        end
    end

    assign sent        = {8'd0, sent_q};
    assign stalls      = {16'd0, stalls_q};
    assign clocks_busy = {16'd0, busy_q};

endmodule
