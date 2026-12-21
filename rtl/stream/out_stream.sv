// out_stream.sv
//
// One building block: it walks the accumulator store and pushes every answer out on an AXI-Stream.
//
// WHY THIS BLOCK EXISTS. Until now the processing system read the answers one word at a time: it wrote an address to
// `OUT_SEL` and then read four registers, and it did that two thousand and forty eight times. Measured on silicon, one
// read of a register costs about fifteen microseconds through PYNQ, and the whole read out cost twenty three point seven
// milliseconds against two point five milliseconds of compute. This block hands the same two thousand and forty eight
// words to a DMA channel in twenty microseconds, so the read out stops being the cost.
//
// WHAT ONE WORD IS. The engine's `out_path` produces four accumulators per address, one per lane. The processing system
// was reading the LOW THIRTY TWO BITS of each, and this block sends exactly the same thing, so the model answer and the
// comparison do not change. The four words go out in lane order, then the next address.
//
// WHY IT IS PACED BY `req` AND NOT BY A READY. `out_path` takes a request pulse and answers two clocks later. The walker
// asks for one address, waits for the answer, and only then offers the words.
//
// SINGLE ANSWER BUFFER. The first version held two banks and asked for the next address during the send of the current
// one. Measured on the integrated top, that second bank and its extra 64-entry mux cost 571 LUT and 2,040 flip flops.
// The address rate is bounded by the thirty-two beats of a 64-lane row, and one extra ask/wait gap per row is smaller
// than the logic it removes. The port list and the word order are unchanged.
//
// `tlast` MARKS THE LAST WORD OF THE LAST IMAGE, so the DMA channel closes the transfer on it and the software can wait
// for one completion instead of counting words.
`timescale 1ns/1ps

module out_stream
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 11,
    parameter int unsigned LANES = 4
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    stall,          // the encoder cannot take another group yet
    input  logic                    start,          // one clock pulse: stream `img_n * acc_words` addresses
    input  logic [15:0]             img_n,          // images the last run produced, zero means none
    input  logic [AW-1:0]           acc_words,      // addresses one image uses
    input  logic [AW-1:0]           base,           // region base of this image's answers
    input  logic                    ends_packet,    // this walk ends the DMA transfer
    output logic                    o_req,
    output logic [AW-1:0]           o_addr,
    output logic [AW-1:0]           o_addr_in,
    input  logic                    o_valid,
    input  logic [1:0]              o_blk,
    input  logic signed [ACC_W:0]   o_sum[LANES],
    input  logic                    o_relu,
    input  logic                    ser_valid,
    input  logic [7:0]              ser_idx,
    input  logic signed [ACC_W-1:0] ser_data[4],
    output logic                    m_valid,
    output logic [63:0]             m_data,
    output logic                    m_last,
    input  logic                    m_ready,
    output logic                    busy,
    output logic [31:0]             sent,
    output logic [31:0]             stalls,
    output logic [31:0]             clocks_busy
);

    typedef enum logic [1:0] {
        IDLE  = 2'd0,
        ASK   = 2'd1,
        WAIT  = 2'd2,
        SEND  = 2'd3
    } state_e;

    state_e             st;
    logic [AW-1:0]      addr;
    logic [AW-1:0]      addr_in;
    logic [AW-1:0]      words;
    logic [AW-1:0]      w_left;
    logic [15:0]        left;
    localparam int unsigned LIDXW = (LANES > 2) ? $clog2(LANES) : 1;
    localparam int unsigned NPAIR = (LANES >= 2) ? (LANES / 2) : 1;
    localparam int unsigned PIDXW = (NPAIR > 1) ? $clog2(NPAIR) : 1;
    // The 64-lane readout delivers one 16-lane block per valid. The old wide readout (8, 16, 32)
    // delivers the whole row on one valid, so it has one block.
    localparam int unsigned OB_NBLK = (LANES > 32) ? (LANES / 16) : 1;
    localparam int unsigned PPB    = (OB_NBLK > 1) ? (NPAIR / OB_NBLK) : 1;
    logic [LIDXW-1:0]   lane;
    logic [PIDXW-1:0]   pair_idx;
    logic [AW-1:0]      req_in;
    logic [23:0]        sent_q;
    logic [15:0]        stalls_q;
    logic [15:0]        busy_q;
    logic               last_packet;
    // Each lane needs the low 32 sum bits plus the two sign/overflow bits. The ReLU choice is
    // one bit for the whole row. Saturation and ReLU are applied to the selected pair on the way
    // out, so the packer pays for two lanes instead of sixty four.
    localparam int unsigned LWB = 34;
    localparam int unsigned PBW = 2 * LWB;
    logic [PBW-1:0]     pbuf[0:NPAIR-1];
    logic               relu_q;
    logic               last_addr, walk_end, last_word;
    wire                last_beat;

    function automatic logic [LWB-1:0] pack_lane(input logic signed [ACC_W:0] s);
        pack_lane = {s[ACC_W], s[ACC_W-1], s[31:0]};
    endfunction

    assign pair_idx   = PIDXW'(lane >> 1);
    assign m_data     = {
        act_low32(pbuf[int'(pair_idx)][2*LWB-1], pbuf[int'(pair_idx)][2*LWB-2],
                  pbuf[int'(pair_idx)][2*LWB-3:LWB], relu_q),
        act_low32(pbuf[int'(pair_idx)][LWB-1], pbuf[int'(pair_idx)][LWB-2],
                  pbuf[int'(pair_idx)][LWB-3:0], relu_q)
    };
    assign last_addr  = (w_left == AW'(1));
    assign last_beat  = (lane == LIDXW'(LANES - 2));
    assign walk_end   = last_beat && last_addr && (left == 16'd1);
    assign last_word  = walk_end && last_packet;
    assign m_last     = m_valid && last_word;
    assign o_addr_in  = req_in;
    assign busy       = (st != IDLE);
    assign clocks_busy = {16'd0, busy_q};
    assign sent       = {8'd0, sent_q};
    assign stalls     = {16'd0, stalls_q};

    logic load_now;
    assign load_now = (st == WAIT) && o_valid;

    always_ff @(posedge clk) begin
        if (clr) begin
            st     <= IDLE;
            addr   <= '0;
            words  <= '0;
            w_left <= AW'(1);
            left   <= 16'd1;
            lane   <= '0;
            req_in <= '0;
            o_req  <= 1'b0;
            o_addr <= '0;
            addr_in <= '0;
            m_valid <= 1'b0;
            last_packet <= 1'b1;
            sent_q  <= 24'd0;
            stalls_q <= 16'd0;
        end else begin
            o_req <= 1'b0;
            case (st)
                IDLE: begin
                    m_valid <= 1'b0;
                    if (start) begin
                        words  <= acc_words;
                        w_left <= acc_words;
                        left   <= (img_n == 16'd0) ? 16'd1 : img_n;
                        addr   <= base;
                        addr_in <= '0;
                        lane   <= '0;
                        last_packet <= ends_packet;
                        st     <= ASK;
                    end
                end

                ASK: begin
                    if (!stall) begin
                        o_req  <= 1'b1;
                        o_addr <= addr;
                        req_in <= addr_in;
                        st     <= WAIT;
                    end else begin
                        stalls_q <= stalls_q + 16'd1;
                    end
                end

                WAIT: begin
                    if (o_valid && (o_blk == 2'(OB_NBLK - 1))) begin
                        lane    <= '0;
                        m_valid <= 1'b1;
                        st      <= SEND;
                    end
                end

                SEND: begin
                    m_valid <= 1'b1;
                    if (m_valid && m_ready) begin
                        sent_q <= sent_q + 24'd2;
                        if (last_beat) begin
                            m_valid <= 1'b0;
                            lane    <= '0;
                            if (walk_end) st <= IDLE;
                            else begin
                                addr <= addr + 1'b1;
                                if (last_addr) begin
                                    addr_in <= '0;
                                    w_left <= words;
                                    left   <= left - 16'd1;
                                end else begin
                                    addr_in <= addr_in + 1'b1;
                                    w_left <= w_left - 1'b1;
                                end
                                st <= ASK;
                            end
                        end else begin
                            lane <= lane + LIDXW'(2);
                        end
                    end
                end

                default: st <= IDLE;
            endcase
        end
    end

    generate
        if (OB_NBLK > 1) begin : g_blk_pbuf
            always_ff @(posedge clk) begin
                if (clr) begin
                    for (int k = 0; k < NPAIR; k++) pbuf[k] <= '0;
                    relu_q <= 1'b0;
                end else if (load_now) begin
                    relu_q <= o_relu;
                    for (int b = 0; b < OB_NBLK; b++) begin
                        if (o_blk == 2'(b)) begin
                            for (int p = 0; p < PPB; p++)
                                pbuf[b*PPB + p] <= {pack_lane(o_sum[2*p + 1]), pack_lane(o_sum[2*p])};
                        end
                    end
                end
            end
        end else begin : g_row_pbuf
            always_ff @(posedge clk) begin
                if (clr) begin
                    for (int k = 0; k < NPAIR; k++) pbuf[k] <= '0;
                    relu_q <= 1'b0;
                end else if (load_now) begin
                    relu_q <= o_relu;
                    for (int p = 0; p < NPAIR; p++)
                        pbuf[p] <= {pack_lane(o_sum[2*p + 1]), pack_lane(o_sum[2*p])};
                end
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (clr)                 busy_q <= 16'd0;
        else if (st != IDLE)     busy_q <= busy_q + 16'd1;
    end

endmodule
