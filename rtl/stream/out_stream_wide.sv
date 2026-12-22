// out_stream_wide.sv
//
// The 64-bit AXI4-Stream result port driven by the 512-bit output packer.
//
// `out_stream512` keeps the internal result path at one 512-bit beat per clock (16 GB/s at
// 250 MHz). The DDR result path is a 64-bit stream (2 GB/s at 250 MHz), so this wrapper
// serializes each 512-bit beat into eight 64-bit beats. The ordering is the same as the old
// `out_stream`: each 512-bit beat carries sixteen 32-bit lane results in lane order, and each
// 64-bit beat carries two consecutive lane results.
//
// The wide packer holds a beat until this serializer accepts it, so a slow result sink
// backpressures the wide packer instead of dropping data. A continuous result sink keeps the
// wide side at one beat per clock for eight clocks per 512-bit beat; the output port itself
// transfers one 64-bit beat on every clock until the stream ends.
`timescale 1ns/1ps

module out_stream_wide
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
    output logic [63:0]             m_data,
    output logic                    m_last,
    input  logic                    m_ready,
    output logic                    busy,
    output logic [31:0]             sent,
    output logic [31:0]             stalls,
    output logic [31:0]             clocks_busy
);

    localparam int unsigned SW  = BLOCK / 2;     // 64-bit beats per 512-bit beat
    localparam int unsigned SWW = (SW > 1) ? $clog2(SW) : 1;

    logic               w_valid;
    logic [511:0]       w_data;
    logic               w_last;
    logic               w_ready;
    logic [SWW-1:0]     sub_q;

    out_stream512 #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) u_wide (
        .clk(clk), .clr(clr), .stall(stall),
        .start(start), .img_n(img_n), .acc_words(acc_words), .base(base), .ends_packet(ends_packet),
        .o_req(o_req), .o_addr(o_addr), .o_addr_in(o_addr_in),
        .o_valid(o_valid), .o_blk(o_blk), .o_sum(o_sum), .o_relu(o_relu),
        .m_valid(w_valid), .m_data(w_data), .m_last(w_last), .m_ready(w_ready),
        .busy(busy), .sent(sent), .stalls(stalls), .clocks_busy(clocks_busy));

    assign m_valid = w_valid;
    assign m_data  = w_data[sub_q * 64 +: 64];
    assign m_last  = w_valid && w_last && (sub_q == SWW'(SW - 1));
    assign w_ready = (sub_q == SWW'(SW - 1)) && m_ready;

    always_ff @(posedge clk) begin
        if (clr) begin
            sub_q <= '0;
        end else if (start) begin
            sub_q <= '0;
        end else if (w_valid && m_ready) begin
            if (sub_q == SWW'(SW - 1)) sub_q <= '0;
            else                       sub_q <= sub_q + SWW'(1);
        end
    end

endmodule
