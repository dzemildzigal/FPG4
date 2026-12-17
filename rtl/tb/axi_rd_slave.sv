`timescale 1ns/1ps
// axi_rd_slave: simple in-order AXI4 read slave for the streaming model benches.
// Holds a small queue of accepted AR bursts and streams R beats from a bench-provided memory word lookup.
module axi_rd_slave #(
    parameter logic [31:0] BASE = 32'h0,
    parameter int unsigned QD = 16
)(
    input  logic        clk,
    input  logic        clr,
    input  logic [31:0] araddr,
    input  logic [7:0]  arlen,
    input  logic        arvalid,
    output logic        arready,
    output logic [63:0] rdata,
    input  logic [1:0]  rresp,
    output logic        rlast,
    output logic        rvalid,
    input  logic        rready,
    output logic [31:0] mem_idx,
    input  logic [63:0] mem_data
);
    logic [31:0] q_base[0:QD-1];
    logic [7:0]  q_len[0:QD-1];
    logic [3:0]  q_head, q_tail;
    logic [4:0]  q_cnt;
    logic        serving;
    logic [31:0] cur_base;
    logic [7:0]  cur_len, cur_beat;

    wire push    = arvalid && arready;
    wire finish  = rvalid && rready && rlast;
    wire start   = !serving && (q_cnt != 5'd0);

    assign arready = (q_cnt < 5'(QD));
    assign rvalid  = serving;
    assign rdata   = mem_data;
    assign rlast   = serving && (cur_beat == cur_len);
    assign rresp   = 2'b00;
    assign mem_idx = ((cur_base - BASE) >> 3) + 32'(cur_beat);

    always_ff @(posedge clk) begin
        if (clr) begin
            q_head  <= 4'd0;
            q_tail  <= 4'd0;
            q_cnt   <= 5'd0;
            serving <= 1'b0;
            cur_base <= 32'd0;
            cur_len  <= 8'd0;
            cur_beat <= 8'd0;
        end else begin
            if (push) begin
                q_base[q_tail] <= araddr;
                q_len[q_tail]  <= arlen;
                q_tail <= q_tail + 4'd1;
            end
            if (start) begin
                cur_base <= q_base[q_head];
                cur_len  <= q_len[q_head];
                q_head   <= q_head + 4'd1;
                cur_beat <= 8'd0;
                serving  <= 1'b1;
            end else if (rvalid && rready) begin
                if (rlast) begin
                    serving  <= 1'b0;
                    cur_beat <= 8'd0;
                end else begin
                    cur_beat <= cur_beat + 8'd1;
                end
            end
            case ({push, start})
                2'b10: q_cnt <= q_cnt + 5'd1;
                2'b01: q_cnt <= q_cnt - 5'd1;
                default: ;
            endcase
        end
    end
endmodule
