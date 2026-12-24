`timescale 1ns/1ps
// stream_mon: per-port AXI4 counter tap for the memory-bound audit.
//
// This block observes one AXI4 master port and counts bytes, busy cycles, stalls, and bursts in
// flight. It does not change the AXI channels. `start` clears all counters while the port is idle.

module stream_mon #(
    parameter int unsigned AXI_AW = 32
)(
    input  logic        clk,
    input  logic        clr,
    input  logic        start,

    input  logic        arvalid,
    input  logic        arready,
    input  logic [7:0]  arlen,
    input  logic        rvalid,
    input  logic        rready,
    input  logic        rlast,

    input  logic        awvalid,
    input  logic        awready,
    input  logic [7:0]  awlen,
    input  logic        wvalid,
    input  logic        wready,
    input  logic        wlast,
    input  logic        bvalid,
    input  logic        bready,

    output logic [31:0] rd_bytes_req,
    output logic [31:0] rd_bytes_got,
    output logic [31:0] wr_bytes_req,
    output logic [31:0] wr_bytes_got,
    output logic [31:0] rd_busy_cycles,
    output logic [31:0] wr_busy_cycles,
    output logic [31:0] rd_req_stall_cycles,
    output logic [31:0] wr_req_stall_cycles,
    output logic [31:0] r_master_stall_cycles,
    output logic [31:0] w_master_stall_cycles,
    output logic [31:0] b_stall_cycles,
    output logic [31:0] rd_outstanding,
    output logic [31:0] rd_max_outstanding,
    output logic [31:0] wr_outstanding,
    output logic [31:0] wr_max_outstanding
);

    wire ar_hs     = arvalid && arready;
    wire r_hs      = rvalid && rready;
    wire r_last_hs = r_hs && rlast;
    wire aw_hs     = awvalid && awready;
    wire w_hs      = wvalid && wready;
    wire b_hs      = bvalid && bready;

    wire [31:0] ar_bytes = (32'(arlen) + 32'd1) << 3;
    wire [31:0] aw_bytes = (32'(awlen) + 32'd1) << 3;

    logic [31:0] ar_bytes_q, aw_bytes_q;
    logic        ar_hs_q, aw_hs_q;
    // Outstanding burst counts are bounded by the small AXI read/write queues in this design.
    // Sixteen tracked bits cover 65535 bursts and keep the update and max compare out of the
    // 32-bit carry chain. The port outputs keep the full 32-bit counter width.
    logic [15:0] rd_out_q, rd_max_q, wr_out_q, wr_max_q;
    logic [15:0] rd_out_n, wr_out_n;

    // Legal AXI returns one R last beat and one B response for each accepted request,
    // so the count never goes below zero. Keeping the zero test out of this equation
    // removes it from the carry select path.
    always_comb begin
        if (ar_hs && !r_last_hs)
            rd_out_n = rd_out_q + 16'd1;
        else if (!ar_hs && r_last_hs)
            rd_out_n = rd_out_q - 16'd1;
        else
            rd_out_n = rd_out_q;

        if (aw_hs && !b_hs)
            wr_out_n = wr_out_q + 16'd1;
        else if (!aw_hs && b_hs)
            wr_out_n = wr_out_q - 16'd1;
        else
            wr_out_n = wr_out_q;
    end

    always_ff @(posedge clk) begin
        if (clr || start) begin
            ar_bytes_q           <= 32'd0;
            aw_bytes_q           <= 32'd0;
            ar_hs_q              <= 1'b0;
            aw_hs_q              <= 1'b0;
            rd_bytes_req         <= 32'd0;
            rd_bytes_got         <= 32'd0;
            wr_bytes_req         <= 32'd0;
            wr_bytes_got         <= 32'd0;
            rd_busy_cycles       <= 32'd0;
            wr_busy_cycles       <= 32'd0;
            rd_req_stall_cycles  <= 32'd0;
            wr_req_stall_cycles  <= 32'd0;
            r_master_stall_cycles<= 32'd0;
            w_master_stall_cycles<= 32'd0;
            b_stall_cycles       <= 32'd0;
            rd_out_q             <= 16'd0;
            rd_max_q             <= 16'd0;
            wr_out_q             <= 16'd0;
            wr_max_q             <= 16'd0;
        end else begin
            ar_hs_q <= ar_hs;
            aw_hs_q <= aw_hs;
            if (ar_hs) ar_bytes_q <= ar_bytes;
            if (aw_hs) aw_bytes_q <= aw_bytes;
            if (ar_hs_q) rd_bytes_req <= rd_bytes_req + ar_bytes_q;
            if (r_hs)    rd_bytes_got <= rd_bytes_got + 32'd8;
            if (aw_hs_q) wr_bytes_req <= wr_bytes_req + aw_bytes_q;
            if (w_hs)    wr_bytes_got <= wr_bytes_got + 32'd8;

            if (arvalid || rvalid) rd_busy_cycles <= rd_busy_cycles + 32'd1;
            if (awvalid || wvalid || bvalid) wr_busy_cycles <= wr_busy_cycles + 32'd1;
            if (arvalid && !arready) rd_req_stall_cycles <= rd_req_stall_cycles + 32'd1;
            if (awvalid && !awready) wr_req_stall_cycles <= wr_req_stall_cycles + 32'd1;
            if (rvalid && !rready) r_master_stall_cycles <= r_master_stall_cycles + 32'd1;
            if (wvalid && !wready) w_master_stall_cycles <= w_master_stall_cycles + 32'd1;
            if (bvalid && !bready) b_stall_cycles <= b_stall_cycles + 32'd1;

            rd_out_q <= rd_out_n;
            wr_out_q <= wr_out_n;
            if (rd_out_q > rd_max_q) rd_max_q <= rd_out_q;
            if (wr_out_q > wr_max_q) wr_max_q <= wr_out_q;
        end
    end

    assign rd_outstanding     = {16'd0, rd_out_q};
    assign rd_max_outstanding = {16'd0, rd_max_q};
    assign wr_outstanding     = {16'd0, wr_out_q};
    assign wr_max_outstanding = {16'd0, wr_max_q};

endmodule
