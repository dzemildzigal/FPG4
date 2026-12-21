// bias_read64.sv
//
// Bias storage for the wide path with a 64-value parallel output.
//
// The old wide bias reader used four block-RAM banks one row per clock and walked sixteen rows for every
// read-out request, so a 64-lane read-out could only see four biases per clock. This block keeps the same
// four-bank storage and write port, but copies the current layer's 64 biases into a register bank once.
// After the copy, all 64 biases are available in the same clock.
//
// The cache reloads automatically when the layer's bias base changes or after a host bias write. A copy
// takes sixteen bank reads plus the bank's one-clock read latency (about eighteen clocks); it runs while
// the layer is being computed, long before the first read-out request.
`timescale 1ns/1ps

module bias_read64
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 64
)(
    input  logic                    clk,
    input  logic                    clr,

    // host write port, one lane value per write (same contract as the old wide bias banks)
    input  logic                    wr_en,
    input  logic [10:0]             wr_addr,
    input  logic [6:0]              wr_idx,
    input  logic signed [ACC_W-1:0] wr_data,

    // layer bias word address: one word is LANES values (the compiler's stride is in words)
    input  logic [10:0]             read_base,
    output logic signed [ACC_W-1:0] bias[LANES],
    output logic                    ready,
    output logic                    loading
);

    localparam int unsigned NGRP = LANES / 4;
    localparam int unsigned GRPW = (NGRP > 1) ? $clog2(NGRP) : 1;

    // Four banks: bank b holds lanes with lane[1:0] == b. One row is four lanes.
    (* ram_style = "block" *) logic signed [ACC_W-1:0] b0 [0:255];
    (* ram_style = "block" *) logic signed [ACC_W-1:0] b1 [0:255];
    (* ram_style = "block" *) logic signed [ACC_W-1:0] b2 [0:255];
    (* ram_style = "block" *) logic signed [ACC_W-1:0] b3 [0:255];

    logic [11:0] wr_flat;
    assign wr_flat = 12'({wr_addr, 6'b0}) | 12'(wr_idx);

    logic signed [ACC_W-1:0] b0_q, b1_q, b2_q, b3_q;
    logic signed [ACC_W-1:0] cache[LANES];
    logic [10:0]             cached_base;
    logic [GRPW:0]           step;       // 0..NGRP
    logic [10:0]             row_addr;
    logic                    rd_en;
    logic                    ready_q;

    // The cache is immediately invalid when the requested base changes or a write is in flight. The
    // consumer never sees a stale "ready" for one clock after switching layers.
    assign ready   = ready_q && (read_base == cached_base) && !wr_en;
    assign loading = (step != '0);

    always_ff @(posedge clk) begin
        if (wr_en) begin
            case (wr_flat[1:0])
                2'd0: b0[int'(wr_flat[9:2])] <= wr_data;
                2'd1: b1[int'(wr_flat[9:2])] <= wr_data;
                2'd2: b2[int'(wr_flat[9:2])] <= wr_data;
                2'd3: b3[int'(wr_flat[9:2])] <= wr_data;
            endcase
        end
        if (rd_en) begin
            b0_q <= b0[int'(row_addr)];
            b1_q <= b1[int'(row_addr)];
            b2_q <= b2[int'(row_addr)];
            b3_q <= b3[int'(row_addr)];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            step        <= '0;
            cached_base <= '0;
            ready_q     <= 1'b0;
            rd_en       <= 1'b0;
            row_addr    <= '0;
            for (int k = 0; k < LANES; k++) cache[k] <= '0;
        end else begin
            // A host write invalidates the cache. A base change starts a new copy.
            if (wr_en || (read_base != cached_base) || !ready_q) begin
                if (step == '0) begin
                    cached_base <= read_base;
                    step        <= '0;
                    ready_q     <= 1'b0;
                end
            end

            if (!ready_q && step == '0 && !wr_en) begin
                // Issue row zero and enter the copy walk. The bank output is registered on the next edge.
                row_addr <= read_base[9:0] * 10'(NGRP);
                rd_en    <= 1'b1;
                step     <= GRPW'(1);
            end else if (loading) begin
                rd_en <= 1'b1;
                if (int'(step) > 1) begin
                    // Bank output holds group step-2; store it while issuing the next address.
                    int g;
                    g = int'(step) - 2;
                    cache[4*g + 0] <= b0_q;
                    cache[4*g + 1] <= b1_q;
                    cache[4*g + 2] <= b2_q;
                    cache[4*g + 3] <= b3_q;
                end
                if (int'(step) == int'(NGRP)) begin
                    // Last row has been issued. One more cycle captures it below.
                    step <= step + 1'b1;
                end else if (int'(step) < int'(NGRP)) begin
                    row_addr <= read_base[9:0] * 10'(NGRP) + 10'(step);
                    step <= step + 1'b1;
                end else begin
                    // step == NGRP+1: capture the last bank result and finish.
                    int g;
                    g = int'(NGRP) - 1;
                    cache[4*g + 0] <= b0_q;
                    cache[4*g + 1] <= b1_q;
                    cache[4*g + 2] <= b2_q;
                    cache[4*g + 3] <= b3_q;
                    step  <= '0;
                    rd_en <= 1'b0;
                    ready_q <= 1'b1;
                end
            end else begin
                rd_en <= 1'b0;
            end
        end
    end

    always_comb for (int k = 0; k < LANES; k++) bias[k] = cache[k];

endmodule
