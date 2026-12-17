// collector_wide.sv
//
// THE COLLECTOR FOR LANES > 4 (docs/rtl-plan.md 5.191.3).
//
// The read-out produces LANES values per address, one lane per clock on the serial lane stream, and the shared
// encoder still takes a block of sixteen values with four magnitude units. The old shape held every lane in a
// raw shelf and used a LANES-to-one read multiplexer to pick four values at a time. That multiplexer grows with
// LANES and costs thousands of LUTs at 64 lanes.
//
// FOUR SMALL BANKS REPLACE THE WIDE SHELF. Lane i is captured on the serial stream into bank i[1:0] at row i>>2.
// A group of four values is four banks read at one row address; no multiplexer exists over the lane count. The
// banks are small distributed RAMs (4 x 48 bits x LANES/4 at most), so the area stays small as LANES grows.
//
// The handshake matches `collector`: full is high from the clock a block is complete until its encoder result is
// handed on; start pulses once per block; done comes from the encoder.
`timescale 1ns/1ps

module collector_wide
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 8,
    parameter int unsigned BLOCK = 16
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    v_valid,      // an address row is complete (o_valid && feed_enc)
    input  logic                    ser_valid,    // one lane value, in lane order
    input  logic [7:0]              ser_idx,      // that lane number
    input  logic signed [ACC_W-1:0] ser_data,
    output logic signed [ACC_W-1:0] q[BLOCK],
    output logic                    qs[BLOCK],
    input  logic signed [ACC_W-1:0] amax,
    output logic                    amax_ok,
    input  logic                    amax_take,
    input  logic                    amax_done,
    output logic                    max_start,
    output logic                    max_valid,
    output logic                    max_last,
    output logic signed [ACC_W-1:0] max_v[4],
    input  logic signed [ACC_W-1:0] mag_now[4],
    output logic                    full,
    output logic                    start,
    input  logic                    done,
    output logic                    send,
    output logic [1:0]              groups,
    output logic [31:0]             drops
);

    localparam int unsigned SUBG = (LANES < BLOCK) ? (BLOCK / LANES) : 1; // arrivals per block when LANES < 16
    localparam int unsigned NBLK = (LANES >= BLOCK) ? (LANES / BLOCK) : 1; // blocks per arrival when LANES >= 16
    localparam int unsigned RAW_ROWS = (LANES >= BLOCK) ? (LANES / 4) : (BLOCK / 4);
    localparam int unsigned RW = (RAW_ROWS > 1) ? $clog2(RAW_ROWS) : 1;

    typedef enum logic [2:0] {C_IDLE, C_MAG, C_WAITMAX, C_ENC, C_WAITENC} state_e;
    state_e st;

    // FOUR BANKED DISTRIBUTED RAMS. Each bank stores one low bit of the lane index; the row address is lane/4.
    (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank0 [0:RAW_ROWS-1];
    (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank1 [0:RAW_ROWS-1];
    (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank2 [0:RAW_ROWS-1];
    (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank3 [0:RAW_ROWS-1];

    logic signed [ACC_W-1:0] mag_shelf[0:BLOCK-1];
    logic [BLOCK-1:0]        sgn_shelf;
    logic [2:0]              fill_g;
    logic [2:0]              blk_q;
    logic [2:0]              mag_step;
    logic [RW-1:0]           wr_base_q;
    logic                    amax_ok_q;
    logic                    send_q;
    logic [31:0]             drops_q;

    logic [RW:0]             wr_row_full;
    logic [RW-1:0]           wr_row;
    logic [RW-1:0]           row_rd;
    logic signed [ACC_W-1:0] raw_pick[4];
    logic [ACC_W-1:0]        mag_w[4];

    // SERIAL CAPTURE: lane i goes into bank i[1:0] at row (base + i/4).
    assign wr_row_full = (RW+1)'(wr_base_q) + (RW+1)'(ser_idx >> 2);
    assign wr_row      = wr_row_full[RW-1:0];

    wire wr_b0 = ser_valid && (ser_idx[1:0] == 2'd0);
    wire wr_b1 = ser_valid && (ser_idx[1:0] == 2'd1);
    wire wr_b2 = ser_valid && (ser_idx[1:0] == 2'd2);
    wire wr_b3 = ser_valid && (ser_idx[1:0] == 2'd3);

    always_ff @(posedge clk) begin
        if (!clr) begin
            if (wr_b0) bank0[int'(wr_row)] <= ser_data;
            if (wr_b1) bank1[int'(wr_row)] <= ser_data;
            if (wr_b2) bank2[int'(wr_row)] <= ser_data;
            if (wr_b3) bank3[int'(wr_row)] <= ser_data;
        end
    end

    // FOUR VALUES PER CLOCK: one from each bank at the current row.
    assign row_rd = (RW'(blk_q) << 2) + RW'(mag_step);
    always_comb begin
        raw_pick[0] = bank0[int'(row_rd)];
        raw_pick[1] = bank1[int'(row_rd)];
        raw_pick[2] = bank2[int'(row_rd)];
        raw_pick[3] = bank3[int'(row_rd)];
    end

    always_comb for (int k = 0; k < 4; k++) mag_w[k] = ACC_W'(mag_now[k]);

    assign max_start = (st == C_MAG) && (mag_step == 3'd0);
    assign max_valid = (st == C_MAG);
    assign max_last  = (st == C_MAG) && (mag_step == 3'd3);
    always_comb for (int k = 0; k < 4; k++) max_v[k] = raw_pick[k];

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            q[i]  = mag_shelf[i];
            qs[i] = sgn_shelf[i];
        end
    end

    assign amax_ok = amax_ok_q;
    assign full    = (st != C_IDLE);
    assign start   = (st == C_ENC);
    assign send    = send_q;
    assign groups  = (st == C_IDLE) ? {1'b0, fill_g[0]} : 2'd1;
    assign drops   = drops_q;

    logic accept_v;
    assign accept_v = v_valid && (st == C_IDLE);

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= C_IDLE;
            fill_g     <= 3'd0;
            blk_q      <= 3'd0;
            mag_step   <= 3'd0;
            wr_base_q  <= '0;
            amax_ok_q  <= 1'b0;
            send_q     <= 1'b0;
            drops_q    <= 32'd0;
            sgn_shelf  <= '0;
            for (int i = 0; i < BLOCK; i++) mag_shelf[i] <= '0;
        end else begin
            send_q <= 1'b0;

            if (amax_done) amax_ok_q <= 1'b1;
            if (amax_take) amax_ok_q <= 1'b0;

            if (v_valid && !accept_v) drops_q <= drops_q + 32'(LANES);
            if (v_valid && (st == C_IDLE) && (LANES < BLOCK) && (int'(fill_g) >= int'(SUBG))) begin
                drops_q <= drops_q + 32'(LANES);
            end

            case (st)
                C_IDLE: begin
                    if (accept_v) begin
                        if (LANES >= BLOCK) begin
                            blk_q    <= 3'd0;
                            mag_step <= 3'd0;
                            st       <= C_MAG;
                        end else begin
                            if (int'(fill_g) + 1 >= int'(SUBG)) begin
                                fill_g    <= 3'd0;
                                wr_base_q <= '0;
                                blk_q     <= 3'd0;
                                mag_step  <= 3'd0;
                                st        <= C_MAG;
                            end else begin
                                fill_g    <= fill_g + 3'd1;
                                wr_base_q <= wr_base_q + RW'(LANES / 4);
                            end
                        end
                    end
                end

                C_MAG: begin
                    for (int k = 0; k < 4; k++) begin
                        int sidx;
                        sidx = int'(mag_step) * 4 + k;
                        mag_shelf[sidx] <= signed'(mag_w[k]);
                        sgn_shelf[sidx] <= raw_pick[k][ACC_W-1];
                    end
                    if (mag_step == 3'd3) st <= C_WAITMAX;
                    else                  mag_step <= mag_step + 3'd1;
                end

                C_WAITMAX: begin
                    if (amax_done) st <= C_ENC;
                end

                C_ENC: begin
                    st <= C_WAITENC;
                end

                C_WAITENC: begin
                    if (done) begin
                        send_q <= 1'b1;
                        if ((LANES >= BLOCK) && ((int'(blk_q) + 1) < int'(NBLK))) begin
                            blk_q    <= blk_q + 3'd1;
                            mag_step <= 3'd0;
                            st       <= C_MAG;
                        end else begin
                            fill_g    <= 3'd0;
                            wr_base_q <= '0;
                            st        <= C_IDLE;
                        end
                    end
                end

                default: st <= C_IDLE;
            endcase
        end
    end

endmodule
