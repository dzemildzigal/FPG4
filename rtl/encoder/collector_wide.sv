// collector_wide.sv
//
// THE COLLECTOR FOR LANES > 4 (docs/rtl-plan.md 5.191.3).
//
// The read-out produces LANES values per address, four lanes per clock on the group lane stream, and the shared
// encoder still takes a block of sixteen values with four magnitude units. The old shape held every lane in a
// raw shelf and used a LANES-to-one read multiplexer to pick four values at a time. That multiplexer grows with
// LANES and costs thousands of LUTs at 64 lanes.
//
// FOUR SMALL BANKS REPLACE THE WIDE SHELF. Lane i is captured on the group stream into bank i[1:0] at row i>>2.
// A group of four values is four banks read at one row address; no multiplexer exists over the lane count. The
// banks are small distributed RAMs (4 x 48 bits x LANES/4 at most), so the area stays small as LANES grows.
//
// PING-PONG AT LANES >= 16. The read-out sends one address in LANES/4 clocks while the encoder now works on
// the previous full row. One bank set made the read-out wait for the whole encode of four blocks and cost 2,400
// clocks per 16-image batch on the board. Two bank sets let the serial capture of the next address overlap the
// encoder pass of the previous one; `full` rises only when both sets hold an unfinished row.
//
// The handshake matches `collector`: full is high when both wide buffers are occupied (or one buffer for the
// narrow build), start pulses once per block; done comes from the encoder.
`timescale 1ns/1ps

module collector_wide
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 8,
    parameter int unsigned BLOCK = 16
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    rot,          // 1 = forward Hadamard rotation before the encoder
    input  logic                    v_valid,      // an address row is complete (o_valid && feed_enc)
    input  logic                    ser_valid,    // one group of four lane values
    input  logic [7:0]              ser_idx,      // first lane number of that group
    input  logic signed [ACC_W-1:0] ser_data[4],
    output logic signed [ACC_W-1:0] q[BLOCK],
    output logic                    qs[BLOCK],
    output logic [BLOCK-1:0]        qpos,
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
    localparam bit PINGPONG = (LANES >= BLOCK);

    generate
        if (PINGPONG) begin : g_pp
            // FOUR BANKED DISTRIBUTED RAMS FOR EACH OF TWO BUFFERS. The write side owns the capture buffer;
            // the encoder state machine owns the processing buffer.
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank0_a [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank1_a [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank2_a [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank3_a [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank0_b [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank1_b [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank2_b [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank3_b [0:RAW_ROWS-1];

            typedef enum logic [3:0] {C_IDLE, C_MAG, C_WAITMAX, C_ENC, C_WAITENC,
                                      C_ROT_CAP, C_ROT_GO, C_ROT_WAIT, C_ROT_OUT, C_ROT_MAG} state_e;
            state_e st;
            logic signed [ACC_W-1:0] mag_shelf[0:BLOCK-1];
            logic [BLOCK-1:0]        sgn_shelf;
            logic [BLOCK-1:0]        pos_shelf;
            logic [2:0]              blk_q;
            logic [2:0]              mag_step;
            logic [1:0]              mag_sub;
            logic                    amax_ok_q;
            logic                    send_q;
            logic [7:0]              drops_q;
            logic                    cap_bank_q, proc_bank_q;
            logic [1:0]              full_q;

            logic [RW-1:0]           wr_row;
            logic [RW-1:0]           row_rd;
            logic signed [ACC_W-1:0] raw_pick[4];
            logic [ACC_W-1:0]        mag_w[4];

            // forward rotation: stream raw signed values into the serial butterfly one per clock, run it, stream the
            // results out into a 16-entry shift register, then apply the signs on readout.
            logic signed [ACC_W-1:0] rot_out[0:BLOCK-1];
            logic [15:0]             rot_sgn_q;
            logic [3:0]              rot_ld_q;
            logic                    had_load, had_start, had_busy, had_done;
            logic signed [ACC_W-1:0] had_load_x;
            logic [3:0]              had_rd_idx;
            logic signed [ACC_W+3:0] had_rd_y;
            logic signed [ACC_W-1:0] rot_g_val[4];
            logic [3:0]              rot_g_sign;
            hadamard16_ser #(.W(ACC_W), .OW(ACC_W+4)) u_had (
                .clk(clk), .clr(clr),
                .load_en(had_load), .load_idx(rot_ld_q), .load_x(had_load_x), .in_sign(16'd0),
                .start(had_start), .busy(had_busy), .done_o(had_done),
                .rd_idx(had_rd_idx), .rd_y(had_rd_y));
            assign had_load   = (st == C_ROT_CAP);
            assign had_load_x = raw_pick[rot_ld_q[1:0]];
            assign had_start  = (st == C_ROT_GO);
            assign had_rd_idx = rot_ld_q;
            always_comb begin
                for (int k = 0; k < 4; k++) begin
                    rot_g_val[k]  = ACC_W'(signed'(rot_out[k]));
                    rot_g_sign[k] = rot_g_val[k][ACC_W-1] ^ rot_sgn_q[k];
                    max_v[k]      = (st == C_ROT_MAG) ? rot_g_val[k] : raw_pick[k];
                end
            end

            assign wr_row = RW'(ser_idx >> 2);
            always_ff @(posedge clk) begin
                if (!clr && ser_valid) begin
                    if (!cap_bank_q) begin
                        bank0_a[int'(wr_row)] <= ser_data[0];
                        bank1_a[int'(wr_row)] <= ser_data[1];
                        bank2_a[int'(wr_row)] <= ser_data[2];
                        bank3_a[int'(wr_row)] <= ser_data[3];
                    end else begin
                        bank0_b[int'(wr_row)] <= ser_data[0];
                        bank1_b[int'(wr_row)] <= ser_data[1];
                        bank2_b[int'(wr_row)] <= ser_data[2];
                        bank3_b[int'(wr_row)] <= ser_data[3];
                    end
                end
            end

            assign row_rd = (st == C_ROT_CAP) ? ((RW'(blk_q) << 2) + RW'(rot_ld_q[3:2]))
                                              : ((RW'(blk_q) << 2) + RW'(mag_step));
            always_comb begin
                if (!proc_bank_q) begin
                    raw_pick[0] = bank0_a[int'(row_rd)];
                    raw_pick[1] = bank1_a[int'(row_rd)];
                    raw_pick[2] = bank2_a[int'(row_rd)];
                    raw_pick[3] = bank3_a[int'(row_rd)];
                end else begin
                    raw_pick[0] = bank0_b[int'(row_rd)];
                    raw_pick[1] = bank1_b[int'(row_rd)];
                    raw_pick[2] = bank2_b[int'(row_rd)];
                    raw_pick[3] = bank3_b[int'(row_rd)];
                end
            end

            always_comb for (int k = 0; k < 4; k++) mag_w[k] = ACC_W'(mag_now[k]);
            assign max_start = ((st == C_MAG) && (mag_step == 3'd0)) ||
                               ((st == C_ROT_MAG) && (mag_step == 3'd0) && (mag_sub == 2'd0));
            assign max_valid = (st == C_MAG) || ((st == C_ROT_MAG) && (mag_sub == 2'd0));
            assign max_last  = ((st == C_MAG) && (mag_step == 3'd3)) ||
                               ((st == C_ROT_MAG) && (mag_step == 3'd3) && (mag_sub == 2'd0));

            always_comb begin
                for (int i = 0; i < BLOCK; i++) begin
                    q[i]  = mag_shelf[i];
                    qs[i] = sgn_shelf[i];
                end
            end
            assign qpos = pos_shelf;

            assign amax_ok = amax_ok_q;
            assign full    = full_q[0] && full_q[1];
            assign start   = (st == C_ENC);
            assign send    = send_q;
            assign groups  = (st != C_IDLE || full_q != 2'b00) ? 2'd1 : 2'd0;
            assign drops   = {24'd0, drops_q};

            always_ff @(posedge clk) begin
                if (clr) begin
                    st         <= C_IDLE;
                    blk_q      <= 3'd0;
                    mag_step   <= 3'd0;
                    amax_ok_q  <= 1'b0;
                    send_q     <= 1'b0;
                    drops_q    <= 8'd0;
                    sgn_shelf  <= '0;
                    pos_shelf  <= '0;
                    rot_sgn_q  <= 16'd0;
                    rot_ld_q   <= 4'd0;
                    mag_sub    <= 2'd0;
                    for (int i = 0; i < BLOCK; i++) mag_shelf[i] <= '0;
                    cap_bank_q <= 1'b0;
                    proc_bank_q <= 1'b0;
                    full_q     <= 2'b00;
                end else begin
                    send_q <= 1'b0;
                    if (amax_done) amax_ok_q <= 1'b1;
                    if (amax_take) amax_ok_q <= 1'b0;

                    // CAPTURE SIDE. The serial banks were written by the always_ff above. A complete row marks
                    // its buffer full and hands the next row the other buffer.
                    if (v_valid) begin
                        if (!full_q[cap_bank_q]) begin
                            if (!cap_bank_q) full_q[0] <= 1'b1;
                            else             full_q[1] <= 1'b1;
                            cap_bank_q <= ~cap_bank_q;
                        end else begin
                            if (drops_q != 8'hFF) drops_q <= drops_q + 8'd1;
                        end
                    end

                    // ENCODER SIDE. One processing buffer at a time, four blocks in sequence for LANES=64.
                    case (st)
                        C_IDLE: begin
                            if (full_q[proc_bank_q]) begin
                                blk_q     <= 3'd0;
                                mag_step  <= 3'd0;
                                mag_sub   <= 2'd0;
                                rot_ld_q  <= 4'd0;
                                st        <= rot ? C_ROT_CAP : C_MAG;
                            end
                        end
                        C_MAG: begin
                            for (int k = 0; k < 4; k++) begin
                                int sidx;
                                sidx = int'(mag_step) * 4 + k;
                                mag_shelf[sidx] <= signed'(mag_w[k]);
                                sgn_shelf[sidx] <= raw_pick[k][ACC_W-1];
                                pos_shelf[sidx] <= (raw_pick[k] != '0) && !raw_pick[k][ACC_W-1];
                            end
                            if (mag_step == 3'd3) st <= C_WAITMAX;
                            else                  mag_step <= mag_step + 3'd1;
                        end
                        C_ROT_CAP: begin
                            if (rot_ld_q == 4'd15) begin
                                rot_ld_q  <= 4'd0;
                                rot_sgn_q <= 16'hd4a5;
                                st        <= C_ROT_GO;
                            end else begin
                                rot_ld_q <= rot_ld_q + 4'd1;
                            end
                        end
                        C_ROT_GO: begin
                            st <= C_ROT_WAIT;
                        end
                        C_ROT_WAIT: begin
                            if (had_done) begin
                                rot_ld_q <= 4'd0;
                                st       <= C_ROT_OUT;
                            end
                        end
                        C_ROT_OUT: begin
                            for (int i = 0; i < BLOCK - 1; i++) rot_out[i] <= rot_out[i + 1];
                            rot_out[BLOCK - 1] <= had_rd_y[ACC_W-1:0];
                            if (rot_ld_q == 4'd15) begin
                                rot_ld_q <= 4'd0;
                                mag_step <= 3'd0;
                                mag_sub  <= 2'd0;
                                st       <= C_ROT_MAG;
                            end else begin
                                rot_ld_q <= rot_ld_q + 4'd1;
                            end
                        end
                        C_ROT_MAG: begin
                            if (mag_sub == 2'd0) begin
                                for (int k = 0; k < 4; k++) begin
                                    int sidx;
                                    sidx = int'(mag_step) * 4 + k;
                                    mag_shelf[sidx] <= signed'(mag_w[k]);
                                    sgn_shelf[sidx] <= rot_g_sign[k];
                                    pos_shelf[sidx] <= (rot_g_val[k] != '0) && !rot_g_sign[k];
                                end
                            end
                            // one shift mode only: the same left-shift register as C_ROT_OUT, four shifts per group
                            for (int i = 0; i < BLOCK - 1; i++) rot_out[i] <= rot_out[i + 1];
                            rot_out[BLOCK - 1] <= had_rd_y[ACC_W-1:0];
                            if (mag_step == 3'd3 && mag_sub == 2'd0) begin
                                mag_step <= 3'd0;
                                mag_sub  <= 2'd0;
                                st       <= C_WAITMAX;
                            end else if (mag_sub == 2'd3) begin
                                mag_sub  <= 2'd0;
                                mag_step <= mag_step + 3'd1;
                                rot_sgn_q <= {4'd0, rot_sgn_q[15:4]};
                            end else begin
                                mag_sub <= mag_sub + 2'd1;
                            end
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
                                if ((int'(blk_q) + 1) < int'(NBLK)) begin
                                    blk_q    <= blk_q + 3'd1;
                                    mag_step <= 3'd0;
                                    mag_sub  <= 2'd0;
                                    rot_ld_q <= 4'd0;
                                    st       <= rot ? C_ROT_CAP : C_MAG;
                                end else begin
                                    // FREE THE PROCESSED BUFFER AND TAKE THE NEXT ONE.
                                    if (!proc_bank_q) full_q[0] <= 1'b0;
                                    else              full_q[1] <= 1'b0;
                                    proc_bank_q <= ~proc_bank_q;
                                    st          <= C_IDLE;
                                end
                            end
                        end
                        default: st <= C_IDLE;
                    endcase
                end
            end
        end else begin : g_narrow
            // THE ORIGINAL SINGLE-BUFFER PATH FOR LANES BELOW 16. The narrow build can need several arrivals
            // to fill one block, so it keeps the fill counter and the packed base pointer unchanged.
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank0 [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank1 [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank2 [0:RAW_ROWS-1];
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] bank3 [0:RAW_ROWS-1];

            typedef enum logic [2:0] {C_IDLE, C_MAG, C_WAITMAX, C_ENC, C_WAITENC} state_e;
            state_e st;
            logic signed [ACC_W-1:0] mag_shelf[0:BLOCK-1];
            logic [BLOCK-1:0]        sgn_shelf;
            logic [BLOCK-1:0]        pos_shelf;
            logic [2:0]              fill_g;
            logic [2:0]              blk_q;
            logic [2:0]              mag_step;
            logic [RW-1:0]           wr_base_q;
            logic                    amax_ok_q;
            logic                    send_q;
            logic [7:0]              drops_q;

            logic [RW:0]             wr_row_full;
            logic [RW-1:0]           wr_row;
            logic [RW-1:0]           row_rd;
            logic signed [ACC_W-1:0] raw_pick[4];
            logic [ACC_W-1:0]        mag_w[4];

            assign wr_row_full = (RW+1)'(wr_base_q) + (RW+1)'(ser_idx >> 2);
            assign wr_row      = wr_row_full[RW-1:0];

            always_ff @(posedge clk) begin
                if (!clr && ser_valid) begin
                    bank0[int'(wr_row)] <= ser_data[0];
                    bank1[int'(wr_row)] <= ser_data[1];
                    bank2[int'(wr_row)] <= ser_data[2];
                    bank3[int'(wr_row)] <= ser_data[3];
                end
            end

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
            assign qpos = pos_shelf;

            assign amax_ok = amax_ok_q;
            assign full    = (st != C_IDLE);
            assign start   = (st == C_ENC);
            assign send    = send_q;
            assign groups  = (st == C_IDLE) ? {1'b0, fill_g[0]} : 2'd1;
            assign drops   = {24'd0, drops_q};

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
                    drops_q    <= 8'd0;
                    sgn_shelf  <= '0;
                    pos_shelf  <= '0;
                    for (int i = 0; i < BLOCK; i++) mag_shelf[i] <= '0;
                end else begin
                    send_q <= 1'b0;

                    if (amax_done) amax_ok_q <= 1'b1;
                    if (amax_take) amax_ok_q <= 1'b0;

                    if (v_valid && !accept_v) if (drops_q != 8'hFF) drops_q <= drops_q + 8'd1;
                    if (v_valid && (st == C_IDLE) && (int'(fill_g) >= int'(SUBG))) begin
                        if (drops_q != 8'hFF) drops_q <= drops_q + 8'd1;
                    end

                    case (st)
                        C_IDLE: begin
                            if (accept_v) begin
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

                        C_MAG: begin
                            for (int k = 0; k < 4; k++) begin
                                int sidx;
                                sidx = int'(mag_step) * 4 + k;
                                mag_shelf[sidx] <= signed'(mag_w[k]);
                                sgn_shelf[sidx] <= raw_pick[k][ACC_W-1];
                                pos_shelf[sidx] <= (raw_pick[k] != '0) && !raw_pick[k][ACC_W-1];
                                pos_shelf[sidx] <= (raw_pick[k] != '0) && !raw_pick[k][ACC_W-1];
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
                                fill_g    <= 3'd0;
                                wr_base_q <= '0;
                                st        <= C_IDLE;
                            end
                        end

                        default: st <= C_IDLE;
                    endcase
                end
            end
        end
    endgenerate

endmodule
