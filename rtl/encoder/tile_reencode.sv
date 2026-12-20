// tile_reencode.sv
//
// Fabric decode-and-reencode of one 16x16 tile:
//   input:  16 forward records (row r = 16 values of one 1-D block, each record has its own scale)
//   output: 16 tile-encoded records with ONE shared tile scale, in row or transposed order.
//
// THE 256-VALUE BUFFER IS SIXTEEN 16-DEEP BANKS OF DISTRIBUTED RAM, NOT A 256x48 REGISTER ARRAY.
// The old array held one dynamic read per output position and synthesized to 72,621 LUT.  Here bank c holds
// column c (16 rows).  Reading a row is one read of all sixteen banks at the same address.  Reading a column is
// sixteen sequential reads of one bank.  The banks cost about 192 LUT of distributed RAM and leave the shared
// encoder and maximum unit as the only arithmetic.

`timescale 1ns/1ps

module tile_reencode
  import fpg4_pkg::*;
#(
    parameter int unsigned PW  = 7,
    parameter int unsigned TAW = 8
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     start,
    input  logic signed [8:0]        p_exp,
    input  logic                     up,
    input  logic                     transpose,

    // integer-tile input (rotation / dZ source); mutually exclusive with the forward-record stream
    input  logic                     int_mode,
    input  logic                     int_valid,
    output logic                     int_ready,
    input  logic [3:0]               int_row,
    input  logic signed [ACC_W-1:0]  int_v[BLOCK],
    input  logic                     emit_both,
    output logic                     out_col,

    input  logic                     in_valid,
    output logic                     in_ready,
    input  logic [71:0]              in_rec,

    output logic                     busy,
    output logic                     done,
    output logic [31:0]              tiles,
    output logic [31:0]              clips,

    output logic                     out_valid,
    input  logic                     out_ready,
    output logic [71:0]              out_rec,
    output logic [3:0]               out_idx,

    // shared encoder side (same contract as tile_encode's enc_*_o / amax_*_o)
    output logic                     enc_start_o,
    output logic signed [8:0]        enc_p_exp_o,
    output logic                     enc_up_o,
    output logic signed [ACC_W-1:0]  enc_v_o[BLOCK],
    output logic                     enc_vs_o[BLOCK],
    output logic signed [ACC_W-1:0]  enc_amax_o,
    output logic                     enc_amax_ok_o,
    input  payload_t                 enc_p_i[BLOCK],
    input  scale_t                   enc_scale_i,
    input  logic                     enc_clip_i,
    input  logic                     enc_done_i,
    output logic                     amax_start_o,
    output logic                     amax_valid_o,
    output logic                     amax_last_o,
    output logic signed [ACC_W-1:0]  amax_v_o[4],
    input  logic signed [ACC_W-1:0]  amax_mag_i,
    input  logic                     amax_done_i
);

    typedef enum logic [3:0] {
        S_IDLE, S_IN, S_DEC, S_DEC_TAIL, S_INT, S_FEED, S_WAITMAX,
        S_ROW_ADDR, S_ROW_CAP, S_COL_ADDR, S_COL_CAP,
        S_MAG, S_ENC_START, S_ENC_WAIT, S_EMIT
    } state_e;
    state_e st;

    logic signed [8:0]        p_q;
    logic                     up_q, tr_q, int_mode_q, both_q, pass_q;
    logic [4:0]               rec_cnt_q, max_row_q;
    logic [4:0]               dec_row_q;
    logic [3:0]               enc_rec_q, col_row_q;
    logic [1:0]               mg_step_q;
    logic signed [ACC_W-1:0]  amax_q;
    logic [63:0]              pay_now;
    logic [71:0]              rec_buf_q;
    logic [31:0]              tiles_q, clips_q;
    logic                     done_q;
    logic signed [ACC_W-1:0]  vals_q[BLOCK];
    logic signed [ACC_W-1:0]  enc_mag_q[BLOCK];
    logic [BLOCK-1:0]         enc_sgn_q;
    logic [71:0]              rec_q;
    logic [4:0]               idx_q;
    logic [3:0]               idx_p1, idx_p2;
    logic [1:0]               tail_cnt_q;

    // ------------------------------------------------------------------ decode input records, one value per clock
    // THE OLD DECODER USED SIXTEEN 64-BIT SHIFTERS IN ONE CLOCK (10,570 LUT, 24 ns).  This decoder is one
    // pipeline: stage one multiplies the small magnitude by the scale mantissa and forms the shift; stage two
    // shifts the small product into 48 bits.  The held record feeds one code per clock.
    logic                    dec_en;
    logic [3:0]              code_now;
    logic [3:0]              mag_lut;
    logic [2:0]              nscale;
    logic [9:0]              prod_c;
    logic signed [8:0]       sh_c;
    logic [6:0]              m_q;
    logic signed [8:0]       sh_q;
    logic                    sgn_q;
    logic                    valid1, valid2;
    logic signed [ACC_W-1:0] dec_v0;
    logic [8:0]              t_rnd;
    logic [47:0]             sh_res;

    always_comb begin
        code_now = 4'(rec_q[idx_q[3:0]*4 +: 4]);
        case (code_now[2:0])
            3'd0: mag_lut = 4'd0;
            3'd1: mag_lut = 4'd1;
            3'd2: mag_lut = 4'd2;
            3'd3: mag_lut = 4'd3;
            3'd4: mag_lut = 4'd4;
            3'd5: mag_lut = 4'd6;
            3'd6: mag_lut = 4'd8;
            default: mag_lut = 4'd12;
        endcase
        nscale = 3'd4 + {1'b0, rec_q[65:64]};
        prod_c = 10'(mag_lut) * 10'(nscale);
        sh_c   = $signed({3'b0, rec_q[71:66]}) + 9'sd34 - p_q;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            valid1 <= 1'b0;
            valid2 <= 1'b0;
            m_q    <= 7'd0;
            sh_q   <= 9'sd0;
            sgn_q  <= 1'b0;
            idx_p1 <= 4'd0;
            idx_p2 <= 4'd0;
            dec_v0 <= '0;
        end else begin
            valid1 <= dec_en;
            if (dec_en) begin
                m_q    <= prod_c[6:0];
                sh_q   <= sh_c;
                sgn_q  <= code_now[3];
                idx_p1 <= idx_q[3:0];
            end
            valid2 <= valid1;
            if (valid1) begin
                dec_v0 <= sgn_q ? -signed'(sh_res) : signed'(sh_res);
                idx_p2 <= idx_p1;
            end
        end
    end

    always_comb begin
        t_rnd = 9'd0;
        if (sh_q >= 9'sd0) begin
            if (sh_q > 9'sd47) sh_res = 48'd0;
            else               sh_res = 48'(m_q) << sh_q[5:0];
        end else begin
            case (-sh_q)
                9'd1: t_rnd = (9'(m_q) + 9'd1)  >> 1;
                9'd2: t_rnd = (9'(m_q) + 9'd2)  >> 2;
                9'd3: t_rnd = (9'(m_q) + 9'd4)  >> 3;
                9'd4: t_rnd = (9'(m_q) + 9'd8)  >> 4;
                9'd5: t_rnd = (9'(m_q) + 9'd16) >> 5;
                9'd6: t_rnd = (9'(m_q) + 9'd32) >> 6;
                9'd7: t_rnd = (9'(m_q) + 9'd64) >> 7;
                default: t_rnd = 9'd0;
            endcase
            sh_res = 48'(t_rnd);
        end
    end

    // ------------------------------------------------------------------ the 16 column banks
    // Bank c holds tile[row][c] at address row.  The decoder writes sixteen banks in one clock, one value per
    // column.  A row record reads all sixteen banks at address row.  A column record reads bank c at addresses
    // 0..15 one per two clocks (one address clock, one capture clock).
    logic [3:0]               rd_addr[BLOCK];
    logic signed [ACC_W-1:0]  bank_q[BLOCK];
    logic                     dec_we, int_take;
    assign dec_we   = ((st == S_DEC) || (st == S_DEC_TAIL)) && valid2;
    assign int_take = (st == S_INT) && int_valid;

    always_comb begin
        for (int c = 0; c < BLOCK; c++) begin
            rd_addr[c] = 4'd0;
        end
        if (st == S_ROW_ADDR || st == S_ROW_CAP) begin
            for (int c = 0; c < BLOCK; c++) rd_addr[c] = enc_rec_q;
        end else if (st == S_COL_ADDR || st == S_COL_CAP) begin
            for (int c = 0; c < BLOCK; c++) rd_addr[c] = col_row_q;
        end
    end

    generate
        for (genvar c = 0; c < BLOCK; c++) begin : g_bank
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] mem [0:15];
            always_ff @(posedge clk) begin
                if (int_take) mem[int_row] <= int_v[c];
                else if (dec_we && (idx_p2 == 4'(c))) mem[dec_row_q[3:0]] <= dec_v0;
                bank_q[c] <= mem[rd_addr[c]];
            end
        end
    endgenerate

    wire in_take = in_valid && in_ready;
    assign in_ready = (st == S_IN) && (rec_cnt_q < 5'd16);
    assign int_ready = (st == S_INT);
    assign dec_en   = (st == S_DEC) && (idx_q < 5'd16);

    // ------------------------------------------------------------------ maximum pass: four decoded values per clock
    logic signed [ACC_W-1:0] feed_v[4];
    always_comb begin
        for (int k = 0; k < 4; k++) feed_v[k] = vals_q[4*int'(mg_step_q) + k];
    end
    assign amax_start_o = (st == S_FEED) && (mg_step_q == 2'd0) && (max_row_q == 5'd0);
    assign amax_valid_o = (st == S_FEED);
    assign amax_last_o  = (st == S_FEED) && (mg_step_q == 2'd3) && (max_row_q == 5'd15);
    always_comb begin
        for (int k = 0; k < 4; k++) amax_v_o[k] = feed_v[k];
    end

    // ------------------------------------------------------------------ four shared magnitude units
    logic signed [ACC_W-1:0] mag_src[4];
    logic [ACC_W-1:0]        mag_w[4];
    always_comb begin
        for (int k = 0; k < 4; k++) mag_src[k] = vals_q[4*int'(mg_step_q) + k];
    end
    generate
        for (genvar g = 0; g < 4; g++) begin : g_mag
            mag48 u_mag (.v(mag_src[g]), .mag(mag_w[g]));
        end
    endgenerate

    always_comb begin
        for (int k = 0; k < BLOCK; k++) begin
            enc_v_o[k]  = signed'(enc_mag_q[k]);
            enc_vs_o[k] = enc_sgn_q[k];
        end
    end

    assign enc_start_o   = (st == S_ENC_START);
    assign enc_p_exp_o   = p_q;
    assign enc_up_o      = up_q;
    assign enc_amax_o    = amax_q;
    assign enc_amax_ok_o = 1'b1;

    always_comb begin
        pay_now = 64'd0;
        for (int k = 0; k < BLOCK; k++) pay_now[k*4 +: 4] = enc_p_i[k];
    end

    assign out_valid = (st == S_EMIT);
    assign out_rec   = rec_buf_q;
    assign out_idx   = enc_rec_q;
    assign out_col   = both_q ? pass_q : tr_q;
    assign busy      = (st != S_IDLE);
    assign done      = done_q;
    assign tiles     = tiles_q;
    assign clips     = clips_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= S_IDLE;
            p_q        <= '0;
            up_q       <= 1'b0;
            tr_q       <= 1'b0;
            int_mode_q <= 1'b0;
            both_q     <= 1'b0;
            pass_q     <= 1'b0;
            rec_cnt_q  <= 5'd0;
            rec_q      <= 72'd0;
            idx_q      <= 5'd0;
            tail_cnt_q <= 2'd0;
            max_row_q  <= 5'd0;
            dec_row_q  <= 5'd0;
            enc_rec_q  <= 4'd0;
            col_row_q  <= 4'd0;
            mg_step_q  <= 2'd0;
            amax_q     <= '0;
            rec_buf_q  <= 72'd0;
            tiles_q    <= 32'd0;
            clips_q    <= 32'd0;
            done_q     <= 1'b0;
            enc_sgn_q  <= '0;
            for (int i = 0; i < BLOCK; i++) begin
                vals_q[i]    <= '0;
                enc_mag_q[i] <= '0;
            end
        end else begin
            done_q <= 1'b0;

            // decode answer: write one bank and hold the value in vals_q
            if (((st == S_DEC) || (st == S_DEC_TAIL)) && valid2) begin
                vals_q[idx_p2] <= dec_v0;
            end

            case (st)
                S_IDLE: begin
                    if (start) begin
                        p_q        <= p_exp;
                        up_q       <= up;
                        tr_q       <= transpose;
                        int_mode_q <= int_mode;
                        both_q     <= emit_both;
                        pass_q     <= 1'b0;
                        rec_cnt_q  <= 5'd0;
                        max_row_q  <= 5'd0;
                        dec_row_q  <= 5'd0;
                        enc_rec_q  <= 4'd0;
                        col_row_q  <= 4'd0;
                        mg_step_q  <= 2'd0;
                        st         <= int_mode ? S_INT : S_IN;
                    end
                end
                S_INT: begin
                    if (int_valid) begin
                        for (int i = 0; i < BLOCK; i++) vals_q[i] <= int_v[i];
                        mg_step_q <= 2'd0;
                        st        <= S_FEED;
                    end
                end
                S_IN: begin
                    if (in_take) begin
                        rec_q     <= in_rec;
                        rec_cnt_q <= rec_cnt_q + 5'd1;
                        idx_q     <= 5'd0;
                        st        <= S_DEC;
                    end
                end
                S_DEC: begin
                    if (idx_q == 5'd15) begin
                        idx_q      <= 5'd16;
                        tail_cnt_q <= 2'd0;
                        st         <= S_DEC_TAIL;
                    end else begin
                        idx_q <= idx_q + 5'd1;
                    end
                end
                S_DEC_TAIL: begin
                    if (tail_cnt_q == 2'd1) begin
                        dec_row_q <= dec_row_q + 5'd1;
                        mg_step_q <= 2'd0;
                        st        <= S_FEED;
                    end else begin
                        tail_cnt_q <= tail_cnt_q + 2'd1;
                    end
                end
                S_FEED: begin
                    if (mg_step_q == 2'd3) begin
                        mg_step_q <= 2'd0;
                        if (max_row_q == 5'd15) begin
                            st <= S_WAITMAX;
                        end else begin
                            max_row_q <= max_row_q + 5'd1;
                            st        <= int_mode_q ? S_INT : S_IN;
                        end
                    end else begin
                        mg_step_q <= mg_step_q + 2'd1;
                    end
                end
                S_WAITMAX: begin
                    if (amax_done_i) begin
                        amax_q     <= ACC_W'(amax_mag_i);
                        enc_rec_q  <= 4'd0;
                        col_row_q  <= 4'd0;
                        mg_step_q  <= 2'd0;
                        if (both_q) begin
                            pass_q <= 1'b0;
                            st     <= S_ROW_ADDR;
                        end else begin
                            st     <= tr_q ? S_COL_ADDR : S_ROW_ADDR;
                        end
                    end
                end
                S_ROW_ADDR: begin
                    st <= S_ROW_CAP;
                end
                S_ROW_CAP: begin
                    for (int i = 0; i < BLOCK; i++) vals_q[i] <= bank_q[i];
                    mg_step_q <= 2'd0;
                    st        <= S_MAG;
                end
                S_COL_ADDR: begin
                    st <= S_COL_CAP;
                end
                S_COL_CAP: begin
                    vals_q[col_row_q] <= bank_q[enc_rec_q];
                    if (col_row_q == 4'd15) begin
                        col_row_q <= 4'd0;
                        mg_step_q <= 2'd0;
                        st        <= S_MAG;
                    end else begin
                        col_row_q <= col_row_q + 4'd1;
                        st        <= S_COL_ADDR;
                    end
                end
                S_MAG: begin
                    for (int i = 0; i < BLOCK - 4; i++) enc_mag_q[i] <= enc_mag_q[i + 4];
                    for (int i = 0; i < 4; i++) enc_mag_q[BLOCK - 4 + i] <= signed'(mag_w[i]);
                    for (int i = 0; i < BLOCK - 4; i++) enc_sgn_q[i] <= enc_sgn_q[i + 4];
                    for (int i = 0; i < 4; i++) enc_sgn_q[BLOCK - 4 + i] <= mag_src[i][ACC_W-1];
                    if (mg_step_q == 2'd3) begin
                        mg_step_q <= 2'd0;
                        st        <= S_ENC_START;
                    end else begin
                        mg_step_q <= mg_step_q + 2'd1;
                    end
                end
                S_ENC_START: begin
                    st <= S_ENC_WAIT;
                end
                S_ENC_WAIT: begin
                    if (enc_done_i) begin
                        rec_buf_q <= {enc_scale_i, pay_now};
                        if (enc_clip_i) clips_q <= clips_q + 32'd1;
                        st <= S_EMIT;
                    end
                end
                S_EMIT: begin
                    if (out_ready) begin
                        if (enc_rec_q == 4'd15) begin
                            if (both_q && !pass_q) begin
                                pass_q    <= 1'b1;
                                enc_rec_q <= 4'd0;
                                col_row_q <= 4'd0;
                                mg_step_q <= 2'd0;
                                st        <= S_COL_ADDR;
                            end else begin
                                tiles_q <= tiles_q + 32'd1;
                                done_q  <= 1'b1;
                                st      <= S_IDLE;
                            end
                        end else begin
                            enc_rec_q <= enc_rec_q + 4'd1;
                            col_row_q <= 4'd0;
                            mg_step_q <= 2'd0;
                            st        <= (both_q ? pass_q : tr_q) ? S_COL_ADDR : S_ROW_ADDR;
                        end
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
