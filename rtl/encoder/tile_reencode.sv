// tile_reencode.sv
//
// Fabric decode-and-reencode of one 16x16 tile:
//   input:  16 forward records (row r = 16 values of one 1-D block, each record has its own scale)
//   output: 16 tile-encoded records with ONE shared tile scale, in row or transposed order.
//
// THE 256-VALUE TILE LIVES IN SIXTEEN 16-DEEP BANKS OF DISTRIBUTED RAM.  The old 256x48 register array
// synthesized to 72,621 LUT.  The banked decoder brought that to about 5,000 LUT, and this version removes the
// extra 16x48 row register that held a copy of the tile: the banks are read directly for the maximum pass and
// for both the row and the column encode passes.  One shared address drives all sixteen banks.
//
// THE DECODER IS ONE PIPELINED VALUE PER CLOCK.  Stage one multiplies the small magnitude by the scale mantissa
// and forms the shift; stage two shifts the small product into 48 bits.  The held record feeds one code per
// clock.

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
    input  logic [3:0]               int_col,
    input  logic signed [ACC_W-1:0]  int_d,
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
        S_IDLE, S_IN, S_DEC, S_DEC_TAIL, S_INT, S_MAX_ADDR, S_MAX_FEED, S_WAITMAX,
        S_ROW_ADDR, S_ROW_MAG, S_COL_ADDR, S_COL_CAP, S_ENC_START, S_ENC_WAIT, S_EMIT
    } state_e;
    state_e st;

    logic signed [8:0]        p_q;
    logic                     up_q, tr_q, int_mode_q, both_q, pass_q;
    logic [4:0]               rec_cnt_q;
    logic [7:0]               int_cnt_q;
    logic [3:0]               dec_row_q, enc_rec_q, ser_idx_q;
    logic [4:0]               idx_q;
    logic [3:0]               idx_p1, idx_p2;
    logic [1:0]               tail_cnt_q;
    logic [4:0]               max_row_q;
    logic [1:0]               mg_step_q;
    logic signed [ACC_W-1:0]  amax_q;
    logic [63:0]              pay_now;
    logic [71:0]              rec_buf_q;
    logic [31:0]              tiles_q, clips_q;
    logic                     done_q;
    logic signed [ACC_W-1:0]  enc_mag_q[BLOCK];
    logic [BLOCK-1:0]         enc_sgn_q;
    logic [71:0]              rec_q;
    logic                     dec_en, dec_we, int_take;

    // ------------------------------------------------------------------ decode input records, one value per clock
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

    // ------------------------------------------------------------------ FOUR COLUMN-GROUP BANKS
    // Bank b holds columns 4*g+b at address {row, g}. Reading all four banks at one address returns the four
    // columns of group g in parallel, so the maximum pass needs no 16-to-1 output multiplexer. The serial row
    // and column passes select one of the four bank outputs with a 4-to-1 multiplexer.
    logic [5:0]              rd_slot;
    logic [5:0]              wr_slot;
    logic signed [ACC_W-1:0] bank_q[4];

    always_comb begin
        case (st)
            S_MAX_ADDR: rd_slot = {max_row_q[3:0], 2'd0};
            S_MAX_FEED: rd_slot = {max_row_q[3:0], 2'(mg_step_q + 2'd1)};
            S_ROW_ADDR: rd_slot = {enc_rec_q, 2'd0};
            S_ROW_MAG:  rd_slot = {enc_rec_q, 2'((ser_idx_q + 4'd1) >> 2)};
            S_COL_ADDR, S_COL_CAP: rd_slot = {ser_idx_q, enc_rec_q[3:2]};
            default:               rd_slot = 6'd0;
        endcase
    end

    assign dec_we   = ((st == S_DEC) || (st == S_DEC_TAIL)) && valid2;
    assign int_take = (st == S_INT) && int_valid;
    logic write_en;
    logic [3:0] write_addr;
    logic [3:0] write_col;
    logic signed [ACC_W-1:0] write_data;
    assign write_en   = int_take || dec_we;
    assign write_addr = int_take ? int_row : dec_row_q;
    assign write_col  = int_take ? int_col : idx_p2;
    assign write_data = int_take ? int_d : dec_v0;
    assign wr_slot    = {write_addr, write_col[3:2]};

    generate
        for (genvar b = 0; b < 4; b++) begin : g_bank
            (* ram_style = "block" *) logic signed [ACC_W-1:0] mem [0:63];
            logic we_b;
            assign we_b = write_en && (write_col[1:0] == 2'(b));
            always_ff @(posedge clk) begin
                if (we_b) mem[wr_slot] <= write_data;
                bank_q[b] <= mem[rd_slot];
            end
        end
    endgenerate

    wire in_take = in_valid && in_ready;
    assign in_ready = (st == S_IN) && (rec_cnt_q < 5'd16);
    assign int_ready = (st == S_INT);
    assign dec_en   = (st == S_DEC) && (idx_q < 5'd16);

    // ------------------------------------------------------------------ maximum pass: four values per clock
    always_comb begin
        for (int k = 0; k < 4; k++) amax_v_o[k] = bank_q[k];
    end
    assign amax_start_o = (st == S_MAX_FEED) && (mg_step_q == 2'd0) && (max_row_q == 5'd0);
    assign amax_valid_o = (st == S_MAX_FEED);
    assign amax_last_o  = (st == S_MAX_FEED) && (mg_step_q == 2'd3) && (max_row_q == 5'd15);

    // one serial magnitude unit for both row and column encode passes
    logic [1:0]              ser_bank;
    logic signed [ACC_W-1:0] ser_v;
    logic [ACC_W-1:0]        ser_mag;
    logic                    shift_en;
    assign ser_bank = (st == S_ROW_MAG) ? ser_idx_q[1:0] : enc_rec_q[1:0];
    assign ser_v    = bank_q[ser_bank];
    mag48 u_mag_ser (.v(ser_v), .mag(ser_mag));
    assign shift_en    = (st == S_ROW_MAG) || (st == S_COL_CAP);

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
            int_cnt_q  <= 8'd0;
            dec_row_q  <= 4'd0;
            rec_q      <= 72'd0;
            idx_q      <= 5'd0;
            tail_cnt_q <= 2'd0;
            max_row_q  <= 5'd0;
            enc_rec_q  <= 4'd0;
            ser_idx_q  <= 4'd0;
            mg_step_q  <= 2'd0;
            amax_q     <= '0;
            rec_buf_q  <= 72'd0;
            tiles_q    <= 32'd0;
            clips_q    <= 32'd0;
            done_q     <= 1'b0;
        end else begin
            done_q <= 1'b0;
            if (shift_en) begin
                for (int i = 0; i < BLOCK - 1; i++) begin
                    enc_mag_q[i] <= enc_mag_q[i + 1];
                    enc_sgn_q[i] <= enc_sgn_q[i + 1];
                end
                enc_mag_q[BLOCK - 1] <= signed'(ser_mag);
                enc_sgn_q[BLOCK - 1] <= ser_v[ACC_W-1];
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
                        int_cnt_q  <= 8'd0;
                        dec_row_q  <= 4'd0;
                        max_row_q  <= 5'd0;
                        enc_rec_q  <= 4'd0;
                        ser_idx_q  <= 4'd0;
                        mg_step_q  <= 2'd0;
                        st         <= int_mode ? S_INT : S_IN;
                    end
                end
                S_INT: begin
                    if (int_valid) begin
                        int_cnt_q <= int_cnt_q + 8'd1;
                        if (int_cnt_q == 8'd255) begin
                            max_row_q <= 5'd0;
                            mg_step_q <= 2'd0;
                            st        <= S_MAX_ADDR;
                        end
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
                        if (dec_row_q == 4'd15) begin
                            max_row_q <= 5'd0;
                            mg_step_q <= 2'd0;
                            st        <= S_MAX_ADDR;
                        end else begin
                            dec_row_q <= dec_row_q + 4'd1;
                            st        <= S_IN;
                        end
                    end else begin
                        tail_cnt_q <= tail_cnt_q + 2'd1;
                    end
                end
                S_MAX_ADDR: begin
                    st <= S_MAX_FEED;
                end
                S_MAX_FEED: begin
                    if (mg_step_q == 2'd3) begin
                        mg_step_q <= 2'd0;
                        if (max_row_q == 5'd15) begin
                            st <= S_WAITMAX;
                        end else begin
                            max_row_q <= max_row_q + 5'd1;
                            st        <= S_MAX_ADDR;
                        end
                    end else begin
                        mg_step_q <= mg_step_q + 2'd1;
                    end
                end
                S_WAITMAX: begin
                    if (amax_done_i) begin
                        amax_q    <= ACC_W'(amax_mag_i);
                        enc_rec_q <= 4'd0;
                        ser_idx_q <= 4'd0;
                        mg_step_q <= 2'd0;
                        if (both_q) begin
                            pass_q <= 1'b0;
                            st     <= S_ROW_ADDR;
                        end else begin
                            st     <= tr_q ? S_COL_ADDR : S_ROW_ADDR;
                        end
                    end
                end
                S_ROW_ADDR: begin
                    ser_idx_q <= 4'd0;
                    st        <= S_ROW_MAG;
                end
                S_ROW_MAG: begin
                    if (ser_idx_q == 4'd15) begin
                        ser_idx_q <= 4'd0;
                        st        <= S_ENC_START;
                    end else begin
                        ser_idx_q <= ser_idx_q + 4'd1;
                    end
                end
                S_COL_ADDR: begin
                    st <= S_COL_CAP;
                end
                S_COL_CAP: begin
                    if (ser_idx_q == 4'd15) begin
                        ser_idx_q <= 4'd0;
                        mg_step_q <= 2'd0;
                        st        <= S_ENC_START;
                    end else begin
                        ser_idx_q <= ser_idx_q + 4'd1;
                        st        <= S_COL_ADDR;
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
                                ser_idx_q <= 4'd0;
                                mg_step_q <= 2'd0;
                                st        <= S_COL_ADDR;
                            end else begin
                                tiles_q <= tiles_q + 32'd1;
                                done_q  <= 1'b1;
                                st      <= S_IDLE;
                            end
                        end else begin
                            enc_rec_q <= enc_rec_q + 4'd1;
                            ser_idx_q <= 4'd0;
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
