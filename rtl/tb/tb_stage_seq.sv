`timescale 1ns/1ps

// tb_stage_seq: ONE LAYER'S WHOLE GRADIENT STAGE, from the two fixtures the reference wrote.
//
// `stage_seq` owns the order and nothing else. This bench owns the three window fills, because in the machine the forward
// pass fills the window and here nothing does. Everything else is the machine: the encoder chooses every scale, the store
// holds every record, both feeders read it, and `dgemm` reduces twice.
//
// WHAT IS CHECKED, and against what:
//
//   dW  64 features by 12 classes at point 58   against `vec_encode_dw.txt`'s answer
//   dA  128 images by 64 features at point 49   against `vec_encode_da.txt`'s answer
//   the three encoders' tile counts              32, 8 and 4
//
// THE WINDOW PROTOCOL. The sequence raises `win_req` with a selector; this bench fills the window for that selector, raises
// `win_ack`, and lowers it again when `win_req` falls. A held acknowledge would pass the second and third asks at once.

module tb_stage_seq
  import fpg4_pkg::*;
  ();

    localparam int BLOCK = 16, LANES = 4, DW = 40, AW = 6, BAW = 3, GW = 48, TAW = 8;
    localparam int IMAX = 128, FMAX = 64, CMAX = 16, KMAX = 128, MMAX = 64;
    localparam int BASE_A = 0, BASE_Z = 64, BASE_W = 128;   // near half; the mirror of dz and W lives at base + NT/2

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the activation fixture (vec_encode_dw): A 128 by 64 at point 42, and dW 64 by 12 at 58
    longint aA[KMAX][MMAX], aC[KMAX][MMAX], aDW[MMAX][CMAX];
    int     aSc[64], aNr, ccR, ccC, ccP, cnnb, cnng, cZr2, cZc2, cPz2, cnbz, cngz, cOut;
    int     aPG, aM, aNOut, aNgA, aNgW;

    // ---- the gradient fixture (vec_encode_da): dZ 128 by 16 at 38, W 16 by 64 at 32, dA 128 by 64 at 49
    int     zR, zC, zP, znb, zng, wR, wC, wP, wnb, wng, daP, daR, daC, daOne, daNRec;
    longint vZ[IMAX][CMAX], vZc[IMAX][CMAX];
    longint vW[CMAX][FMAX], vWc[CMAX][FMAX];
    int     vZSc[64], vWSc[64];
    longint vDA[IMAX][FMAX];

    // ---- the run's descriptor
    logic signed [8:0]  p_a = 9'd42, p_z = 9'd38, p_w = 9'd32, p_g_dw = 9'd58, p_g_da = 9'd49;
    logic [15:0] n_img = 16'd128, n_feat = 16'd64, n_cls = 16'd12;
    logic [15:0] nb_a = 16'd8, ng_a = 16'd4, ng_w = 16'd4;
    logic [15:0] base_a = 16'(BASE_A), base_z = 16'(BASE_Z), base_w = 16'(BASE_W);
    logic start = 1'b0, busy, done;
    logic win_req, win_ack = 1'b0;
    logic [1:0] win_sel;

    logic wn_wr_en = 1'b0;
    logic [BAW-1:0] wn_wr_blk = '0;
    logic [3:0] wn_wr_img = '0;
    logic [AW-1:0] wn_wr_pos = '0;
    logic signed [DW-1:0] wn_wr_val = '0;

    logic dw_take, da_take;
    logic [15:0] dw_m, dw_n0, da_m, da_n0;
    logic signed [GW-1:0] dw_acc[LANES], da_acc[LANES];

    logic [TAW-1:0] rb_tile = '0;
    logic [3:0] rb_bank = '0;
    logic rb_en = 1'b0;
    payload_t row_block[BLOCK];
    scale_t row_scale;
    logic [BLOCK-1:0] row_msk;
    logic row_valid;
    logic [31:0] tiles_a, tiles_z, tiles_w, clocks;

    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`): the chip puts it in the top; this bench attaches it
    // here with the training side selected and the streaming side tied off.
    logic                     tenc_start, tenc_up, tenc_amax_ok;
    logic signed [8:0]        tenc_p_exp;
    logic signed [ACC_W-1:0]  tenc_v[BLOCK];
    logic                     tenc_vs[BLOCK];
    logic signed [ACC_W-1:0]  tenc_amax, tmax_mag;
    payload_t                 tenc_p[BLOCK];
    scale_t                   tenc_scale;
    logic                     tenc_clip, tenc_done;
    logic                     tmax_start, tmax_valid, tmax_last, tmax_done;
    logic signed [ACC_W-1:0]  tmax_v[4];
    logic signed [ACC_W-1:0]  s_v_zero[BLOCK], s_max_v_zero[4];
    logic                     s_vs_zero[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin s_v_zero[i] = '0; s_vs_zero[i] = 1'b0; end
        for (int i = 0; i < 4; i++) s_max_v_zero[i] = '0;
    end

    stage_seq dut (
        .clk(clk), .clr(clr), .start(start), .hold(1'b0),
        .p_a(p_a), .p_z(p_z), .p_w(p_w), .p_g_dw(p_g_dw), .p_g_da(p_g_da),
        .n_img(n_img), .n_feat(n_feat), .n_cls(n_cls), .nb_a(nb_a), .ng_a(ng_a), .ng_w(ng_w),
        .base_a(base_a), .base_z(base_z), .base_w(base_w),
        .fwd_mode(1'b0), .fwd_kb('0), .fwd_n('0), .fwd_m('0), .fwd_ac_base('0), .fwd_wc_base('0), .fwd_p('0), .fwd_wstream(1'b0),
        .fwd_acc_base('0), .fwd_ext_rd(1'b0), .ext_rd_en(1'b0), .ext_rd_addr('0), .ext_rd_data(),
        .dbg_en(1'b0), .dbg_addr('0), .dbg_word(), .dbg_lane_valid(), .dbg_acc_we(), .dbg_acc_addr(),
        .dbg_acc0(), .dbg_first_fire(), .dbg_fires(), .dbg_phase(), .walk_busy(),
        .blk_we(1'b0), .blk_addr('0), .blk_data('{default:'0}), .blk_scale('0), .blk_msk('0),
        .fw_take(), .fw_acc(),
        .busy(busy), .done(done),
        .win_req(win_req), .win_sel(win_sel), .win_ack(win_ack),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos),
        .wn_wr_val(wn_wr_val),
        .dw_take(dw_take), .dw_m(dw_m), .dw_n0(dw_n0), .dw_acc(dw_acc),
        .da_take(da_take), .da_m(da_m), .da_n0(da_n0), .da_acc(da_acc),
        .mk_en(1'b0), .mk_tile(10'd0), .mk_bank(4'd0), .mk_bits(),
        .rb_tile(rb_tile), .rb_bank(rb_bank), .rb_en(rb_en),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .tiles_a(tiles_a), .tiles_z(tiles_z), .tiles_w(tiles_w), .clocks(clocks),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_done(tmax_done));

    enc_share #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .UNITS(4)) u_enc (
        .clk(clk), .clr(clr), .s_clr(1'b0), .s_max_clr(1'b0), .sel_train(1'b1),
        .s_p_exp('0), .s_start(1'b0), .s_up(1'b0), .s_v(s_v_zero), .s_vs(s_vs_zero),
        .s_amax('0), .s_amax_ok(1'b0), .s_amax_take(), .s_p(), .s_scale(), .s_clip(), .s_done(),
        .s_max_start(1'b0), .s_max_valid(1'b0), .s_max_last(1'b0), .s_max_v(s_max_v_zero),
        .s_amax_mag(), .s_amax_done(),
        .t_p_exp(tenc_p_exp), .t_start(tenc_start), .t_up(tenc_up),
        .t_v(tenc_v), .t_vs(tenc_vs), .t_amax(tenc_amax), .t_amax_ok(tenc_amax_ok),
        .t_p(tenc_p), .t_scale(tenc_scale), .t_clip(tenc_clip), .t_done(tenc_done),
        .t_max_start(tmax_start), .t_max_valid(tmax_valid), .t_max_last(tmax_last),
        .t_max_v(tmax_v), .t_amax_mag(tmax_mag), .t_amax_done(tmax_done));

    localparam int DW_RECS  = (MMAX / BLOCK) * 12;      // dW: four feature blocks by twelve classes
    localparam int DA_RECS  = (IMAX / BLOCK) * FMAX;    // dA: eight image blocks by sixty four features

    int checks = 0, fails = 0, ndw = 0, nda = 0, nwr = 0, nfeed = 0;
    int nacc = 0;
    // THE EIGHT BLOCK SUMS OF ELEMENT (0,0), the number the reference's own trace prints. `S` is the raw payload dot
    // product of one block, before any shift, so equal `S` values mean the operands are right and only the point is wrong.
    // THE PAYLOAD CODE IS SIGN MAGNITUDE WITH A TABLE, NOT TWO'S COMPLEMENT. `block_gemm.decode` is
    // `mag = MAG[c & 7]; return -mag if (c >> 3)`, and `intmodel.MAG` is {0,1,2,3,4,6,8,12}. Code 15 is minus twelve,
    // not minus one. Reading it as two's complement is what made every probe in this bench disagree with the reference.
    function automatic int dec4(input logic [3:0] c);
        automatic int mag[0:7] = '{0, 1, 2, 3, 4, 6, 8, 12};
        int m = mag[c[2:0]];
        return c[3] ? -m : m;
    endfunction
    int nS = 0;
    int nFR = 0;
    int nFA = 0;
    int nZ2 = 0;
    always @(posedge clk) begin
        if (dut.tr_q === 1'b1 && dut.win_en === 1'b1 && nZ2 < 4) begin
            $display("Z2 blk %0d pos %0d vec: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     int'(dut.win_blk), int'(dut.win_pos),
                     int'(dut.win_vec[0]), int'(dut.win_vec[1]), int'(dut.win_vec[2]), int'(dut.win_vec[3]),
                     int'(dut.win_vec[4]), int'(dut.win_vec[5]), int'(dut.win_vec[6]), int'(dut.win_vec[7]),
                     int'(dut.win_vec[8]), int'(dut.win_vec[9]), int'(dut.win_vec[10]), int'(dut.win_vec[11]),
                     int'(dut.win_vec[12]), int'(dut.win_vec[13]), int'(dut.win_vec[14]), int'(dut.win_vec[15]));
            nZ2 = nZ2 + 1;
        end
    end
    always @(posedge clk) begin
        if (dut.u_core.u_seq.dbg_valid === 1'b1 && dut.mode_w === 1'b0 && nFA < 4) begin
            automatic int acc8 = 0;
            automatic int mag[0:7] = '{0, 1, 2, 3, 4, 6, 8, 12};
            for (int i = 0; i < 16; i++) begin
                automatic int a = mag[dut.u_core.u_seq.dbg_ia[i][2:0]];
                automatic int b = mag[dut.u_core.u_seq.dbg_iw[i][2:0]];
                automatic int av = dut.u_core.u_seq.dbg_ia[i][3] ? -a : a;
                automatic int bv = dut.u_core.u_seq.dbg_iw[i][3] ? -b : b;
                acc8 += av * bv;
            end
            $display("FA kb %0d aa %0d wa %0d S %0d sca %0d scw %0d fixture zSc %0d wSc0 %0d wSc16 %0d vDA00 %0d ia %0d %0d %0d %0d iw %0d %0d %0d %0d",
                     int'(dut.u_core.u_seq.dbg_kb), int'(dut.u_core.u_seq.dbg_aa), int'(dut.u_core.u_seq.dbg_wa), acc8,
                     int'(dut.u_core.u_seq.dbg_sca), int'(dut.u_core.u_seq.dbg_scw),
                     vZSc[0], vWSc[0], vWSc[1], vDA[0][0],
                     int'(dut.u_core.u_seq.dbg_ia[0]), int'(dut.u_core.u_seq.dbg_ia[1]), int'(dut.u_core.u_seq.dbg_ia[2]), int'(dut.u_core.u_seq.dbg_ia[3]),
                     int'(dut.u_core.u_seq.dbg_iw[0]), int'(dut.u_core.u_seq.dbg_iw[1]), int'(dut.u_core.u_seq.dbg_iw[2]), int'(dut.u_core.u_seq.dbg_iw[3]));
            nFA = nFA + 1;
        end
    end
    always @(posedge clk) begin
        if (dut.u_core.u_seq.dbg_valid === 1'b1 && dut.mode_w === 1'b1 && nFR < 8) begin
            automatic int acc8 = 0;
            automatic int mag[0:7] = '{0, 1, 2, 3, 4, 6, 8, 12};
            for (int i = 0; i < 16; i++) begin
                automatic int a = mag[dut.u_core.u_seq.dbg_ia[i][2:0]];
                automatic int b = mag[dut.u_core.u_seq.dbg_iw[i][2:0]];
                automatic int av = dut.u_core.u_seq.dbg_ia[i][3] ? -a : a;
                automatic int bv = dut.u_core.u_seq.dbg_iw[i][3] ? -b : b;
                acc8 += av * bv;
            end
            $display("FR kb %0d a_addr %0d w_addr %0d S %0d iw %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     int'(dut.u_core.u_seq.dbg_kb), int'(dut.u_core.u_seq.dbg_aa), int'(dut.u_core.u_seq.dbg_wa), acc8,
                     int'(dut.u_core.u_seq.dbg_iw[0]),  int'(dut.u_core.u_seq.dbg_iw[1]),  int'(dut.u_core.u_seq.dbg_iw[2]),
                     int'(dut.u_core.u_seq.dbg_iw[3]),  int'(dut.u_core.u_seq.dbg_iw[4]),  int'(dut.u_core.u_seq.dbg_iw[5]),
                     int'(dut.u_core.u_seq.dbg_iw[6]),  int'(dut.u_core.u_seq.dbg_iw[7]),  int'(dut.u_core.u_seq.dbg_iw[8]),
                     int'(dut.u_core.u_seq.dbg_iw[9]),  int'(dut.u_core.u_seq.dbg_iw[10]), int'(dut.u_core.u_seq.dbg_iw[11]),
                     int'(dut.u_core.u_seq.dbg_iw[12]), int'(dut.u_core.u_seq.dbg_iw[13]), int'(dut.u_core.u_seq.dbg_iw[14]),
                     int'(dut.u_core.u_seq.dbg_iw[15]));
            if (dut.u_core.u_seq.dbg_kb == 8'd1)
                $display("FR iw kb1: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                         int'(dut.u_core.u_seq.dbg_iw[0]),  int'(dut.u_core.u_seq.dbg_iw[1]),  int'(dut.u_core.u_seq.dbg_iw[2]),
                         int'(dut.u_core.u_seq.dbg_iw[3]),  int'(dut.u_core.u_seq.dbg_iw[4]),  int'(dut.u_core.u_seq.dbg_iw[5]),
                         int'(dut.u_core.u_seq.dbg_iw[6]),  int'(dut.u_core.u_seq.dbg_iw[7]),  int'(dut.u_core.u_seq.dbg_iw[8]),
                         int'(dut.u_core.u_seq.dbg_iw[9]),  int'(dut.u_core.u_seq.dbg_iw[10]), int'(dut.u_core.u_seq.dbg_iw[11]),
                         int'(dut.u_core.u_seq.dbg_iw[12]), int'(dut.u_core.u_seq.dbg_iw[13]), int'(dut.u_core.u_seq.dbg_iw[14]),
                         int'(dut.u_core.u_seq.dbg_iw[15]));
            nFR = nFR + 1;
        end
    end
    // THE WINDOW, AS THE ENCODER SEES IT: the sixteen integers of (blk 1, pos 0) during the dz encode.
    int nwin = 0;
    // AT THE POINT OF PRODUCTION: the codes the ENCODER is writing, for tile 65 (the gradient's image block 1), bank 0.
    // No registered output is sampled here — `tw_en`, `tw_tile`, `tw_block` are the encoder's own outputs on the clock it
    // writes them, so this reading has no alignment to get wrong.
    int ntw = 0;
    // EVERY WRITE TO (tile 65, bank 0). One write is correct; two means the gradient is encoded twice and the second wins.
    int nw65 = 0;
    int post = 0;
    always @(posedge clk) begin
        if (nw65 == 1 && post < 3) begin
            post <= post + 1;
            $display("WR65 CELL AFTER %0d: c0 %h c1 %h c2 %h c3 %h c4 %h", post,
                     dut.u_store.fm0[1040], dut.u_store.fm1[1040],
                     dut.u_store.fm2[1040], dut.u_store.fm3[1040],
                     dut.u_store.fm4[1040]);
        end
    end
    always @(posedge clk) begin
        if (dut.tw_en === 1'b1 && dut.tw_tile === 10'd65 && dut.tw_bank === 4'd0) begin
            nw65 <= nw65 + 1;
            $display("WR65 COPIES: c0 %h c1 %h c2 %h c3 %h c4 %h",
                     dut.u_store.fm0[1040], dut.u_store.fm1[1040],
                     dut.u_store.fm2[1040], dut.u_store.fm3[1040],
                     dut.u_store.fm4[1040]);
            $display("WR65 AT THE STORE PORT: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     int'(dut.u_store.wr_block[0]),  int'(dut.u_store.wr_block[1]),  int'(dut.u_store.wr_block[2]),
                     int'(dut.u_store.wr_block[3]),  int'(dut.u_store.wr_block[4]),  int'(dut.u_store.wr_block[5]),
                     int'(dut.u_store.wr_block[6]),  int'(dut.u_store.wr_block[7]),  int'(dut.u_store.wr_block[8]),
                     int'(dut.u_store.wr_block[9]),  int'(dut.u_store.wr_block[10]), int'(dut.u_store.wr_block[11]),
                     int'(dut.u_store.wr_block[12]), int'(dut.u_store.wr_block[13]), int'(dut.u_store.wr_block[14]),
                     int'(dut.u_store.wr_block[15]));
            $display("WR65 CELL BEFORE %h  want-first-four %0d %0d %0d %0d",
                     dut.u_store.fm0[1040],
                     int'(dut.tw_block[0]), int'(dut.tw_block[1]), int'(dut.tw_block[2]), int'(dut.tw_block[3]));
            $display("WR65 #%0d enc_sel %0d: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     nw65, int'(dut.enc_sel),
                     int'(dut.tw_block[0]),  int'(dut.tw_block[1]),  int'(dut.tw_block[2]),  int'(dut.tw_block[3]),
                     int'(dut.tw_block[4]),  int'(dut.tw_block[5]),  int'(dut.tw_block[6]),  int'(dut.tw_block[7]),
                     int'(dut.tw_block[8]),  int'(dut.tw_block[9]),  int'(dut.tw_block[10]), int'(dut.tw_block[11]),
                     int'(dut.tw_block[12]), int'(dut.tw_block[13]), int'(dut.tw_block[14]), int'(dut.tw_block[15]));
        end
    end
    always @(posedge clk) begin
        if (dut.tw_en === 1'b1 && dut.tw_tile === 10'd65 && dut.tw_bank === 4'd0 && ntw < 1) begin
            ntw <= ntw + 1;
            $display("ENC tw tile65 bank0: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     int'(dut.tw_block[0]),  int'(dut.tw_block[1]),  int'(dut.tw_block[2]),  int'(dut.tw_block[3]),
                     int'(dut.tw_block[4]),  int'(dut.tw_block[5]),  int'(dut.tw_block[6]),  int'(dut.tw_block[7]),
                     int'(dut.tw_block[8]),  int'(dut.tw_block[9]),  int'(dut.tw_block[10]), int'(dut.tw_block[11]),
                     int'(dut.tw_block[12]), int'(dut.tw_block[13]), int'(dut.tw_block[14]), int'(dut.tw_block[15]));
        end
    end
    logic q_win_en;
    logic [2:0] q_win_blk;
    logic [5:0] q_win_pos;
    logic [1:0] q_win_sel;
    always_ff @(posedge clk) q_win_en <= dut.win_en;
    always @(posedge clk) begin
        // THE WINDOW IS REGISTERED: the data belongs to the PREVIOUS clock's request, so the probe waits for `win_valid`
        // and remembers the block and position the request named (fault 191, the fourth time in this design).
        if (q_win_en) begin q_win_blk <= dut.win_blk; q_win_pos <= dut.win_pos; q_win_sel <= dut.enc_sel; end
        if (dut.win_valid && q_win_sel === 2'd1 && q_win_blk === 3'd1 && q_win_pos === 6'd0 && nwin < 1) begin
            nwin <= nwin + 1;
            $display("WIN blk1 pos0: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     int'(dut.win_vec[0]),  int'(dut.win_vec[1]),  int'(dut.win_vec[2]),  int'(dut.win_vec[3]),
                     int'(dut.win_vec[4]),  int'(dut.win_vec[5]),  int'(dut.win_vec[6]),  int'(dut.win_vec[7]),
                     int'(dut.win_vec[8]),  int'(dut.win_vec[9]),  int'(dut.win_vec[10]), int'(dut.win_vec[11]),
                     int'(dut.win_vec[12]), int'(dut.win_vec[13]), int'(dut.win_vec[14]), int'(dut.win_vec[15]));
        end
    end
    // PER ELEMENT: how many fires, how many closing markers and how many accumulator writes. Eight fires and one write is
    // the contract; a marker that fires more than once clears the accumulator inside the element.
    int e_fire = 0, e_last = 0, e_we = 0, e_elems = 0;
    always @(posedge clk) begin
        if (!dut.clr && dut.mode_w === 1'b1) begin
            if (dut.fs_lane_valid) e_fire = e_fire + 1;
            if (dut.fs_lane_last)  e_last = e_last + 1;
            if (dut.fs_acc_we) begin
                e_we = e_we + 1;
                if (e_elems < 4) begin
                    $display("ELEM %0d: fires %0d markers %0d writes %0d -> addr %0d value %0d",
                             e_elems, e_fire, e_last, e_we, int'(dut.fs_acc_addr), longint'($signed(dut.as_wdata[0])));
                    e_elems = e_elems + 1;
                end
                e_fire = 0; e_last = 0;
            end
        end
    end
    always @(posedge clk) begin
        if (dut.fs_lane_valid && dut.mode_w === 1'b1 && nS < 8) begin
            automatic int acc = 0;
            for (int i = 0; i < 16; i++) acc += dec4(dut.fs_ia[0][i]) * dec4(dut.fs_iw[0][i]);
            $display("REC S kb%0d = %0d | ia %s | iw %s | sc_a %0d sc_w %0d", nS, acc,
                     $sformatf("%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                        dec4(dut.fs_ia[0][0]), dec4(dut.fs_ia[0][1]), dec4(dut.fs_ia[0][2]), dec4(dut.fs_ia[0][3]),
                        dec4(dut.fs_ia[0][4]), dec4(dut.fs_ia[0][5]), dec4(dut.fs_ia[0][6]), dec4(dut.fs_ia[0][7]),
                        dec4(dut.fs_ia[0][8]), dec4(dut.fs_ia[0][9]), dec4(dut.fs_ia[0][10]), dec4(dut.fs_ia[0][11]),
                        dec4(dut.fs_ia[0][12]), dec4(dut.fs_ia[0][13]), dec4(dut.fs_ia[0][14]), dec4(dut.fs_ia[0][15])),
                     $sformatf("%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                        dec4(dut.fs_iw[0][0]), dec4(dut.fs_iw[0][1]), dec4(dut.fs_iw[0][2]), dec4(dut.fs_iw[0][3]),
                        dec4(dut.fs_iw[0][4]), dec4(dut.fs_iw[0][5]), dec4(dut.fs_iw[0][6]), dec4(dut.fs_iw[0][7]),
                        dec4(dut.fs_iw[0][8]), dec4(dut.fs_iw[0][9]), dec4(dut.fs_iw[0][10]), dec4(dut.fs_iw[0][11]),
                        dec4(dut.fs_iw[0][12]), dec4(dut.fs_iw[0][13]), dec4(dut.fs_iw[0][14]), dec4(dut.fs_iw[0][15])),
                     int'(dut.fs_sca[0]), int'(dut.fs_scw[0]));
            nS = nS + 1;
        end
    end
    int nfir = 0;
    logic [31:0] q_rd_a;
    always @(posedge clk) begin
        if (dut.fs_rd_en) q_rd_a <= 32'(dut.fs_rd_a);
        if (dut.fs_lane_valid && dut.mode_w === 1'b1 && nfir < 12) begin
            nfir <= nfir + 1;
            $display("REC fire %0d: addr %0d codes %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d sc %0d",
                     nfir, q_rd_a,
                     int'(dut.fs_blk_a[0]), int'(dut.fs_blk_a[1]), int'(dut.fs_blk_a[2]), int'(dut.fs_blk_a[3]),
                     int'(dut.fs_blk_a[4]), int'(dut.fs_blk_a[5]), int'(dut.fs_blk_a[6]), int'(dut.fs_blk_a[7]),
                     int'(dut.fs_blk_a[8]), int'(dut.fs_blk_a[9]), int'(dut.fs_blk_a[10]), int'(dut.fs_blk_a[11]),
                     int'(dut.fs_blk_a[12]), int'(dut.fs_blk_a[13]), int'(dut.fs_blk_a[14]), int'(dut.fs_blk_a[15]),
                     int'(dut.fs_sc_a));
            if (nfir < 3) for (int tt = 64; tt < 66; tt++) for (int bb = 0; bb < 2; bb++)
                $display("REC store tile %0d bank %0d = %h", tt, bb, dut.u_store.fm0[tt*16+bb]);
            $display("REC   w addr %0d codes %0d %0d %0d %0d  sc %0d  (lane0 weights)",
                     int'(dut.fs_wc_base), int'(dut.fs_blk_w[0][0]), int'(dut.fs_blk_w[0][1]),
                     int'(dut.fs_blk_w[0][2]), int'(dut.fs_blk_w[0][3]), int'(dut.fs_sc_w[0]));
        end
    end
    always @(posedge clk) begin
        if (dut.fs_acc_we) begin
            if (nacc < 3) $display("NOTE acc write %0d at %0d: %0d %0d %0d %0d (ia0 %0d iw0 %0d sa %0d sw %0d p %0d)",
                                   nacc, int'(dut.fs_acc_addr),
                                   longint'($signed(dut.as_wdata[0])), longint'($signed(dut.as_wdata[1])),
                                   longint'($signed(dut.as_wdata[2])), longint'($signed(dut.as_wdata[3])),
                                   int'(dut.fs_ia[0][0]), int'(dut.fs_iw[0][0]),
                                   int'(dut.fs_sca[0]), int'(dut.fs_scw[0]), int'(dut.fs_p));
            nacc = nacc + 1;
        end
        if (dut.fs_done) begin
            $display("NOTE fs done: m %0d n %0d kb %0d p %0d ac %0d wc %0d ka %0d kw %0d ng_a %0d nb_a %0d fires %0d acc_writes %0d",
                     int'(dut.dg_m), int'(dut.fs_n), int'(dut.fs_kb), int'(dut.fs_p),
                     int'(dut.fs_ac_base), int'(dut.fs_wc_base), int'(dut.fs_ka), int'(dut.fs_kw), int'(ng_a), int'(nb_a), int'(dut.fs_fires), nacc);
            nacc = 0;
        end
    end
    // THE OPERANDS THE LANES ACTUALLY SAW, printed while `feed` is high, with the reference's own codes beside them.
    always @(posedge clk) begin
        if (dut.fs_lane_valid === 1'b1 && dut.mode_w === 1'b1 && nfeed < 4) begin
            nfeed <= nfeed + 1;
            $display("NOTE dw fire: ia %0d %0d %0d %0d sc_a %0d | iw %0d %0d %0d %0d sc_w %0d | A[0..3][0] %0d %0d %0d %0d | dZ[0][0..3] %0d %0d %0d %0d",
                     int'(dut.fs_ia[0][0]), int'(dut.fs_ia[0][1]), int'(dut.fs_ia[0][2]), int'(dut.fs_ia[0][3]), int'(dut.fs_sca[0]),
                     int'(dut.fs_iw[0][0]), int'(dut.fs_iw[0][1]), int'(dut.fs_iw[0][2]), int'(dut.fs_iw[0][3]), int'(dut.fs_scw[0]),
                     aC[0][0], aC[1][0], aC[2][0], aC[3][0],
                     vZ[0][0], vZ[0][1], vZ[0][2], vZ[0][3]);
        end
    end
    int probe = 0;
    // WHAT THE STORE ACTUALLY HOLDS, read out of the array itself one clock after the first write. An encoder that emits
    // codes and a store that reads zeros cannot both be right, and this says which of the two is lying.
    always @(posedge clk) begin
        if (probe == 0 && dut.tw_en === 1'b1) begin
            probe <= 1;
        end else if (probe == 1) begin
            $display("NOTE store array after write 0: bank_mem[0][0] = %h, msk_mem[0][0] = %b",
                     dut.u_store.bkc0[0], dut.u_store.msk_mem[0]);
            probe <= 2;
        end
    end
    // THE ENCODER'S OWN WRITE PORT, read hierarchically. An empty store and a store written with zeros look the same from
    // outside, and this tells them apart in one run.
    always @(posedge clk) begin
        if (dut.tw_en === 1'b1 && nwr < 6) begin
            nwr <= nwr + 1;
            $display("NOTE enc write %0d: tile %0d bank %0d codes %0d %0d %0d %0d msk %b",
                     nwr, int'(dut.tw_tile), int'(dut.tw_bank),
                     int'(dut.tw_block[0]), int'(dut.tw_block[1]), int'(dut.tw_block[2]), int'(dut.tw_block[3]),
                     dut.tw_msk);
        end
    end
    logic [47:0] gotW[DW_RECS][BLOCK];
    logic [47:0] gotA[DA_RECS][BLOCK];

    // ---- the window fills, one task per operand
    task automatic fill_A();
        begin
            for (int b = 0; b < 8; b++)
                for (int i = 0; i < BLOCK; i++)
                    for (int p = 0; p < 64; p++) begin
                        @(negedge clk);
                        wn_wr_en  = 1'b1;
                        wn_wr_blk = BAW'(b);
                        wn_wr_img = 4'(i);
                        wn_wr_pos = AW'(p);
                        wn_wr_val = DW'(aA[b * BLOCK + i][p]);
                    end
        end
    endtask

    task automatic fill_Z();
        begin
            for (int b = 0; b < 8; b++)
                for (int i = 0; i < BLOCK; i++)
                    for (int p = 0; p < 16; p++) begin
                        @(negedge clk);
                        wn_wr_en  = 1'b1;
                        wn_wr_blk = BAW'(b);
                        wn_wr_img = 4'(i);
                        wn_wr_pos = AW'(p);
                        wn_wr_val = DW'(vZ[b * BLOCK + i][p]);
                    end
        end
    endtask

    task automatic fill_W();
        begin
            for (int i = 0; i < BLOCK; i++)
                for (int p = 0; p < 64; p++) begin
                    @(negedge clk);
                    wn_wr_en  = 1'b1;
                    wn_wr_blk = '0;
                    wn_wr_img = 4'(i);
                    wn_wr_pos = AW'(p);
                    wn_wr_val = DW'(vW[i][p]);
                end
        end
    endtask

    initial begin
        int fd, k, dummy;
        int waited, nfill;
        string nm;

        // ---- the activation fixture
        fd = $fopen("tb/vec_encode_dw.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_encode_dw.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d\n",
                    ccR, ccC, ccP, cnnb, cnng, cZr2, cZc2, cPz2, cnbz, cOut);
        k = $fscanf(fd, "%d %d %d %d %d\n", aPG, aM, aNOut, aNgA, aNgW);
        for (int rg = 0; rg < cnnb; rg++)
            for (int cg = 0; cg < cnng; cg++) begin
                k = $fscanf(fd, "%d\n", aSc[rg * cnng + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", aA[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", aC[rg*BLOCK + r][cg*BLOCK + c]);
            end
        // THE FILE HOLDS TWO OPERAND SECTIONS AND ONLY THE ACTIVATION IS WANTED HERE; the gradient comes from the other
        // fixture. Skipping a section instead of reading it silently moved the answer section 264 lines early and every
        // answer was compared against nonsense (docs/rtl-plan.md, fault 189).
        // THE COUNT IS THIS FILE'S OWN (`cnbz`), not the other fixture's (`znb`), which is still unknown here and
        // skipped nought tiles, leaving the answer section two hundred and sixty four lines early.
        for (int rg = 0; rg < cnbz; rg++) begin
            k = $fscanf(fd, "%d\n", dummy);
            for (int r = 0; r < BLOCK; r++)
                for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", dummy);
            for (int r = 0; r < BLOCK; r++)
                for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", dummy);
        end
        k = $fscanf(fd, "%d\n", aNr);
        for (int r = 0; r < aNr; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", aDW[(r / aNOut) * BLOCK + i][r % aNOut]);
        $fclose(fd);

        // ---- the gradient fixture
        fd = $fopen("tb/vec_encode_da.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_encode_da.txt"); $fatal; end
        k = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d\n",
                    zR, zC, zP, znb, zng, wR, wC, wP, wnb, wng, daP);
        k = $fscanf(fd, "%d %d %d\n", daR, daC, daOne);
        k = $fscanf(fd, "%s\n", nm);
        for (int rg = 0; rg < znb; rg++)
            for (int cg = 0; cg < zng; cg++) begin
                k = $fscanf(fd, "%d\n", vZSc[rg * zng + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZ[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vZc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        k = $fscanf(fd, "%s\n", nm);
        for (int rg = 0; rg < wnb; rg++)
            for (int cg = 0; cg < wng; cg++) begin
                k = $fscanf(fd, "%d\n", vWSc[rg * wng + cg]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vW[rg*BLOCK + r][cg*BLOCK + c]);
                for (int r = 0; r < BLOCK; r++)
                    for (int c = 0; c < BLOCK; c++) k = $fscanf(fd, "%d", vWc[rg*BLOCK + r][cg*BLOCK + c]);
            end
        k = $fscanf(fd, "%d\n", daNRec);
        for (int r = 0; r < daNRec; r++)
            for (int i = 0; i < BLOCK; i++) k = $fscanf(fd, "%d", vDA[(r / daC) * BLOCK + i][r % daC]);
        $fclose(fd);
        $display("NOTE fixture: A %0dx%0d at %0d -> dW %0dx%0d at %0d | dZ %0dx%0d at %0d, W %0dx%0d at %0d -> dA %0dx%0d at %0d",
                 ccR, ccC, ccP, aM, aNOut, aPG, zR, zC, zP, wR, wC, wP, daR, daC, daP);
        checks++;
        if (aNOut != 12 || daC != 64 || daR != 128) begin
            fails++;
            $display("FAIL: the fixtures disagree with the descriptor: dW 64 by 12 and dA 128 by 64 expected, got %0d %0d %0d",
                     daR, daC, aNOut);
        end

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- run it, filling the window at each ask
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        nfill = 0;
        waited = 0;
        while (done !== 1'b1 && waited < 900000) begin
            // THE HANDSHAKE, in the only order that cannot double count: fill while the ask is up with no acknowledge,
            // raise the acknowledge, and hold it until the ask FALLS. A remember that stayed high would answer the next ask
            // before the caller wrote anything.
            if (win_req === 1'b1 && win_ack === 1'b0) begin
                checks++;
                // FILL WHAT THE DUT ASKS FOR, not what the ask's ordinal says: the transposed re-encode asks for the dZ
                // window a second time, and filling by ordinal handed it W.
                if (int'(win_sel) !== ((nfill == 3) ? 1 : nfill)) begin
                    fails++;
                    $display("FAIL: window ask %0d has selector %0d", nfill, int'(win_sel));
                end
                case (int'(win_sel))
                    0: fill_A();
                    1: fill_Z();
                    default: fill_W();
                endcase
                @(negedge clk);
                wn_wr_en = 1'b0;
                // READ THE WINDOW'S OWN MEMORY, which is a read and not a drive: a bench may not assign to a module's
                // input port (xelab refuses it, and it is right to). `row_mem[blk][img][pos]` is the plain truth.
                $display("PEEK after fill %0d, (blk 1, pos 0) = %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                         nfill,
                         int'(40'(dut.u_win.mem[64][  0 +: 40])), int'(40'(dut.u_win.mem[64][ 40 +: 40])),
                         int'(40'(dut.u_win.mem[64][ 80 +: 40])), int'(40'(dut.u_win.mem[64][120 +: 40])),
                         int'(40'(dut.u_win.mem[64][160 +: 40])), int'(40'(dut.u_win.mem[64][200 +: 40])),
                         int'(40'(dut.u_win.mem[64][240 +: 40])), int'(40'(dut.u_win.mem[64][280 +: 40])),
                         int'(40'(dut.u_win.mem[64][320 +: 40])), int'(40'(dut.u_win.mem[64][360 +: 40])),
                         int'(40'(dut.u_win.mem[64][400 +: 40])), int'(40'(dut.u_win.mem[64][440 +: 40])),
                         int'(40'(dut.u_win.mem[64][480 +: 40])), int'(40'(dut.u_win.mem[64][520 +: 40])),
                         int'(40'(dut.u_win.mem[64][560 +: 40])), int'(40'(dut.u_win.mem[64][600 +: 40])));
                $display("NOTE window %0d filled, selector %0d", nfill, int'(win_sel));
                win_ack = 1'b1;
                nfill++;
                waited = 0;
            end else if (win_req === 1'b0) begin
                win_ack = 1'b0;
            end
            if (dw_take === 1'b1) begin
                if (ndw < 3)
                    $display("NOTE dw take %0d: m %0d n0 %0d acc %0d %0d %0d %0d | ia %0d %0d sc_a %0d iw %0d %0d sc_w %0d",
                             ndw, int'(dw_m), int'(dw_n0),
                             longint'($signed(dw_acc[0])), longint'($signed(dw_acc[1])),
                             longint'($signed(dw_acc[2])), longint'($signed(dw_acc[3])),
                             int'(dut.fs_ia[0][0]), int'(dut.fs_ia[0][1]), int'(dut.fs_sca[0]),
                             int'(dut.fs_iw[0][0]), int'(dut.fs_iw[0][1]), int'(dut.fs_scw[0]));
                ndw++;
                for (int l = 0; l < LANES; l++)
                    gotW[(int'(dw_m)/BLOCK)*12 + int'(dw_n0) + l][int'(dw_m)%BLOCK] = GW'(dw_acc[l]);
            end
            if (da_take === 1'b1) begin
                nda++;
                for (int l = 0; l < LANES; l++)
                    gotA[(int'(da_m)/BLOCK)*FMAX + int'(da_n0) + l][int'(da_m)%BLOCK] = GW'(da_acc[l]);
            end
            waited++;
            @(negedge clk);
        end
        checks += 2;
        if (done !== 1'b1) begin fails++; $display("FAIL: the stage never finished"); end
        $display("NOTE stage: %0d clocks, fills %0d, tiles A %0d Z %0d W %0d (cumulative), takes %0d dW and %0d dA",
                 clocks, nfill, tiles_a, tiles_z, tiles_w, ndw, nda);
        // THE TILE COUNTER IS CUMULATIVE ACROSS RUNS, so each encode is a delta and not a total.
        checks++;
        if ((tiles_a !== 32) || (tiles_z - tiles_a !== 8) || (tiles_w - tiles_z !== 4)) begin
            fails++;
            $display("FAIL: the encoders wrote deltas %0d %0d %0d tiles, expected 32 8 4",
                     tiles_a, tiles_z - tiles_a, tiles_w - tiles_z);
        end
        // WHAT THE STORE HOLDS, so an empty store and a dead reduction cannot look the same
        for (int t = 0; t < 3; t++) begin
            @(negedge clk);
            rb_en = 1'b1;
            rb_tile = TAW'(t);
            rb_bank = 4'd0;
            @(negedge clk);
            // RAW HEX: an integer cast prints X as nought (fault 187), and the whole question here is whether the read
            // gives a value or an unknown.
            $display("NOTE store tile %0d bank 0: scale %0d codes %h %h %h %h | en %b tile %0d bank %0d v %b q %h",
                     t, int'(row_scale), row_block[0], row_block[1], row_block[2], row_block[3],
                     dut.u_store.row_en, int'(dut.u_store.row_tile), int'(dut.u_store.row_bank),
                     dut.u_store.row_v_q, dut.u_store.row_word_q);
            $display("NOTE store raw: rb_on %b row_en %b row_tile %h row_bank %h bench rb_tile %h rb_bank %h",
                     dut.rb_on, dut.u_store.row_en, dut.u_store.row_tile, dut.u_store.row_bank,
                     rb_tile, rb_bank);
        end
        // THE GRADIENT'S OWN TILES, against the fixture, so "the store is right" is checked for the second operand too
        for (int t = 512; t < 514; t++) begin
            @(negedge clk);
            rb_en = 1'b1;
            rb_tile = TAW'(t);
            rb_bank = 4'd0;
            @(negedge clk);
            $display("NOTE grad store tile %0d bank 0: scale %0d codes %h %h %h %h | fixture %0d %0d %0d %0d (scale %0d)",
                     t, int'(row_scale), row_block[0], row_block[1], row_block[2], row_block[3],
                     vZc[0][0], vZc[0][1], vZc[0][2], vZc[0][3], vZSc[0]);
        end
        rb_en = 1'b0;

        // ---- dW against the reference
        for (int m = 0; m < 64; m++)
            for (int n = 0; n < 12; n++) begin
                checks++;
                if (longint'($signed(gotW[(m/BLOCK)*12 + n][m % BLOCK])) !== longint'(aDW[m][n])) begin
                    fails++;
                    if (fails <= 10)
                        $display("FAIL: dW [%0d][%0d] is %0d, python %0d", m, n,
                                 longint'($signed(gotW[(m/BLOCK)*12 + n][m % BLOCK])), aDW[m][n]);
                end
            end

        // ---- dA against the reference
        for (int i = 0; i < 128; i++)
            for (int f = 0; f < 64; f++) begin
                checks++;
                if (longint'($signed(gotA[(i/BLOCK)*FMAX + f][i % BLOCK])) !== longint'(vDA[i][f])) begin
                    fails++;
                    if (fails <= 20)
                        $display("FAIL: dA [%0d][%0d] is %0d, python %0d", i, f,
                                 longint'($signed(gotA[(i/BLOCK)*FMAX + f][i % BLOCK])), vDA[i][f]);
                end
            end

        if (fails == 0)
            $display(" PASS: stage_seq one layer's gradient from the store, dW 64x12 and dA 128x64, %0d checks, 0 failures",
                     checks);
        else
            $display("FAIL: stage_seq %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
