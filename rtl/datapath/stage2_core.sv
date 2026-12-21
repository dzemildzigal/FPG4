`timescale 1ns/1ps

// stage2_core: the stage-2 activation store, the one engine and the streaming backward layer loop.
//
// Storage:
//   0..783      A0 forward 1-D block records (images outer, feature blocks inner)
//   1024..1087  A1 forward 1-D block records + masks
//   1152..1215  A2 forward 1-D block records + masks
//   1216..1279  dZ row records   (class block outer, image inner)
//   1280..1343  dZ column records (class block outer, class inner)
//   1344..1799  scratch for transposed W tile records (layers 1 and 2 only)
module stage2_core
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 64,
    parameter int unsigned AW    = 15,
    parameter int unsigned ACC_DEPTH = 2048,
    parameter int unsigned NLAYER = 2,
    parameter int unsigned NLW    = 2,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned GW     = 48,
    parameter bit          WL3_DATA_SHARE = 1'b0  // top drives tr_wbeat_data and wl3_beat_data from one bus
)(
    input  logic                     clk,
    input  logic                     clr,

    // ------------------------------------------------------------------ forward side (fwd_shell)
    input  logic                     fwd_start,
    input  logic [7:0]               fwd_kb, fwd_n, fwd_m,
    input  logic [11:0]              fwd_ac_base, fwd_wc_base,
    input  logic signed [8:0]        fwd_p,
    input  logic                     fwd_wstream,
    input  logic [14:0]              fwd_acc_base,
    input  logic                     fwd_ext_rd,
    input  logic                     ext_rd_en,
    input  logic [14:0]              ext_rd_addr,
    output logic signed [GW-1:0]     ext_rd_data[LANES],

    input  logic                     blk_we,
    input  logic [11:0]              blk_addr,
    input  payload_t                 blk_data[BLOCK],
    input  scale_t                   blk_scale,
    input  logic [BLOCK-1:0]         blk_msk,

    input  logic                     wl_start,
    input  logic [31:0]              wl_tiles,
    input  logic [7:0]               wl_kb,
    input  logic                     wl3_beat_valid,
    input  logic [63:0]              wl3_beat_data[3],
    output logic                     wl3_beat_ready,
    output logic [31:0]              wl_super_loaded,

    output logic                     fwd_busy, fwd_done,
    output logic                     dbg_lane_valid, dbg_acc_we,
    output logic [14:0]              dbg_acc_addr,
    output logic signed [GW-1:0]     dbg_acc0,
    output logic [31:0]              dbg_first_fire,
    output logic [7:0]               dbg_fires,
    output logic [2:0]               dbg_phase,
    output logic [71:0]              dbg_word,
    input  logic                     dbg_en,
    input  logic [14:0]              dbg_addr,

    // ------------------------------------------------------------------ training side
    input  logic                     tr_start,
    input  logic [NLAYER-1:0]        tr_rot,
    input  logic [NLW:0]             tr_nlayer,
    input  logic signed [8:0]        p_z[NLAYER], p_w[NLAYER],
    input  logic [15:0]              n_img[NLAYER], n_feat[NLAYER], n_cls[NLAYER], ng_a[NLAYER],
    input  logic [15:0]              base_a[NLAYER], base_z[NLAYER], base_w[NLAYER],
    input  logic [15:0]              nrec_w[NLAYER],
    input  logic [15:0]              wv_tiles[NLAYER],
    input  logic [RAW-1:0]           rec_base[NLAYER], rec_stride[NLAYER],

    // host dZ raw integers (16 images x 16 columns at the last layer's point)
    input  logic                     wn_wr_en,
    input  logic [2:0]               wn_wr_blk,
    input  logic [3:0]               wn_wr_img,
    input  logic [5:0]               wn_wr_pos,
    input  logic signed [39:0]       wn_wr_val,

    // training weight stream from the 3-port read masters and merge
    output logic                     tr_wload_start,
    output logic [31:0]              tr_wload_tiles,
    output logic [7:0]               tr_wload_kb,
    output logic [31:0]              tr_wload_base,
    output logic [31:0]              tr_wload_beats,
    output logic [31:0]              tr_wload_pbeats,
    output logic [31:0]              tr_wload_poff,
    input  logic                     tr_wbeat_valid,
    input  logic [63:0]              tr_wbeat_data[3],
    output logic                     tr_wbeat_ready,

    // record writer to rec_axi_wr
    output logic                     dwr_en,
    output logic [RAW-1:0]           dwr_addr,
    output logic [63:0]              dwr_data,
    input  logic                     rec_stall,

    output logic                     tr_busy, tr_done,
    output logic [3:0]               tr_layer,

    // shared encoder and maximum unit (training side)
    output logic                     tenc_start,
    output logic signed [8:0]        tenc_p_exp,
    output logic                     tenc_up,
    output logic signed [ACC_W-1:0]  tenc_v[BLOCK],
    output logic                     tenc_vs[BLOCK],
    output logic signed [ACC_W-1:0]  tenc_amax,
    output logic                     tenc_amax_ok,
    input  payload_t                 tenc_p[BLOCK],
    input  scale_t                   tenc_scale,
    input  logic                     tenc_clip,
    input  logic                     tenc_done,
    output logic                     tmax_start, tmax_valid, tmax_last,
    output logic signed [ACC_W-1:0]  tmax_v[4],
    input  logic signed [ACC_W-1:0]  tmax_mag,
    input  logic                     tmax_done
);

    localparam int unsigned ACT_AW    = 11;
    localparam int unsigned Z_ROW_BASE0 = 1216;
    localparam int unsigned Z_COL_BASE0 = 1280;
    localparam int unsigned WSCR_BASE   = 1344;
    localparam int unsigned Z_ROW_BASE1 = 1600;
    localparam int unsigned Z_COL_BASE1 = 1728;
    localparam logic [15:0] HAD_SIGN_BITS = 16'hd4a5;

    // early declarations used by the instances below
    logic tr_busy_q, mode_fwd_q, tc_in_sel_w;
    logic [31:0] tr_nrec_w_q;
    logic [RAW-1:0] gr_base_q, gr_stride_q;
    logic [15:0] gr_nrec_q, gr_goff_q;
    logic signed [8:0] cur_pa_q, pdz_next_q;
    logic z_ready_q;
    logic z_bank_q;
    logic [5:0] pa_exp_q;

    // ------------------------------------------------------------------ act_store
    logic [71:0] act_wr_word;
    logic        act_wr_en;
    logic [ACT_AW-1:0] act_wr_addr;
    logic [15:0] act_wr_msk;
    logic        act_rd_en;
    logic [ACT_AW-1:0] act_rd_addr;
    logic [71:0] act_rd_word;
    logic [15:0] act_rd_msk;
    logic        act_rd_valid;

    act_store #(.DEPTH(2048), .AW(ACT_AW)) u_act (
        .clk(clk), .clr(clr),
        .wr_en(act_wr_en), .wr_addr(act_wr_addr), .wr_data(act_wr_word), .wr_msk(act_wr_msk),
        .rd_en(act_rd_en), .rd_addr(act_rd_addr), .rd_data(act_rd_word), .rd_msk(act_rd_msk), .rd_valid(act_rd_valid));

    // ------------------------------------------------------------------ one engine core
    logic eng_start, eng_rd_en;
    logic [AW-1:0] eng_rd_addr_a;
    logic [AW-1:0] eng_rd_addr_w[LANES];
    payload_t eng_rd_block_a[BLOCK];
    scale_t   eng_rd_scale_a;
    payload_t eng_rd_block_w[LANES][BLOCK];
    scale_t   eng_rd_scale_w[LANES];
    logic eng_lane_clr, eng_lane_valid, eng_lane_last;
    payload_t eng_ia[LANES][BLOCK], eng_iw[LANES][BLOCK];
    scale_t eng_sca[LANES], eng_scw[LANES];
    logic signed [ACC_W-1:0] eng_acc[LANES];
    logic eng_ovf[LANES], eng_nan[LANES], eng_acc_valid, eng_acc_we;
    logic [AW-1:0] eng_acc_addr;
    logic eng_busy, eng_done, eng_super_done;
    logic [7:0] eng_fires;
    logic [2:0] eng_phase;
    logic as_rd_en;
    logic [AW-1:0] as_rd_addr;
    logic signed [ACC_W-1:0] as_rd_data[LANES];

    // engine configuration (latched for the current engine run)
    logic [7:0] e_kb, e_n, e_m;
    logic [AW-1:0] e_ac_base, e_wc_base, e_acc_base;
    logic e_swap, e_wstream, e_st_mode;
    logic [AW-1:0] e_ac_blk_st, e_ac_row_st, e_w_blk_st, e_w_col_st, e_ac_grp_st, e_w_grp_st;
    logic signed [8:0] e_p;
    logic [31:0] e_wbuf_loaded;

    engine_core #(.FMT(SCALE_UE6M2), .LANES(LANES), .AW(AW), .ACC_DEPTH(ACC_DEPTH)) u_core (
        .clk(clk), .clr(clr), .start(eng_start),
        .kb_count(e_kb), .n_count(e_n), .m_count(e_m),
        .ac_base(e_ac_base), .wc_base(e_wc_base),
        .w_swap(e_swap), .w_stream(e_wstream), .wbuf_loaded(e_wbuf_loaded), .w_nst_in('0),
        .st_mode(e_st_mode),
        .ac_blk_st(e_ac_blk_st), .ac_row_st(e_ac_row_st),
        .w_blk_st(e_w_blk_st), .w_col_st(e_w_col_st), .ac_grp_st(e_ac_grp_st), .w_grp_st(e_w_grp_st),
        .acc_base(e_acc_base), .p_exp(e_p),
        .rd_en(eng_rd_en), .rd_addr_a(eng_rd_addr_a), .rd_addr_w(eng_rd_addr_w),
        .rd_block_a(eng_rd_block_a), .rd_scale_a(eng_rd_scale_a),
        .rd_block_w(eng_rd_block_w), .rd_scale_w(eng_rd_scale_w),
        .lane_clr(eng_lane_clr), .lane_valid(eng_lane_valid), .lane_last(eng_lane_last),
        .ia(eng_ia), .iw(eng_iw), .sc_a(eng_sca), .sc_w(eng_scw),
        .acc(eng_acc), .ovf(eng_ovf), .nan(eng_nan), .acc_valid(eng_acc_valid),
        .acc_we(eng_acc_we), .acc_addr(eng_acc_addr),
        .as_rd_en(as_rd_en), .as_rd_addr(as_rd_addr), .as_rd_data(as_rd_data),
        .busy(eng_busy), .done(eng_done), .fires(eng_fires), .phase(eng_phase), .super_done(eng_super_done));

    always_comb begin
        for (int l = 0; l < LANES; l++) ext_rd_data[l] = GW'(as_rd_data[l]);
        dbg_acc0 = GW'(eng_acc[0]);
    end

    // ------------------------------------------------------------------ weight window and two loaders
    logic ww_wr_en_fwd[LANES];
    logic [8:0] ww_wr_addr_fwd[LANES];
    logic [71:0] ww_wr_data_fwd[LANES];
    logic tr_ww_en;
    logic [3:0] tr_ww_lane;
    logic [8:0] tr_ww_addr;
    logic da_wl_cap;
    logic [71:0] tc_out_rec;
    logic ww_wr_en[LANES];
    logic [8:0] ww_wr_addr[LANES];
    logic [71:0] ww_wr_data[LANES];
    logic [8:0] ww_rd_addr[LANES];
    logic [71:0] ww_rd_data[LANES];

    logic pu_rec_valid, pu_rec_ready, pu_rec_ready_train;
    logic [1:0] pu_rec_count;
    logic [71:0] pu_rec_data[3];
    logic wl_rec_ready;
    logic [2:0] wf_cnt;

    // ONE DATA BUS FOR BOTH LOADERS. The forward loader already routes its three record slots to every lane
    // by a constant slot index. During training the three slots carry the single training record, so the
    // sixteen lane write-data muxes disappear; only three 72-bit muxes remain.
    logic [71:0] wfwd_rec_data[3];
    logic [71:0] tr_wfwd_rec;
    for (genvar p = 0; p < 36; p++) begin : g_trrec_mux
        mux2_pair u_m (.sel(da_wl_cap),
            .a0(tc_out_rec[2*p]),  .a1(tc_out_rec[2*p+1]),
            .b0(act_rd_word[2*p]), .b1(act_rd_word[2*p+1]),
            .y0(tr_wfwd_rec[2*p]), .y1(tr_wfwd_rec[2*p+1]));
    end
    for (genvar j = 0; j < 3; j++) begin : g_wfrec_mux
        for (genvar p = 0; p < 36; p++) begin : g_p
            mux2_pair u_m (.sel(tr_busy_q),
                .a0(pu_rec_data[j][2*p]), .a1(pu_rec_data[j][2*p+1]),
                .b0(tr_wfwd_rec[2*p]),    .b1(tr_wfwd_rec[2*p+1]),
                .y0(wfwd_rec_data[j][2*p]), .y1(wfwd_rec_data[j][2*p+1]));
        end
    end

    weight_loader3_rec #(.LANES(LANES), .AW(9)) u_wfwd (
        .clk(clk), .clr(clr), .start(wl_start), .n_tiles(wl_tiles), .kb_count(wl_kb),
        .buf_release(eng_super_done),
        .rec_valid(pu_rec_valid && !tr_busy_q), .rec_ready(wl_rec_ready),
        .rec_cnt(pu_rec_count), .rec_data(wfwd_rec_data),
        .wr_en(ww_wr_en_fwd), .wr_addr(ww_wr_addr_fwd), .wr_data(ww_wr_data_fwd),
        .busy(), .done(), .recs_written(), .tiles_done(),
        .super_loaded(wl_super_loaded), .buf_free0(), .buf_free1());

    // ONE SHARED ADDRESS BUS ABOVE SIXTEEN LANES. Every lane gets the same loader write address in that build,
    // so one 9-bit mux selects between the forward and training addresses for all lanes.
    logic [8:0] ww_wr_addr_m;
    for (genvar p = 0; p < 9/2; p++) begin : g_wwaddr_mux
        mux2_pair u_m (.sel(tr_busy_q),
            .a0(ww_wr_addr_fwd[0][2*p]), .a1(ww_wr_addr_fwd[0][2*p+1]),
            .b0(tr_ww_addr[2*p]),        .b1(tr_ww_addr[2*p+1]),
            .y0(ww_wr_addr_m[2*p]),      .y1(ww_wr_addr_m[2*p+1]));
    end
    assign ww_wr_addr_m[8] = tr_busy_q ? tr_ww_addr[8] : ww_wr_addr_fwd[0][8];
    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            if (LANES > 16) ww_wr_addr[l] = ww_wr_addr_m;
            else            ww_wr_addr[l] = tr_busy_q ? tr_ww_addr : ww_wr_addr_fwd[l];
            // The forward loader's own valid is already zero while training, so no extra gate is needed.
            if (l < BLOCK)
                ww_wr_en[l] = ww_wr_en_fwd[l] || (tr_busy_q && tr_ww_en && (tr_ww_lane == 4'(l)));
            else
                ww_wr_en[l] = ww_wr_en_fwd[l];
            ww_wr_data[l] = ww_wr_data_fwd[l];
            ww_rd_addr[l] = eng_rd_addr_w[l][8:0];
        end
    end

    weight_window #(.LANES(LANES), .AW(9)) u_wwin (
        .clk(clk), .wr_en(ww_wr_en), .wr_addr(ww_wr_addr), .wr_data(ww_wr_data),
        .rd_en(eng_rd_en), .rd_addr(ww_rd_addr), .rd_data(ww_rd_data));

    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            for (int i = 0; i < BLOCK; i++) eng_rd_block_w[l][i] = payload_t'(ww_rd_data[l][i*4 +: 4]);
            eng_rd_scale_w[l] = scale_t'(ww_rd_data[l][71:64]);
        end
    end

    // ------------------------------------------------------------------ act_store read/write mux
    // output handler signals from tile_codec (declared here because the write mux uses them)
    logic        tc_wr_en;
    logic [ACT_AW-1:0] tc_wr_addr;
    logic [71:0] tc_wr_word;

    logic [71:0] act_wr_word_fwd;
    always_comb begin
        act_wr_word_fwd = {blk_scale, 64'd0};
        for (int i = 0; i < BLOCK; i++) act_wr_word_fwd[i*4 +: 4] = blk_data[i];
    end
    for (genvar p = 0; p < 36; p++) begin : g_actwr_mux
        mux2_pair u_m (.sel(tr_busy_q),
            .a0(act_wr_word_fwd[2*p]), .a1(act_wr_word_fwd[2*p+1]),
            .b0(tc_wr_word[2*p]),      .b1(tc_wr_word[2*p+1]),
            .y0(act_wr_word[2*p]),     .y1(act_wr_word[2*p+1]));
    end
    always_comb begin
        act_wr_en = tr_busy_q ? tc_wr_en : blk_we;
    end
    for (genvar p = 0; p < ACT_AW/2; p++) begin : g_actaddr_mux
        mux2_pair u_m (.sel(tr_busy_q),
            .a0(blk_addr[2*p]),   .a1(blk_addr[2*p+1]),
            .b0(tc_wr_addr[2*p]), .b1(tc_wr_addr[2*p+1]),
            .y0(act_wr_addr[2*p]), .y1(act_wr_addr[2*p+1]));
    end
    if (ACT_AW % 2) begin : g_actaddr_odd
        assign act_wr_addr[ACT_AW-1] = tr_busy_q ? tc_wr_addr[ACT_AW-1] : blk_addr[ACT_AW-1];
    end
    for (genvar p = 0; p < BLOCK/2; p++) begin : g_actmsk_mux
        mux2_pair u_m (.sel(tr_busy_q),
            .a0(blk_msk[2*p]), .a1(blk_msk[2*p+1]),
            .b0(1'b0),         .b1(1'b0),
            .y0(act_wr_msk[2*p]), .y1(act_wr_msk[2*p+1]));
    end

    logic ctrl_rd_en;
    logic [ACT_AW-1:0] ctrl_rd_addr;
    always_comb begin
        act_rd_en = eng_rd_en ? 1'b1 : ctrl_rd_en;
        for (int i = 0; i < BLOCK; i++) eng_rd_block_a[i] = payload_t'(act_rd_word[i*4 +: 4]);
        eng_rd_scale_a = scale_t'(act_rd_word[71:64]);
    end
    for (genvar p = 0; p < ACT_AW/2; p++) begin : g_actrdaddr_mux
        mux2_pair u_m (.sel(eng_rd_en),
            .a0(ctrl_rd_addr[2*p]),  .a1(ctrl_rd_addr[2*p+1]),
            .b0(eng_rd_addr_a[2*p]), .b1(eng_rd_addr_a[2*p+1]),
            .y0(act_rd_addr[2*p]),   .y1(act_rd_addr[2*p+1]));
    end
    if (ACT_AW % 2) begin : g_actrdaddr_odd
        assign act_rd_addr[ACT_AW-1] = eng_rd_en ? eng_rd_addr_a[ACT_AW-1] : ctrl_rd_addr[ACT_AW-1];
    end

    // training read of the accumulator store
    logic tr_as_rd_en;
    logic [AW-1:0] tr_as_rd_addr;
    always_comb begin
        as_rd_en = mode_fwd_q ? ext_rd_en : tr_as_rd_en;
    end
    logic [AW-1:0] ext_rd_addr_w;
    assign ext_rd_addr_w = AW'(ext_rd_addr);
    for (genvar p = 0; p < AW/2; p++) begin : g_asrdaddr_mux
        mux2_pair u_m (.sel(mode_fwd_q),
            .a0(tr_as_rd_addr[2*p]),   .a1(tr_as_rd_addr[2*p+1]),
            .b0(ext_rd_addr_w[2*p]),   .b1(ext_rd_addr_w[2*p+1]),
            .y0(as_rd_addr[2*p]),      .y1(as_rd_addr[2*p+1]));
    end
    if (AW % 2) begin : g_asrdaddr_odd
        assign as_rd_addr[AW-1] = mode_fwd_q ? ext_rd_addr_w[AW-1] : tr_as_rd_addr[AW-1];
    end

    // ------------------------------------------------------------------ tile codec (shared)
    logic tc_start;
    logic signed [8:0] tc_p_exp;
    logic tc_up, tc_transpose, tc_int_mode, tc_emit_both;
    logic tc_int_valid, tc_int_ready;
    logic [3:0] tc_int_row, tc_int_col;
    logic signed [ACC_W-1:0] tc_int_d;
    logic tc_in_valid, tc_in_ready;
    logic [71:0] tc_in_rec;
    logic tc_out_valid, tc_out_ready;
    logic [3:0] tc_out_idx;
    logic tc_out_col;
    logic tc_busy, tc_done;
    logic [31:0] tc_tiles, tc_clips;
    logic [31:0] tc_dbg_tiles;

    tile_reencode #(.PW(PW), .TAW(8)) u_codec (
        .clk(clk), .clr(clr),
        .start(tc_start), .p_exp(tc_p_exp), .up(tc_up), .transpose(tc_transpose),
        .int_mode(tc_int_mode), .int_valid(tc_int_valid), .int_ready(tc_int_ready),
        .int_row(tc_int_row), .int_col(tc_int_col), .int_d(tc_int_d),
        .emit_both(tc_emit_both), .out_col(tc_out_col),
        .in_valid(tc_in_valid), .in_ready(tc_in_ready), .in_rec(tc_in_rec),
        .busy(tc_busy), .done(tc_done), .tiles(tc_tiles), .clips(tc_clips),
        .out_valid(tc_out_valid), .out_ready(tc_out_ready), .out_rec(tc_out_rec), .out_idx(tc_out_idx),
        .enc_start_o(tenc_start), .enc_p_exp_o(tenc_p_exp), .enc_up_o(tenc_up),
        .enc_v_o(tenc_v), .enc_vs_o(tenc_vs), .enc_amax_o(tenc_amax), .enc_amax_ok_o(tenc_amax_ok),
        .enc_p_i(tenc_p), .enc_scale_i(tenc_scale), .enc_clip_i(tenc_clip), .enc_done_i(tenc_done),
        .amax_start_o(tmax_start), .amax_valid_o(tmax_valid), .amax_last_o(tmax_last),
        .amax_v_o(tmax_v), .amax_mag_i(tmax_mag), .amax_done_i(tmax_done));
    assign tc_out_ready = 1'b1;

    // ------------------------------------------------------------------ hadamard16 for rotation
    logic had_load, had_start, had_busy;
    logic [3:0] had_ld_q;
    logic signed [ACC_W-1:0] had_load_x;
    logic had_valid_o;
    logic [3:0] had_rd_idx;
    logic signed [ACC_W-1:0] had_rd_y;
    logic signed [ACC_W-1:0] as_rd_sel;
    // One register stage before the serial Hadamard breaks the state -> lane mux -> sign-negate path.
    // The last load happens on the launch clock, aligned with the start pulse.
    logic                    rot_ld_en_q;
    logic [3:0]              rot_ld_idx_q;
    logic signed [ACC_W-1:0] rot_ld_x_q;
    hadamard16_ser #(.W(ACC_W), .OW(ACC_W)) u_had (
        .clk(clk), .clr(clr),
        .load_en(rot_ld_en_q), .load_idx(rot_ld_idx_q), .load_x(rot_ld_x_q), .in_sign(HAD_SIGN_BITS),
        .start(had_start), .busy(had_busy), .done_o(had_valid_o),
        .rd_idx(had_rd_idx), .rd_y(had_rd_y));
    assign had_load_x = as_rd_sel;

    // ------------------------------------------------------------------ host dZ buffer (16 images x 16 columns)
    (* ram_style = "block" *) logic signed [39:0] hz_mem [0:255];
    logic [7:0] hz_rd_addr;
    logic hz_rd_en;
    logic signed [39:0] hz_q;
    always_ff @(posedge clk) begin
        if (wn_wr_en) hz_mem[{wn_wr_img, wn_wr_pos[3:0]}] <= wn_wr_val;
        if (hz_rd_en) hz_q <= hz_mem[hz_rd_addr];
    end

    // ------------------------------------------------------------------ 3-port unpacker for training W re-encode
    logic pu_start;
    logic pu_busy, pu_done;
    logic [31:0] pu_recs, pu_beats;
    logic pu_beat_ready;
    logic [31:0] pu_start_total;
    logic pu_beat_valid_m;
    logic [63:0] pu_beat_data_m[3];
    logic [31:0] pu_start_fwd;
    assign pu_start_fwd = {wl_tiles[27:0], 4'b0000};
    for (genvar p = 0; p < 16; p++) begin : g_pustart_mux
        mux2_pair u_m (.sel(tr_busy_q),
            .a0(pu_start_fwd[2*p]), .a1(pu_start_fwd[2*p+1]),
            .b0(tr_nrec_w_q[2*p]),  .b1(tr_nrec_w_q[2*p+1]),
            .y0(pu_start_total[2*p]), .y1(pu_start_total[2*p+1]));
    end
    always_comb begin
        pu_beat_valid_m = tr_busy_q ? tr_wbeat_valid : wl3_beat_valid;
        for (int k = 0; k < 3; k++) begin
            if (WL3_DATA_SHARE) pu_beat_data_m[k] = tr_wbeat_data[k];
            else                pu_beat_data_m[k] = tr_busy_q ? tr_wbeat_data[k] : wl3_beat_data[k];
        end
    end
    assign tr_wbeat_ready  = tr_busy_q && pu_beat_ready;
    assign wl3_beat_ready  = !tr_busy_q && pu_beat_ready;
    assign pu_rec_ready    = tr_busy_q ? pu_rec_ready_train : wl_rec_ready;
    assign pu_rec_ready_train = tr_busy_q && (wf_cnt == 3'd0);
    pack_unpack3 #(.PORTS(3)) u_pu (
        .clk(clk), .clr(clr), .start(tr_busy_q ? pu_start : wl_start), .rec_total(pu_start_total),
        .beat_valid(pu_beat_valid_m), .beat_ready(pu_beat_ready), .beat_data(pu_beat_data_m),
        .rec_valid(pu_rec_valid), .rec_ready(pu_rec_ready), .rec_count(pu_rec_count), .rec_data(pu_rec_data),
        .busy(pu_busy), .done(pu_done), .recs_out(pu_recs), .beats_in(pu_beats));

    // three-entry circular FIFO fed by pack_unpack3; a new chunk enters only when the FIFO is empty.
    // Reading through a read pointer removes the 72-bit shift multiplexers; only the three-entry head select remains.
    logic [71:0] wf_bank[3];
    logic [1:0]  wf_rd_q;
    logic wf_push, wf_pop;
    assign wf_push = pu_rec_valid && pu_rec_ready_train;
    always_ff @(posedge clk) begin
        if (clr || pu_start) begin
            wf_cnt  <= 3'd0;
            wf_rd_q <= 2'd0;
        end else if (wf_push) begin
            wf_bank[0] <= pu_rec_data[0];
            wf_bank[1] <= pu_rec_data[1];
            wf_bank[2] <= pu_rec_data[2];
            wf_cnt     <= {1'b0, pu_rec_count};
            wf_rd_q    <= 2'd0;
        end else if (wf_pop) begin
            wf_rd_q <= (wf_rd_q == 2'd2) ? 2'd0 : (wf_rd_q + 2'd1);
            wf_cnt  <= wf_cnt - 3'd1;
        end
    end

    // ------------------------------------------------------------------ gradient record writer
    logic gr_start;
    logic gr_vld, gr_ready, gr_busy, gr_done;
    logic [3:0] gr_idx;
    logic signed [GW-1:0] gr_src_val;
    logic gr_src_dw, gr_rot_bias;
    logic [3:0] gr_ld_q;

    grad_rec_ser #(.GW(GW), .AW(RAW)) u_grad (
        .clk(clk), .clr(clr),
        .start(gr_start), .stall(rec_stall),
        .base(gr_base_q), .stride(gr_stride_q), .nrec(gr_nrec_q), .goff(gr_goff_q),
        .vld(gr_vld), .src_val(gr_src_val), .src_idx(gr_idx),
        .wr_en(dwr_en), .wr_addr(dwr_addr), .wr_data(dwr_data),
        .ready(gr_ready), .busy(gr_busy), .done(gr_done));



    // ------------------------------------------------------------------ FSM declarations
    typedef enum logic [6:0] {
        S_IDLE,
        S_FWD_TRIG, S_FWD_WAIT, S_FWD_DONE_P,
        S_L_INIT,
        S_Z_INIT, S_Z_TILE_START, S_HZ_READ, S_HZ_CAP,
        S_Z_TILE_WAIT, S_Z_BIAS_SEND, S_Z_BIAS_WAIT,
        S_A_SCAN_INIT, S_A_SCAN_READ, S_A_SCAN_CAP,
        S_A_PREP_INIT, S_A_PREP_START, S_A_READ, S_A_CAP, S_A_SEND,
        S_A_TILE_WAIT, S_A_NEXT,
        S_ADW_INIT, S_GR_W_START,
        S_DW_TILE_START,
        S_ENG_START, S_ENG_WAIT,
        S_DW_D_READ, S_DW_D_CAP, S_DW_D_SEND,
        S_DW_NEXT, S_DW_FIN, S_DW_FIN_WAIT,
        S_WLOAD_INIT, S_WLOAD_START, S_WLOAD_RUN, S_WLOAD_TILE_DONE, S_WLOAD_DONE,
        S_DA_LOAD_INIT, S_DA_WL_READ, S_DA_WL_CAP, S_DA_LOAD_NEXT, S_DA_ENG_SETUP,
        S_ROT_INIT, S_ROT_READ, S_ROT_LOAD, S_ROT_LAUNCH, S_ROT_HAD, S_ROT_SUM, S_ROT_TILE_WAIT,
        S_ROT_BIAS_SEND, S_ROT_BIAS_WAIT, S_ROT_NEXT, S_ROT_FIN,
        S_DONE
    } st_e;
    st_e st;
    assign da_wl_cap = (st == S_DA_WL_CAP);
    assign had_start = (st == S_ROT_LAUNCH);
    assign had_load  = (st == S_ROT_LOAD);

    typedef enum logic [2:0] {TM_NONE, TM_Z, TM_APREP, TM_ADW, TM_WLOAD, TM_ROT} tmode_e;
    tmode_e tc_mode_q;

    typedef enum logic [1:0] {AP_PREP, AP_DW} apurpose_e;
    apurpose_e a_purpose_q;

    typedef enum logic [1:0] {RET_DW, RET_DA} eret_e;
    eret_e eng_ret_q;

    logic tr_done_q;
    logic fwd_done_q;
    logic tr_start_q;

    // forward latches: the engine configuration registers are shared with the training setup.
    logic e_wstream_q;
    logic fwd_busy_seen_q;

    // training engine latches
    logic [7:0] tr_e_kb_q, tr_e_n_q, tr_e_m_q;
    logic [AW-1:0] tr_e_ac_q, tr_e_wc_q, tr_e_acc_q;
    logic [AW-1:0] tr_e_ac_blk_q, tr_e_ac_row_q, tr_e_w_blk_q, tr_e_w_col_q, tr_e_ac_grp_q, tr_e_w_grp_q;
    logic signed [8:0] tr_e_p_q;
    logic tr_busy_seen_q;

    // current layer descriptors
    logic [3:0] cur_lay;
    logic [15:0] cur_ng, cur_ncb, cur_nrecw;
    logic [15:0] cur_base_a, cur_wvtiles;
    logic [31:0] cur_wbase;
    logic [RAW-1:0] cur_recw_base, cur_recb_base;
    logic signed [8:0] cur_pw, cur_pdz, cur_pgdw, cur_pgda;
    logic [NLAYER-1:0] tr_rot_q;

    // stats tracks
    logic [5:0] a_min_q, a_max_q, z_min_q, z_max_q, w_min_q, w_max_q, nz_min_q, nz_max_q;
    logic a_any_q, z_any_q, w_any_q, nz_any_q;
    logic scale_cap_q;

    // loop counters
    logic [5:0] z_g_q;
    logic [15:0] scan_i_q, scan_cnt_q;
    logic [5:0] a_kb_q, a_img_q;
    logic [ACT_AW-1:0] a_row_base_q;
    logic [71:0] a_rec_q;
    logic a_rec_valid_q;
    logic [5:0] dw_b_q, dw_kb_q, dw_m_q;
    logic [5:0] w_tile_q, w_tile_cnt_q, w_rec_cnt_q;
    logic [5:0] da_b_q, da_j_q, da_g_q;
    logic [ACT_AW-1:0] da_tile_idx_q;
    logic [5:0] rot_g_q, rot_img_q;
    logic [ACT_AW-1:0] rot_mask_base_q;
    logic msk_sel;
    logic [3:0] dyn_idx;
    logic signed [ACC_W-1:0] sum_addend;
    logic [39:0] hz_val_q;
    logic [3:0] hz_col_q, hz_img_q;

    // bias sums, accumulated one element per clock by one shared adder
    (* shreg_extract = "no" *) logic signed [47:0] bsum_q[BLOCK];
    logic [3:0] sum_i_q;
    logic signed [47:0] sum_new_c;
    logic bsum_clr;
    logic sum_step;

    // grad_rec control
    logic gr_vld_c;
    logic [3:0] bias_rec_g_q;

    // wload parameters latched
    logic tr_wload_start_q;
    logic [31:0] wload_tiles_q, wload_beats_q, wload_pbeats_q, wload_poff_q, wload_base_q;
    logic [7:0] wload_kb_q;

    // combinational point
    logic signed [8:0] pt_dw_c, pt_da_c;

    // tile input mux assignments below

    assign tr_busy = tr_busy_q;
    assign tr_done = tr_done_q;
    assign tr_layer = cur_lay;
    assign fwd_busy = (st == S_FWD_TRIG) || (st == S_FWD_WAIT);
    assign fwd_done = fwd_done_q;
    assign dbg_lane_valid = eng_lane_valid;
    assign dbg_acc_we = eng_acc_we;
    assign dbg_acc_addr = AW'(eng_acc_addr);
    assign dbg_first_fire = 32'd0;
    assign dbg_fires = eng_fires;
    assign dbg_phase = eng_phase;
    assign dbg_word = 72'd0;

    logic [ACT_AW-1:0] z_row_base_c, z_col_base_c, nx_row_base_c, nx_col_base_c;
    assign z_row_base_c  = z_bank_q ? ACT_AW'(Z_ROW_BASE1) : ACT_AW'(Z_ROW_BASE0);
    assign z_col_base_c  = z_bank_q ? ACT_AW'(Z_COL_BASE1) : ACT_AW'(Z_COL_BASE0);
    assign nx_row_base_c = z_bank_q ? ACT_AW'(Z_ROW_BASE0) : ACT_AW'(Z_ROW_BASE1);
    assign nx_col_base_c = z_bank_q ? ACT_AW'(Z_COL_BASE0) : ACT_AW'(Z_COL_BASE1);

    assign tr_wload_start  = tr_wload_start_q;
    assign tr_wload_tiles  = wload_tiles_q;
    assign tr_wload_kb     = wload_kb_q;
    assign tr_wload_base   = wload_base_q;
    assign tr_wload_beats  = wload_beats_q;
    assign tr_wload_pbeats = wload_pbeats_q;
    assign tr_wload_poff   = wload_poff_q;

    // point calculations: lo = minA+minZ, hi = maxA+maxZ; P = max(lo, hi-24)
    always_comb begin
        logic signed [8:0] lo, hi;
        if (!a_any_q || !z_any_q) pt_dw_c = 9'sd0;
        else begin
            lo = 9'(a_min_q) + 9'(z_min_q);
            hi = 9'(a_max_q) + 9'(z_max_q);
            pt_dw_c = (lo > (hi - 9'sd24)) ? lo : (hi - 9'sd24);
        end
        if (!z_any_q || !w_any_q) pt_da_c = 9'sd0;
        else begin
            lo = 9'(z_min_q) + 9'(w_min_q);
            hi = 9'(z_max_q) + 9'(w_max_q);
            pt_da_c = (lo > (hi - 9'sd24)) ? lo : (hi - 9'sd24);
        end
    end

    // engine config: one register set, written by the forward trigger or by the training setup.
    always_comb begin
        e_kb = tr_e_kb_q; e_n = tr_e_n_q; e_m = tr_e_m_q;
        e_ac_base = tr_e_ac_q; e_wc_base = tr_e_wc_q;
        e_swap = !mode_fwd_q; e_wstream = e_wstream_q; e_st_mode = !mode_fwd_q;
        e_wbuf_loaded = mode_fwd_q ? wl_super_loaded : 32'hffff_ffff;
        e_ac_blk_st = tr_e_ac_blk_q; e_ac_row_st = tr_e_ac_row_q;
        e_w_blk_st = tr_e_w_blk_q; e_w_col_st = tr_e_w_col_q;
        e_ac_grp_st = tr_e_ac_grp_q; e_w_grp_st = tr_e_w_grp_q;
        e_acc_base = tr_e_acc_q;
        e_p = tr_e_p_q;
    end

    // act_store read requests from controller
    always_comb begin
        ctrl_rd_en = 1'b0;
        ctrl_rd_addr = '0;
        case (st)
            S_A_SCAN_READ: begin
                ctrl_rd_en = 1'b1;
                ctrl_rd_addr = ACT_AW'(cur_base_a) + ACT_AW'(scan_i_q);
            end
            S_A_READ: begin
                ctrl_rd_en = 1'b1;
                ctrl_rd_addr = ACT_AW'(a_row_base_q) + ACT_AW'(a_kb_q);
            end
            S_DA_WL_READ: begin
                ctrl_rd_en = 1'b1;
                ctrl_rd_addr = ACT_AW'(WSCR_BASE) + (ACT_AW'(da_tile_idx_q) << 4) + ACT_AW'(da_j_q);
            end
            S_ROT_READ: begin
                ctrl_rd_en = 1'b1;
                ctrl_rd_addr = ACT_AW'(rot_mask_base_q);
            end
            default: ;
        endcase
    end

    // tile_codec input mux: one four-way mux (three FIFO entries or a_rec_q) instead of two levels.
    logic [1:0] wf_sel;
    always_comb begin
        tc_in_sel_w = (st == S_WLOAD_RUN) || (st == S_WLOAD_TILE_DONE);
        wf_pop = 1'b0;
        wf_sel = tc_in_sel_w ? wf_rd_q : 2'd3;
        case (wf_sel)
            2'd0: tc_in_rec = wf_bank[0];
            2'd1: tc_in_rec = wf_bank[1];
            2'd2: tc_in_rec = wf_bank[2];
            default: tc_in_rec = a_rec_q;
        endcase
        tc_in_valid = tc_in_sel_w ? (wf_cnt != 3'd0) : a_rec_valid_q;
        if (tc_in_sel_w && tc_in_valid && tc_in_ready) wf_pop = 1'b1;
        tc_int_valid = (st == S_HZ_CAP) || (st == S_ROT_SUM);
        tc_int_row   = (st == S_ROT_SUM) ? rot_img_q[3:0] : hz_img_q;
        tc_int_col   = (st == S_HZ_CAP) ? hz_col_q : sum_i_q;
        tc_int_d     = sum_addend;
    end

    // one shared adder feeds a rotating bias-sum shift register; after 16 steps the order is restored.
    // One six-input selector chooses the addend: host dZ, zero, rotated value, or masked accumulator value.
    // The function takes six inputs per bit (three data, three selects), so it maps to one LUT6 per bit
    // instead of three cascaded mux2_pair levels.
    logic [ACC_W-1:0] hz_ext;
    assign hz_ext = ACC_W'(signed'(hz_q));
    always_comb begin
        if (st == S_HZ_CAP)      sum_addend = hz_ext;
        else if (!msk_sel)       sum_addend = '0;
        else if (tr_rot_q[cur_lay]) sum_addend = ACC_W'(signed'(had_rd_y));
        else                     sum_addend = as_rd_sel;
    end
    assign sum_new_c  = bsum_q[0] + 48'(signed'(sum_addend));
    assign bsum_clr   = (st == S_Z_TILE_START) || (st == S_ROT_INIT);
    assign sum_step   = ((st == S_HZ_CAP) || (st == S_ROT_SUM)) && tc_int_ready;
    assign gr_src_dw   = (st == S_DW_D_SEND);
    assign gr_rot_bias = ((st == S_Z_BIAS_SEND) || (st == S_ROT_BIAS_SEND)) && gr_ready;
    // One lane-select mux serves the data path, the rotation load and the gradient walk. A second 16-to-one
    // 48-bit mux on the same bus cost area for no extra function.
    assign dyn_idx     = (st == S_ROT_LOAD) ? had_ld_q :
                         gr_src_dw ? gr_idx : sum_i_q;
    assign as_rd_sel   = as_rd_data[dyn_idx];
    assign msk_sel     = act_rd_msk[dyn_idx];
    // MASK ONCE, AFTER THE ROTATION CHOICE. A value is masked whether it comes from the accumulator read or
    // from the rotation result, so one mux selects the source and one mask gates both.
    assign had_rd_idx  = sum_i_q;
    for (genvar p = 0; p < GW/2; p++) begin : g_grsrc_mux
        mux2_pair u_m (.sel(gr_src_dw),
            .a0(bsum_q[0][2*p]), .a1(bsum_q[0][2*p+1]),
            .b0(as_rd_sel[2*p]), .b1(as_rd_sel[2*p+1]),
            .y0(gr_src_val[2*p]), .y1(gr_src_val[2*p+1]));
    end
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < BLOCK; i++) bsum_q[i] <= '0;
        end else if (bsum_clr) begin
            for (int i = 0; i < BLOCK; i++) bsum_q[i] <= '0;
        end else if (sum_step) begin
            for (int i = 0; i < BLOCK - 1; i++) bsum_q[i] <= bsum_q[i + 1];
            bsum_q[BLOCK - 1] <= sum_new_c;
        end else if (gr_rot_bias) begin
            for (int i = 0; i < BLOCK - 1; i++) bsum_q[i] <= bsum_q[i + 1];
            bsum_q[BLOCK - 1] <= bsum_q[0];
        end
    end


    // output handler from tile_codec
    always_comb begin
        tc_wr_en = 1'b0;
        tc_wr_addr = '0;
        tc_wr_word = tc_out_rec;
        tr_ww_en   = 1'b0;
        tr_ww_lane = 4'd0;
        tr_ww_addr = 9'd0;
        if (tc_out_valid) begin
            case (tc_mode_q)
                TM_Z: begin
                    tc_wr_en = 1'b1;
                    tc_wr_addr = (tc_out_col ? z_col_base_c : z_row_base_c) + (ACT_AW'(z_g_q) << 4) + ACT_AW'(tc_out_idx);
                end
                TM_ROT: begin
                    tc_wr_en = 1'b1;
                    tc_wr_addr = (tc_out_col ? nx_col_base_c : nx_row_base_c) + (ACT_AW'(rot_g_q) << 4) + ACT_AW'(tc_out_idx);
                end
                TM_WLOAD: begin
                    tc_wr_en = 1'b1;
                    tc_wr_addr = ACT_AW'(WSCR_BASE) + (ACT_AW'(w_tile_q) << 4) + ACT_AW'(tc_out_idx);
                end
                TM_ADW: begin
                    tr_ww_en   = 1'b1;
                    tr_ww_lane = tc_out_idx;
                    tr_ww_addr = 9'd0;
                end
                default: ;
            endcase
        end
        if (st == S_DA_WL_CAP) begin
            tr_ww_en   = 1'b1;
            tr_ww_lane = da_j_q[3:0];
            tr_ww_addr = 9'(da_b_q[3:0]);
        end
    end

    // gradient record vld
    always_comb begin
        gr_vld_c = 1'b0;
        case (st)
            S_DW_D_SEND: gr_vld_c = gr_ready;
            S_Z_BIAS_SEND: gr_vld_c = gr_ready;
            S_ROT_BIAS_SEND: gr_vld_c = gr_ready;
            default: ;
        endcase
    end
    assign gr_vld = gr_vld_c;

    // tile_codec config registers; FSM sets them
    logic signed [8:0] tc_pe_q;
    logic tc_up_q, tc_tr_q, tc_int_q, tc_both_q;
    assign tc_p_exp = tc_pe_q;
    assign tc_up = tc_up_q;
    assign tc_transpose = tc_tr_q;
    assign tc_int_mode = tc_int_q;
    assign tc_emit_both = tc_both_q;
    logic tc_start_q;
    assign tc_start = tc_start_q;

    // engine start
    logic eng_start_q;
    assign eng_start = eng_start_q;

    // accumulator-store read request in training
    always_comb begin
        tr_as_rd_en = 1'b0;
        tr_as_rd_addr = '0;
        if (st == S_DW_D_READ) begin
            tr_as_rd_en = 1'b1;
            tr_as_rd_addr = AW'(dw_m_q);
        end else if ((st == S_ROT_READ) || (st == S_ROT_LOAD)) begin
            tr_as_rd_en = 1'b1;
            tr_as_rd_addr = AW'(rot_img_q);
        end
    end

    // host dZ read request
    always_comb begin
        hz_rd_en = (st == S_HZ_READ);
        hz_rd_addr = {hz_img_q, hz_col_q};
    end

    assign pu_start = (st == S_WLOAD_START);



    // ------------------------------------------------------------------ main control
    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            tr_busy_q <= 1'b0;
            tr_done_q <= 1'b0;
            mode_fwd_q <= 1'b0;
            fwd_done_q <= 1'b0;
            tr_start_q <= 1'b0;
            tr_wload_start_q <= 1'b0;
            tc_start_q <= 1'b0;
            eng_start_q <= 1'b0;
            gr_start <= 1'b0;
            tc_mode_q <= TM_NONE;
            a_purpose_q <= AP_PREP;
            eng_ret_q <= RET_DW;
            tr_rot_q <= '0;
            z_ready_q <= 1'b0;
            z_bank_q <= 1'b0;
            scale_cap_q <= 1'b0;
            a_rec_valid_q <= 1'b0;
            a_rec_q <= 72'd0;
            cur_lay <= 4'd0;
            cur_ng <= 16'd0; cur_ncb <= 16'd0; cur_nrecw <= 16'd0;
            cur_base_a <= 16'd0; cur_wvtiles <= 16'd0; cur_wbase <= 32'd0;
            cur_recw_base <= '0; cur_recb_base <= '0;
            cur_pw <= 9'sd0; cur_pdz <= 9'sd0; cur_pgdw <= 9'sd0; cur_pgda <= 9'sd0;
            cur_pa_q <= 9'sd0; pdz_next_q <= 9'sd0;
            a_min_q <= 6'd63; a_max_q <= 6'd0; a_any_q <= 1'b0;
            z_min_q <= 6'd63; z_max_q <= 6'd0; z_any_q <= 1'b0;
            w_min_q <= 6'd63; w_max_q <= 6'd0; w_any_q <= 1'b0;
            nz_min_q <= 6'd63; nz_max_q <= 6'd0; nz_any_q <= 1'b0;
            z_g_q <= 6'd0; scan_i_q <= 16'd0; scan_cnt_q <= 16'd0;
            a_kb_q <= 6'd0; a_img_q <= 6'd0; a_row_base_q <= '0;
            dw_b_q <= 6'd0; dw_kb_q <= 6'd0; dw_m_q <= 6'd0;
            w_tile_q <= 6'd0; w_rec_cnt_q <= 6'd0;
            da_b_q <= 6'd0; da_j_q <= 6'd0; da_g_q <= 6'd0; da_tile_idx_q <= '0;
            rot_g_q <= 6'd0; rot_img_q <= 6'd0; rot_mask_base_q <= '0; had_ld_q <= 4'd0;
            hz_col_q <= 4'd0; hz_img_q <= 4'd0; hz_val_q <= 40'd0;
            sum_i_q <= 4'd0;
            gr_ld_q <= 4'd0;
            gr_base_q <= '0; gr_stride_q <= RAW'(32); gr_nrec_q <= 16'd0; gr_goff_q <= 16'd0;
            tr_nrec_w_q <= 32'd0;
            wload_tiles_q <= 32'd0; wload_beats_q <= 32'd0; wload_pbeats_q <= 32'd0;
            wload_poff_q <= 32'd0; wload_base_q <= 32'd0; wload_kb_q <= 8'd0;
            tc_pe_q <= 9'sd0; tc_up_q <= 1'b0; tc_tr_q <= 1'b0; tc_int_q <= 1'b0; tc_both_q <= 1'b0;
            tr_e_kb_q <= 8'd0; tr_e_n_q <= 8'd0; tr_e_m_q <= 8'd0;
            tr_e_ac_q <= '0; tr_e_wc_q <= '0; tr_e_acc_q <= '0;
            tr_e_ac_blk_q <= '0; tr_e_ac_row_q <= '0; tr_e_w_blk_q <= '0; tr_e_w_col_q <= '0;
            tr_e_ac_grp_q <= '0; tr_e_w_grp_q <= '0; tr_e_p_q <= 9'sd0;
            e_wstream_q <= 1'b0;
            rot_ld_en_q <= 1'b0; rot_ld_idx_q <= 4'd0; rot_ld_x_q <= '0;
            fwd_busy_seen_q <= 1'b0; tr_busy_seen_q <= 1'b0;
            pa_exp_q <= 6'd0;
        end else begin
            tr_start_q <= tr_start;
            fwd_done_q <= 1'b0;
            tc_start_q <= 1'b0;
            eng_start_q <= 1'b0;
            gr_start <= 1'b0;
            tr_wload_start_q <= 1'b0;
            rot_ld_en_q <= had_load;
            if (had_load) begin
                rot_ld_idx_q <= had_ld_q;
                rot_ld_x_q   <= had_load_x;
            end

            // tile scale capture (first output record of a tile)
            if (tc_out_valid && (tc_out_idx == 4'd0) && !scale_cap_q) begin
                scale_cap_q <= 1'b1;
                if (tc_out_rec[71:64] != 8'd0) begin
                    case (tc_mode_q)
                        TM_APREP: begin
                            a_any_q <= 1'b1;
                            if (tc_out_rec[71:66] < a_min_q) a_min_q <= tc_out_rec[71:66];
                            if (tc_out_rec[71:66] > a_max_q) a_max_q <= tc_out_rec[71:66];
                        end
                        TM_Z: begin
                            z_any_q <= 1'b1;
                            if (tc_out_rec[71:66] < z_min_q) z_min_q <= tc_out_rec[71:66];
                            if (tc_out_rec[71:66] > z_max_q) z_max_q <= tc_out_rec[71:66];
                        end
                        TM_WLOAD: begin
                            w_any_q <= 1'b1;
                            if (tc_out_rec[71:66] < w_min_q) w_min_q <= tc_out_rec[71:66];
                            if (tc_out_rec[71:66] > w_max_q) w_max_q <= tc_out_rec[71:66];
                        end
                        TM_ROT: begin
                            nz_any_q <= 1'b1;
                            if (tc_out_rec[71:66] < nz_min_q) nz_min_q <= tc_out_rec[71:66];
                            if (tc_out_rec[71:66] > nz_max_q) nz_max_q <= tc_out_rec[71:66];
                        end
                        default: ;
                    endcase
                end
            end

            case (st)
                S_IDLE: begin
                    tr_done_q <= 1'b0;
                    if (fwd_start) begin
                        mode_fwd_q <= 1'b1;
                        tr_e_kb_q <= fwd_kb; tr_e_n_q <= fwd_n; tr_e_m_q <= fwd_m;
                        tr_e_ac_q <= AW'(fwd_ac_base); tr_e_wc_q <= AW'(fwd_wc_base);
                        tr_e_p_q <= fwd_p; e_wstream_q <= fwd_wstream;
                        tr_e_acc_q <= AW'(fwd_acc_base);
                        tr_e_ac_blk_q <= '0; tr_e_ac_row_q <= '0;
                        tr_e_w_blk_q <= '0; tr_e_w_col_q <= '0;
                        tr_e_ac_grp_q <= '0; tr_e_w_grp_q <= '0;
                        st <= S_FWD_TRIG;
                    end else if (tr_start && !tr_start_q) begin
                        mode_fwd_q <= 1'b0;
                        e_wstream_q <= 1'b1;
                        tr_busy_q <= 1'b1;
                        tr_done_q <= 1'b0;
                        tr_rot_q <= tr_rot;
                        z_ready_q <= 1'b0;
                        z_bank_q <= 1'b0;
                        cur_lay <= 4'(int'(tr_nlayer) - 1);
                        st <= S_L_INIT;
                    end
                end

                S_FWD_TRIG: begin
                    eng_start_q <= 1'b1;
                    fwd_busy_seen_q <= 1'b0;
                    st <= S_FWD_WAIT;
                end
                S_FWD_WAIT: begin
                    if (!fwd_busy_seen_q && eng_busy) fwd_busy_seen_q <= 1'b1;
                    if (eng_done && (fwd_busy_seen_q || eng_busy)) begin
                        fwd_done_q <= 1'b1;
                        st <= S_FWD_DONE_P;
                    end
                end
                S_FWD_DONE_P: st <= S_IDLE;

                // ---------------------------------------------------------- layer initialisation
                S_L_INIT: begin
                    cur_ng    <= ng_a[cur_lay];
                    cur_ncb   <= 16'((n_cls[cur_lay] + 16'd15) >> 4);
                    cur_nrecw <= nrec_w[cur_lay];
                    cur_base_a <= base_a[cur_lay];
                    cur_wvtiles <= wv_tiles[cur_lay];
                    cur_wbase <= {base_w[cur_lay], base_z[cur_lay]};
                    cur_recw_base <= rec_base[cur_lay];
                    cur_recb_base <= rec_stride[cur_lay];
                    cur_pw <= p_w[cur_lay];
                    cur_pgdw <= 9'sd0; cur_pgda <= 9'sd0;
                    if (!z_ready_q) begin
                        cur_pdz <= p_z[cur_lay];
                        st <= S_Z_INIT;
                    end else begin
                        st <= S_A_SCAN_INIT;
                    end
                end

                // ---------------------------------------------------------- top layer dZ from host window
                S_Z_INIT: begin
                    z_g_q <= 6'd0;
                    z_min_q <= 6'd63; z_max_q <= 6'd0; z_any_q <= 1'b0;
                    scale_cap_q <= 1'b0;
                    tc_mode_q <= TM_Z;
                    tc_pe_q <= p_z[cur_lay]; tc_up_q <= 1'b1; tc_tr_q <= 1'b0;
                    tc_int_q <= 1'b1; tc_both_q <= 1'b1;
                    tc_start_q <= 1'b1;
                    hz_img_q <= 4'd0; hz_col_q <= 4'd0;
                    // bias record writer for this layer
                    gr_base_q <= cur_recb_base; gr_goff_q <= 16'd26; gr_stride_q <= RAW'(32);
                    gr_nrec_q <= cur_ncb;
                    gr_start <= 1'b1;
                    st <= S_Z_TILE_START;
                end
                S_Z_TILE_START: st <= S_HZ_READ;
                S_HZ_READ: st <= S_HZ_CAP;
                S_HZ_CAP: begin
                    if (tc_int_ready) begin
                        if (hz_col_q == 4'd15) begin
                            hz_col_q <= 4'd0;
                            if (hz_img_q == 4'd15) begin
                                st <= S_Z_TILE_WAIT;
                            end else begin
                                hz_img_q <= hz_img_q + 4'd1;
                                st <= S_HZ_READ;
                            end
                        end else begin
                            hz_col_q <= hz_col_q + 4'd1;
                            st <= S_HZ_READ;
                        end
                    end
                end
                S_Z_TILE_WAIT: begin
                    if (tc_done) st <= S_Z_BIAS_SEND;
                end
                S_Z_BIAS_SEND: begin
                    if (gr_ready) begin
                        if (gr_ld_q == 4'd15) begin
                            gr_ld_q <= 4'd0;
                            st <= S_Z_BIAS_WAIT;
                        end else begin
                            gr_ld_q <= gr_ld_q + 4'd1;
                        end
                    end
                end
                S_Z_BIAS_WAIT: begin
                    if (gr_done) begin
                        z_ready_q <= 1'b1;
                        st <= S_A_SCAN_INIT;
                    end
                end

                // ---------------------------------------------------------- A scale scan (PA)
                S_A_SCAN_INIT: begin
                    scan_i_q <= 16'd0;
                    scan_cnt_q <= 16'(cur_ng << 4);
                    pa_exp_q <= 6'd0;
                    st <= S_A_SCAN_READ;
                end
                S_A_SCAN_READ: begin
                    st <= S_A_SCAN_CAP;
                end
                S_A_SCAN_CAP: begin
                    if (act_rd_word[71:66] > pa_exp_q) pa_exp_q <= act_rd_word[71:66];
                    if (scan_i_q + 16'd1 >= scan_cnt_q) begin
                        st <= S_A_PREP_INIT;
                    end else begin
                        scan_i_q <= scan_i_q + 16'd1;
                        st <= S_A_SCAN_READ;
                    end
                end

                // ---------------------------------------------------------- A tile prepass
                S_A_PREP_INIT: begin
                    cur_pa_q <= signed'(9'(pa_exp_q)) + 9'sd4;
                    a_purpose_q <= AP_PREP;
                    a_kb_q <= 6'd0;
                    a_img_q <= 6'd0;
                    a_row_base_q <= ACT_AW'(cur_base_a);
                    a_min_q <= 6'd63; a_max_q <= 6'd0; a_any_q <= 1'b0;
                    st <= S_A_PREP_START;
                end
                S_A_PREP_START: begin
                    tc_pe_q <= cur_pa_q; tc_up_q <= 1'b1; tc_tr_q <= 1'b1;
                    tc_int_q <= 1'b0; tc_both_q <= 1'b0;
                    tc_mode_q <= (a_purpose_q == AP_PREP) ? TM_APREP : TM_ADW;
                    tc_start_q <= 1'b1;
                    scale_cap_q <= 1'b0;
                    a_img_q <= 6'd0;
                    a_row_base_q <= ACT_AW'(cur_base_a);
                    a_rec_valid_q <= 1'b0;
                    st <= S_A_READ;
                end
                S_A_READ: st <= S_A_CAP;
                S_A_CAP: begin
                    a_rec_q <= act_rd_word;
                    a_rec_valid_q <= 1'b1;
                    st <= S_A_SEND;
                end
                S_A_SEND: begin
                    if (tc_in_ready) begin
                        a_rec_valid_q <= 1'b0;
                        if (a_img_q == 6'd15) begin
                            st <= S_A_TILE_WAIT;
                        end else begin
                            a_img_q <= a_img_q + 6'd1;
                            a_row_base_q <= a_row_base_q + ACT_AW'(cur_ng);
                            st <= S_A_READ;
                        end
                    end
                end
                S_A_TILE_WAIT: begin
                    if (tc_done) begin
                        if (a_purpose_q == AP_PREP) begin
                            if (a_kb_q + 6'd1 < cur_ng[5:0]) begin
                                a_kb_q <= a_kb_q + 6'd1;
                                st <= S_A_PREP_START;
                            end else begin
                                st <= S_ADW_INIT;
                            end
                        end else begin
                            // start the dW engine for current (b, kb)
                            tr_e_kb_q <= 8'd1;
                            tr_e_n_q <= 8'd16;
                            tr_e_m_q <= 8'd16;
                            tr_e_ac_q <= AW'(z_col_base_c) + (AW'(dw_b_q) << 4);
                            tr_e_wc_q <= '0;
                            tr_e_ac_blk_q <= '0; tr_e_ac_row_q <= '0;
                            tr_e_w_blk_q <= '0; tr_e_w_col_q <= '0;
                            tr_e_ac_grp_q <= '0; tr_e_w_grp_q <= '0;
                            tr_e_acc_q <= '0;
                            tr_e_p_q <= cur_pgdw;
                            eng_ret_q <= RET_DW;
                            st <= S_ENG_START;
                        end
                    end
                end

                // ---------------------------------------------------------- dW initialisation and loops
                S_ADW_INIT: begin
                    cur_pgdw <= pt_dw_c;
                    gr_base_q <= cur_recw_base; gr_goff_q <= 16'd20; gr_stride_q <= RAW'(32);
                    gr_nrec_q <= cur_nrecw;
                    gr_start <= 1'b1;
                    dw_b_q <= 6'd0; dw_kb_q <= 6'd0;
                    st <= S_GR_W_START;
                end
                S_GR_W_START: st <= S_DW_TILE_START;
                S_DW_TILE_START: begin
                    a_purpose_q <= AP_DW;
                    a_kb_q <= dw_kb_q;
                    st <= S_A_PREP_START;
                end

                // ---------------------------------------------------------- engine start/wait
                S_ENG_START: begin
                    eng_start_q <= 1'b1;
                    tr_busy_seen_q <= 1'b0;
                    st <= S_ENG_WAIT;
                end
                S_ENG_WAIT: begin
                    if (!tr_busy_seen_q && eng_busy) tr_busy_seen_q <= 1'b1;
                    if (eng_done && (tr_busy_seen_q || eng_busy)) begin
                        if (eng_ret_q == RET_DW) begin
                            dw_m_q <= 6'd0;
                            st <= S_DW_D_READ;
                        end else begin
                            st <= S_ROT_INIT;
                        end
                    end
                end

                // ---------------------------------------------------------- dW drain
                S_DW_D_READ: st <= S_DW_D_CAP;
                S_DW_D_CAP: st <= S_DW_D_SEND;
                S_DW_D_SEND: begin
                    if (gr_ready) begin
                        if (gr_ld_q == 4'd15) begin
                            gr_ld_q <= 4'd0;
                            if (dw_m_q == 6'd15) begin
                                st <= S_DW_NEXT;
                            end else begin
                                dw_m_q <= dw_m_q + 6'd1;
                                st <= S_DW_D_READ;
                            end
                        end else begin
                            gr_ld_q <= gr_ld_q + 4'd1;
                        end
                    end
                end
                S_DW_NEXT: begin
                    if (dw_kb_q + 6'd1 < cur_ng[5:0]) begin
                        dw_kb_q <= dw_kb_q + 6'd1;
                        st <= S_DW_TILE_START;
                    end else begin
                        dw_kb_q <= 6'd0;
                        if (dw_b_q + 6'd1 < cur_ncb[5:0]) begin
                            dw_b_q <= dw_b_q + 6'd1;
                            st <= S_DW_TILE_START;
                        end else begin
                            st <= S_DW_FIN;
                        end
                    end
                end
                S_DW_FIN: begin
                    if (gr_done) begin
                        if (cur_lay != 4'd0) begin
                            st <= S_WLOAD_INIT;
                        end else begin
                            tr_busy_q <= 1'b0;
                            tr_done_q <= 1'b1;
                            st <= S_DONE;
                        end
                    end
                end

                // ---------------------------------------------------------- W re-encode from DDR stream
                S_WLOAD_INIT: begin
                    tr_nrec_w_q <= 32'(cur_nrecw);
                    wload_tiles_q   <= 32'(cur_nrecw >> 4);
                    wload_kb_q      <= 8'(cur_ng);
                    wload_base_q    <= cur_wbase;
                    wload_pbeats_q  <= 32'(cur_nrecw >> 4) * 32'd6;
                    wload_beats_q   <= 32'(cur_nrecw >> 4) * 32'd18;
                    wload_poff_q    <= (32'(cur_wvtiles) << 5) + (32'(cur_wvtiles) << 4);
                    w_min_q <= 6'd63; w_max_q <= 6'd0; w_any_q <= 1'b0;
                    w_tile_q <= 6'd0; w_rec_cnt_q <= 6'd0;
                    scale_cap_q <= 1'b0;
                    st <= S_WLOAD_START;
                end
                S_WLOAD_START: begin
                    tr_wload_start_q <= 1'b1;
                    tc_mode_q <= TM_WLOAD;
                    tc_pe_q <= cur_pw; tc_up_q <= 1'b1; tc_tr_q <= 1'b1;
                    tc_int_q <= 1'b0; tc_both_q <= 1'b0;
                    tc_start_q <= 1'b1;
                    scale_cap_q <= 1'b0;
                    w_rec_cnt_q <= 6'd0;
                    st <= S_WLOAD_RUN;
                end
                S_WLOAD_RUN: begin
                    if (tc_in_valid && tc_in_ready && tc_in_sel_w) begin
                        if (w_rec_cnt_q == 6'd15) begin
                            w_rec_cnt_q <= 6'd0;
                            st <= S_WLOAD_TILE_DONE;
                        end else begin
                            w_rec_cnt_q <= w_rec_cnt_q + 6'd1;
                        end
                    end
                end
                S_WLOAD_TILE_DONE: begin
                    if (tc_done) begin
                        if (int'(w_tile_q) + 1 >= int'(cur_nrecw >> 4)) begin
                            st <= S_WLOAD_DONE;
                        end else begin
                            w_tile_q <= w_tile_q + 6'd1;
                            tc_mode_q <= TM_WLOAD;
                            tc_pe_q <= cur_pw; tc_up_q <= 1'b1; tc_tr_q <= 1'b1;
                            tc_int_q <= 1'b0; tc_both_q <= 1'b0;
                            tc_start_q <= 1'b1;
                            scale_cap_q <= 1'b0;
                            w_rec_cnt_q <= 6'd0;
                            st <= S_WLOAD_RUN;
                        end
                    end
                end
                S_WLOAD_DONE: begin
                    cur_pgda <= pt_da_c;
                    pdz_next_q <= tr_rot_q[cur_lay] ? (pt_da_c - 9'sd2) : pt_da_c;
                    // next layer's bias record writer (bias already written, run in parallel with dA)
                    gr_base_q <= RAW'(rec_stride[cur_lay - 4'd1]);
                    gr_goff_q <= 16'd26; gr_stride_q <= RAW'(32);
                    gr_nrec_q <= cur_ng;
                    gr_start <= 1'b1;
                    nz_min_q <= 6'd63; nz_max_q <= 6'd0; nz_any_q <= 1'b0;
                    rot_g_q <= 6'd0;
                    st <= S_DA_LOAD_INIT;
                end

                // ---------------------------------------------------------- dA: load one feature block's W records
                S_DA_LOAD_INIT: begin
                    da_b_q <= 6'd0;
                    da_j_q <= 6'd0;
                    da_tile_idx_q <= ACT_AW'(rot_g_q);
                    st <= S_DA_WL_READ;
                end
                S_DA_WL_READ: st <= S_DA_WL_CAP;
                S_DA_WL_CAP: begin
                    if (da_j_q == 6'd15) begin
                        da_j_q <= 6'd0;
                        if (da_b_q + 6'd1 < cur_ncb[5:0]) begin
                            da_b_q <= da_b_q + 6'd1;
                            da_tile_idx_q <= da_tile_idx_q + ACT_AW'(cur_ng);
                            st <= S_DA_WL_READ;
                        end else begin
                            st <= S_DA_ENG_SETUP;
                        end
                    end else begin
                        da_j_q <= da_j_q + 6'd1;
                        st <= S_DA_WL_READ;
                    end
                end
                S_DA_ENG_SETUP: begin
                    tr_e_kb_q <= 8'(cur_ncb);
                    tr_e_n_q <= 8'd16;
                    tr_e_m_q <= 8'd16;
                    tr_e_ac_q <= AW'(z_row_base_c);
                    tr_e_wc_q <= '0;
                    tr_e_ac_blk_q <= AW'(16); tr_e_ac_row_q <= '0;
                    tr_e_w_blk_q <= '0; tr_e_w_col_q <= '0;
                    tr_e_ac_grp_q <= '0; tr_e_w_grp_q <= '0;
                    tr_e_acc_q <= '0;
                    tr_e_p_q <= cur_pgda;
                    eng_ret_q <= RET_DA;
                    st <= S_ENG_START;
                end

                // ---------------------------------------------------------- rotation + next-layer dZ tile
                S_ROT_INIT: begin
                    tc_mode_q <= TM_ROT;
                    tc_pe_q <= pdz_next_q; tc_up_q <= 1'b1; tc_tr_q <= 1'b0;
                    tc_int_q <= 1'b1; tc_both_q <= 1'b1;
                    tc_start_q <= 1'b1;
                    scale_cap_q <= 1'b0;
                    rot_img_q <= 6'd0;
                    rot_mask_base_q <= ACT_AW'(cur_base_a) + ACT_AW'(rot_g_q);
                    st <= S_ROT_READ;
                end
                S_ROT_READ: begin
                    sum_i_q <= 4'd0;
                    had_ld_q <= 4'd0;
                    st <= tr_rot_q[cur_lay] ? S_ROT_LOAD : S_ROT_SUM;
                end
                S_ROT_LOAD: begin
                    if (had_ld_q == 4'd15) st <= S_ROT_LAUNCH;
                    else                   had_ld_q <= had_ld_q + 4'd1;
                end
                S_ROT_LAUNCH: begin
                    st <= S_ROT_HAD;
                end
                S_ROT_HAD: begin
                    if (had_valid_o) st <= S_ROT_SUM;
                end
                S_ROT_SUM: begin
                    if (tc_int_ready) begin
                        if (sum_i_q == 4'd15) begin
                            if (rot_img_q == 6'd15) begin
                                st <= S_ROT_TILE_WAIT;
                            end else begin
                                rot_img_q <= rot_img_q + 6'd1;
                                rot_mask_base_q <= rot_mask_base_q + ACT_AW'(cur_ng);
                                st <= S_ROT_READ;
                            end
                        end else begin
                            sum_i_q <= sum_i_q + 4'd1;
                        end
                    end
                end
                S_ROT_TILE_WAIT: begin
                    if (tc_done) st <= S_ROT_BIAS_SEND;
                end
                S_ROT_BIAS_SEND: begin
                    if (gr_ready) begin
                        if (gr_ld_q == 4'd15) begin
                            gr_ld_q <= 4'd0;
                            st <= S_ROT_NEXT;
                        end else begin
                            gr_ld_q <= gr_ld_q + 4'd1;
                        end
                    end
                end
                S_ROT_NEXT: begin
                    if (rot_g_q + 6'd1 < cur_ng[5:0]) begin
                        rot_g_q <= rot_g_q + 6'd1;
                        st <= S_DA_LOAD_INIT;
                    end else begin
                        st <= S_ROT_FIN;
                    end
                end
                S_ROT_FIN: begin
                    if (gr_done) begin
                        cur_lay <= cur_lay - 4'd1;
                        cur_pdz <= pdz_next_q;
                        z_min_q <= nz_min_q; z_max_q <= nz_max_q; z_any_q <= nz_any_q;
                        z_bank_q <= ~z_bank_q;
                        st <= S_L_INIT;
                    end
                end

                S_DONE: begin
                    tr_done_q <= 1'b1;
                    tr_busy_q <= 1'b0;
                    if (!tr_start) begin
                        tr_done_q <= 1'b0;
                        st <= S_IDLE;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
