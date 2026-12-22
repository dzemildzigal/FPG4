`timescale 1ns/1ps
// engine_top: THE machine. ONE engine, the forward pass as its heart, and the training mechanisms attached to the same
// engine instance. It serves BOTH paths on that one instance:
//
//   the streaming inference path: AXI-Lite registers (`axil_regs`, addresses below 0x100), AXI-Stream in for the store,
//       AXI-Stream out for the answers, the descriptor table and the encoder feedback loop. The front end is
//       `fwd_shell` (`u_engine`) driving the engine's forward pass (`st_mode = 0`, 1-D blocks of sixteen).
//   the training path: the host window at address bit 8 (`tr_regs` + records), `train_top`'s step sequencer and the
//       optimizer walks. It uses the SAME `stage_seq` and the SAME `engine_core` inside it, with the 16x16 tiled
//       blocking (`st_mode = 1`).
//
// ONE HEART. `stage_seq` inside `train_top` owns one `engine_core` (one `forward_seq`, one `lane_array`, one
// `acc_store`) and one tile store (`tile_bank16`). `fwd_shell` owns no arithmetic, no walker and no memory of the
// engine's datapath: it writes blocks into the one store through its flat block port and reads answers through the
// engine's accumulator read port.
//
// THE RECORDS GO TO DDR (ADR-049) through a write-only AXI4 master (`m_axi_rec`, the PS HP2 port in the block design):
// the host writes the DDR byte address of record word 0 to REC_BASE, and word n lands at that address plus n*8.

module engine_top_s2
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned NLW    = 1,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned AW     = 12,        // the block address width, 4096 blocks of sixteen
    parameter int unsigned LANES  = 64,
    // 0 selects the synthesis default for the lane count: the accumulator holds G_MAX=16 images of the model's
    // 64 outputs, or the largest training gradient tensor, in words per lane (1024/LANES).
    parameter int unsigned ACC_DEPTH = 0
)(
    input  logic        clk,
    input  logic        clr,

    // ---- the host's one window, nine bits: bit 8 selects the training window, below is the inference register file
    input  logic [11:0] s_axil_awaddr,
    input  logic [2:0]  s_axil_awprot,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [11:0] s_axil_araddr,
    input  logic [2:0]  s_axil_arprot,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready,

    // ---- the stream in: sixteen payload codes and one scale byte per block, packed in eight byte beats
    input  logic [63:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,
    input  logic [7:0]  s_axis_tkeep,
    output logic [31:0] axis_beats,
    output logic        axis_last_seen,

    // ---- the stream out: the last layer's answers, two 32 bit words per beat, `tlast` on the last word of the batch
    output logic [63:0] m_axis_result_tdata,
    output logic        m_axis_result_tvalid,
    input  logic        m_axis_result_tready,
    output logic        m_axis_result_tlast,

    // ---- the record master: AXI4 write-only to DDR (records at REC_BASE + word*8, ADR-049), the PS HP2 port
    output logic [31:0] m_axi_rec_awaddr,
    output logic [7:0]  m_axi_rec_awlen,
    output logic [2:0]  m_axi_rec_awsize,
    output logic [1:0]  m_axi_rec_awburst,
    output logic        m_axi_rec_awlock,
    output logic [3:0]  m_axi_rec_awcache,
    output logic [2:0]  m_axi_rec_awprot,
    output logic [3:0]  m_axi_rec_awqos,
    output logic [3:0]  m_axi_rec_awregion,
    output logic        m_axi_rec_awvalid,
    input  logic        m_axi_rec_awready,
    output logic [63:0] m_axi_rec_wdata,
    output logic [7:0]  m_axi_rec_wstrb,
    output logic        m_axi_rec_wlast,
    output logic        m_axi_rec_wvalid,
    input  logic        m_axi_rec_wready,
    input  logic [1:0]  m_axi_rec_bresp,
    input  logic        m_axi_rec_bvalid,
    output logic        m_axi_rec_bready,

    // ---- the second record write master: AXI4 write-only to DDR, the second 64-bit HP write port
    output logic [31:0] m_axi_rec2_awaddr,
    output logic [7:0]  m_axi_rec2_awlen,
    output logic [2:0]  m_axi_rec2_awsize,
    output logic [1:0]  m_axi_rec2_awburst,
    output logic        m_axi_rec2_awlock,
    output logic [3:0]  m_axi_rec2_awcache,
    output logic [2:0]  m_axi_rec2_awprot,
    output logic [3:0]  m_axi_rec2_awqos,
    output logic [3:0]  m_axi_rec2_awregion,
    output logic        m_axi_rec2_awvalid,
    input  logic        m_axi_rec2_awready,
    output logic [63:0] m_axi_rec2_wdata,
    output logic [7:0]  m_axi_rec2_wstrb,
    output logic        m_axi_rec2_wlast,
    output logic        m_axi_rec2_wvalid,
    input  logic        m_axi_rec2_wready,
    input  logic [1:0]  m_axi_rec2_bresp,
    input  logic        m_axi_rec2_bvalid,
    output logic        m_axi_rec2_bready,

    // ---- the weight read master: AXI4 read from DDR (docs/rtl-plan.md 5.191.5)
    output logic [31:0] m_axi_w_araddr,
    output logic [7:0]  m_axi_w_arlen,
    output logic [2:0]  m_axi_w_arsize,
    output logic [1:0]  m_axi_w_arburst,
    output logic        m_axi_w_arlock,
    output logic [3:0]  m_axi_w_arcache,
    output logic [2:0]  m_axi_w_arprot,
    output logic [3:0]  m_axi_w_arqos,
    output logic [3:0]  m_axi_w_arregion,
    output logic        m_axi_w_arvalid,
    input  logic        m_axi_w_arready,
    input  logic [63:0] m_axi_w_rdata,
    input  logic [1:0]  m_axi_w_rresp,
    input  logic        m_axi_w_rlast,
    input  logic        m_axi_w_rvalid,
    output logic        m_axi_w_rready,
    // ---- weight read masters 1 and 2: the other two 64-bit HP read ports of the 3-port parallel stream
    output logic [31:0] m_axi_w1_araddr,
    output logic [7:0]  m_axi_w1_arlen,
    output logic [2:0]  m_axi_w1_arsize,
    output logic [1:0]  m_axi_w1_arburst,
    output logic        m_axi_w1_arlock,
    output logic [3:0]  m_axi_w1_arcache,
    output logic [2:0]  m_axi_w1_arprot,
    output logic [3:0]  m_axi_w1_arqos,
    output logic [3:0]  m_axi_w1_arregion,
    output logic        m_axi_w1_arvalid,
    input  logic        m_axi_w1_arready,
    input  logic [63:0] m_axi_w1_rdata,
    input  logic [1:0]  m_axi_w1_rresp,
    input  logic        m_axi_w1_rlast,
    input  logic        m_axi_w1_rvalid,
    output logic        m_axi_w1_rready,
    output logic [31:0] m_axi_w2_araddr,
    output logic [7:0]  m_axi_w2_arlen,
    output logic [2:0]  m_axi_w2_arsize,
    output logic [1:0]  m_axi_w2_arburst,
    output logic        m_axi_w2_arlock,
    output logic [3:0]  m_axi_w2_arcache,
    output logic [2:0]  m_axi_w2_arprot,
    output logic [3:0]  m_axi_w2_arqos,
    output logic [3:0]  m_axi_w2_arregion,
    output logic        m_axi_w2_arvalid,
    input  logic        m_axi_w2_arready,
    input  logic [63:0] m_axi_w2_rdata,
    input  logic [1:0]  m_axi_w2_rresp,
    input  logic        m_axi_w2_rlast,
    input  logic        m_axi_w2_rvalid,
    output logic        m_axi_w2_rready
    // THE TRAINING WINDOW IS REACHED THROUGH THE SAME AXI-LITE PORT (addresses 0x100 and above). Its map is
    // described at the training window section below.
);

    localparam int unsigned ACC_DEPTH_L = (ACC_DEPTH != 0) ? ACC_DEPTH :
        ((LANES <= 4) ? 2048 : (16 * ((64 + LANES - 1) / LANES)));
    localparam int unsigned ACC_RGN_L   = (LANES <= 64) ? (64 / LANES) : 1;
    localparam int unsigned BIAS_DEPTH_L = (LANES <= 64) ? (1024 / LANES) : 16;

    // ============================================================================================================================
    // THE STREAMING FRONT END AROUND `fwd_shell` (the old fwd_top body), ON THE SAME ONE ENGINE
    // ============================================================================================================================
    logic [7:0] d_kb, d_n, d_m;
    logic [AW-1:0] d_ac_base, d_wc_base;
    logic signed [8:0] d_p_exp;
    logic start, eng_clr;
    logic busy, done, acc_we_seen;
    logic [7:0] fires;
    logic [2:0] phase;

    logic        st_we;
    logic [AW-1:0] st_addr;
    logic [31:0] st_data;

    logic        o_req;
    logic [AW-1:0] o_addr;
    logic        ro_req, ro_busy, ro_go;
    logic [AW-1:0] ro_addr;
    logic [AW-1:0] ro_addr_in;
    logic [31:0] ro_sent;
    logic        eng_req;
    logic [AW-1:0] eng_addr;
    logic signed [ACC_W-1:0] o_data[LANES];
    logic signed [ACC_W:0]   o_sum[LANES];
    logic                    o_relu;
    logic signed [ACC_W:0]   out_sum_eff[LANES];
    logic [1:0]              out_block;
    logic                    out_relu_eff;
    generate
        if (LANES == 64) begin : g_out_raw
            always_comb for (int k = 0; k < LANES; k++) out_sum_eff[k] = o_sum[k];
            assign out_relu_eff = o_relu;
        end else begin : g_out_act
            always_comb for (int k = 0; k < LANES; k++) out_sum_eff[k] = {o_data[k][ACC_W-1], o_data[k]};
            assign out_relu_eff = 1'b0;
        end
    endgenerate

    logic        s_ready;
    logic [31:0] words_loaded;
    logic [31:0] st_pulses;
    assign st_pulses = 32'd0;
    logic [31:0] acc_bytes;

    logic [31:0] tick_top;

    logic [7:0] start_pulses, clr_pulses;
    always_ff @(posedge clk) begin
        if (start)   start_pulses <= start_pulses + 8'd1;
        if (eng_clr) clr_pulses   <= clr_pulses + 8'd1;
    end

    logic [71:0]             dbg_word;
    logic signed [ACC_W-1:0] raw_acc;
    logic [31:0]             fires32;
    logic [31:0]             acc_stats;
    logic [31:0]             busy_cycles;
    logic [31:0]             wr_pulses;
    logic [31:0]             first_fire;
    logic [31:0]             bridge_bytes;
    logic [31:0]             tick_eng;
    assign tick_top = tick_eng;
    logic [AW-1:0]           dbg_addr;
    logic                    dbg_req;
    logic        o_valid;
    logic [AW-1:0] o_addr_out;

    logic                    bw_en;
    logic [AW-1:0]           bw_addr;
    logic signed [ACC_W-1:0] bw_data[LANES];
    logic                    bw_lane_we;
    logic [AW-1:0]           bw_lane_addr;
    logic [6:0]              bw_lane_idx;
    logic signed [ACC_W-1:0] bw_lane_data;

    logic [AW-1:0] win_base, win_blk;
    logic [15:0]   img_n;
    logic [AW-1:0] ac_base_dbg;
    logic [AW-1:0] acc_words;
    logic [31:0]   wait_cycles;
    logic [31:0]   idle_cycles;
    logic [31:0]   noreq_cycles;
    logic [31:0]   tick32, last_run_at, done_at;
    logic          run_done;
    logic [15:0]   win_bcnt;
    logic [4:0]    win_n, win_credits, win_w;
    logic          relu_en;
    logic          enc_en, enc_up;

    logic          model_en;
    logic          desc_we;
    logic [3:0]    desc_layer;
    logic [1:0]    desc_word;
    logic [31:0]   desc_data;
    desc_t         desc_q;
    logic [3:0]    mlayer;
    logic [7:0]    layer_stall;
    logic          img_done;
    logic          batch_done;
    logic [AW-1:0] e_acc_base;
    logic          e_acc_over;

    logic [7:0]       e_kb, e_n, e_m;
    logic [AW-1:0]    e_ac, e_wc, e_enc_base, e_bias_base, e_acc_words;
    logic signed [8:0] e_p_exp;
    logic             e_relu, e_enc, e_up, e_last;
    logic             e_wstream;

    logic          ro_start;
    logic [31:0]   ro_clocks_busy;
    logic          ro_tlast;
    logic          batch_last_img;
    logic [1:0]    ro_flush;
    logic          quiet_w;
    logic          out_mvalid;
    logic [63:0]   out_mdata_w;
    logic          out_mlast_w;
    logic          out_ok;
    logic [AW-1:0] enc_base;
    logic [31:0]   enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
    logic          enc_hold;
    logic [31:0]   ro_stalls;
    logic          enc_pend_w;
    logic [AW-1:0] eng_words, eng_base;
    logic          eng_last;
    logic [AW-1:0] enc_base_run;

    // autonomous controller signals (declared here because the forward muxes below use them)
    logic          auto_active, auto_fwd_start, auto_fwd_clr, auto_train_start;
    logic          auto_aux_active, auto_aux_we;
    logic [11:0]   auto_aux_waddr, auto_aux_raddr;
    logic [31:0]   auto_aux_wdata, auto_rdata;
    logic          auto_rd_sel;
    logic          auto_wn_en;
    logic [3:0]    auto_wn_img;
    logic [5:0]    auto_wn_pos;
    logic signed [39:0] auto_wn_val;
    logic          model_en_eff;
    assign model_en_eff = auto_active ? 1'b1 : model_en;

    // THE SHELL <-> THE ONE ENGINE
    logic                     sh_start, sh_rd_en, sh_busy, sh_done, sh_walk_busy;
    logic [7:0]               sh_kb, sh_n, sh_m;
    logic                     sh_wstream;
    logic [AW-1:0]            sh_ac_base, sh_wc_base;
    logic [14:0]              sh_acc_base, sh_rd_addr;
    logic signed [8:0]        sh_p_exp;
    logic signed [ACC_W-1:0]  sh_rd_data[LANES];
    logic                     sh_st_we;
    logic [14:0]              sh_st_addr;
    payload_t                 sh_st_block[16];
    scale_t                   sh_st_scale;
    logic [15:0]              sh_st_msk;
    logic                     tap_lane_valid, tap_lane_last, tap_acc_we;
    logic [14:0]              tap_acc_addr;
    logic signed [ACC_W-1:0]  tap_acc0;
    logic [31:0]              tap_first_fire;
    logic [7:0]               tap_fires;
    logic [2:0]               tap_phase;

    // THE SHARED ENCODER AND MAXIMUM UNIT: the streaming shell's side (sh_*) and the training stage's side
    // (tenc_*/tmax_*). `enc_share` below is the one instance of both blocks for the whole chip.
    logic signed [8:0]        sh_enc_p_exp;
    logic                     sh_enc_start, sh_enc_up, sh_enc_amax_ok;
    logic signed [ACC_W-1:0]  sh_enc_v[BLOCK];
    logic                     sh_enc_vs[BLOCK];
    logic signed [ACC_W-1:0]  sh_enc_amax, sh_amax_mag;
    logic signed [ACC_W-1:0]  max_mag_now[4];
    logic                     sh_enc_amax_take, sh_enc_clip, sh_enc_done;
    payload_t                 sh_enc_p[BLOCK];
    scale_t                   sh_enc_scale;
    logic                     sh_max_start, sh_max_valid, sh_max_last, sh_max_clr, sh_amax_done;
    logic signed [ACC_W-1:0]  sh_max_v[4];
    logic                     x_enc_done_w, x_enc_clip_w;
    payload_t                 x_enc_p_w[BLOCK];
    scale_t                   x_enc_scale_w;
    logic                     wload_start;
    logic                     wm_done, wm_tuple;
    logic                     wl_load_active;
    logic [31:0]              wl_cycles_q, wl_tuples_q;
    assign wl_cycles_q = 32'd0;
    assign wl_tuples_q = 32'd0;
    logic [31:0]              wload_tiles;
    logic [7:0]               wload_kb;
    logic [31:0]              wload_base;
    logic [31:0]              wload_beats;
    logic [31:0]              wload_pbeats, wload_poff;
    logic                     wl_beat_valid, wl_beat_ready;
    logic [63:0]              wl_beat_data;
    logic                     wl3_beat_valid, wl3_beat_ready;
    logic [63:0]              wl3_beat_data[3];
    logic                     wm_in_valid[3];
    logic                     wm_in_ready[3];
    logic [63:0]              wm_in_data[3];
    logic                     wm_out_valid, wm_out_ready;
    logic [63:0]              wm_out_data[3];
    logic [31:0]              wl_super_loaded;

    logic signed [8:0]        tenc_p_exp;
    logic                     tenc_start, tenc_up, tenc_amax_ok;
    logic signed [ACC_W-1:0]  tenc_v[BLOCK];
    logic                     tenc_vs[BLOCK];
    logic signed [ACC_W-1:0]  tenc_amax, tmax_mag;
    payload_t                 tenc_p[BLOCK];
    scale_t                   tenc_scale;
    logic                     tenc_clip, tenc_done;
    logic                     tmax_start, tmax_valid, tmax_last, tmax_done;
    logic signed [ACC_W-1:0]  tmax_v[4];

    // the handshake wires of the inference window
    logic        f_awready, f_wready, f_bvalid, f_arready, f_rvalid;
    logic [1:0]  f_bresp, f_rresp;
    logic [31:0] f_rdata;

    // ------------------------------------------------------------------ THE AXI-LITE FRONT END
    // ONE PORT, TWO WINDOWS: addresses 0x000..0x0FC are the inference register file (`axil_regs`), addresses 0x100 and
    // above are the training window. The front end owns the bus protocol so BOTH windows can be ordinary slaves:
    //   AW and W are captured independently (the processing system may send them in either order) and the write is
    //   delivered to the window its address names; B is held until the master takes it.
    //   AR is selected by its own address page (the address travels with the request); the response is selected by the
    //   page the accepted address had, and R is held until the master takes it.
    logic        aw_held, w_held, bvalid_q;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;
    logic        aw_is_tw;
    assign aw_is_tw = |aw_addr_q[11:8];
    logic        f_awvalid, f_wvalid, f_arvalid, wr_fire, tw_we;
    assign f_awvalid = aw_held && w_held && !aw_is_tw;
    assign f_wvalid  = aw_held && w_held && !aw_is_tw;
    assign wr_fire   = aw_held && w_held && (aw_is_tw ? 1'b1 : (f_awready && f_wready));
    assign tw_we     = wr_fire && aw_is_tw;
    assign s_axil_awready = !aw_held && !bvalid_q;
    assign s_axil_wready  = !w_held  && !bvalid_q;
    assign s_axil_bvalid  = bvalid_q;
    assign s_axil_bresp   = 2'b00;
    always_ff @(posedge clk) begin
        if (clr) begin
            aw_held <= 1'b0; w_held <= 1'b0; aw_addr_q <= 12'd0; w_data_q <= 32'd0; w_strb_q <= 4'd0;
            bvalid_q <= 1'b0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin aw_held <= 1'b1; aw_addr_q <= s_axil_awaddr; end
            if (s_axil_wvalid && s_axil_wready)   begin w_held  <= 1'b1; w_data_q  <= s_axil_wdata; w_strb_q <= s_axil_wstrb; end
            if (wr_fire) begin
                aw_held <= 1'b0; w_held <= 1'b0; bvalid_q <= 1'b1;
            end else if (bvalid_q && s_axil_bready) begin
                bvalid_q <= 1'b0;
            end
        end
    end

    logic [11:0] ar_addr_q;
    logic        rd_tw_q, tr_rvalid_q, ar_is_tw;
    logic [31:0] tw_rdata;
    assign ar_is_tw  = |s_axil_araddr[11:8];
    assign f_arvalid = s_axil_arvalid && !ar_is_tw;
    assign s_axil_arready = !tr_rvalid_q && (ar_is_tw ? 1'b1 : f_arready);
    assign s_axil_rvalid  = rd_tw_q ? tr_rvalid_q : f_rvalid;
    assign s_axil_rdata   = rd_tw_q ? tw_rdata : f_rdata;
    assign s_axil_rresp   = rd_tw_q ? 2'b00 : f_rresp;
    always_ff @(posedge clk) begin
        if (clr) begin
            ar_addr_q <= 12'd0; rd_tw_q <= 1'b0; tr_rvalid_q <= 1'b0;
        end else begin
            if (s_axil_arvalid && s_axil_arready) begin
                ar_addr_q <= s_axil_araddr;
                rd_tw_q   <= ar_is_tw;
                if (ar_is_tw) tr_rvalid_q <= 1'b1;
            end else if (tr_rvalid_q && s_axil_rready) begin
                tr_rvalid_q <= 1'b0;
            end
        end
    end

    axil_regs #(.AW(AW), .LANES(LANES)) u_regs (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(aw_addr_q[7:0]), .s_axil_awprot(s_axil_awprot),
        .s_axil_awvalid(f_awvalid), .s_axil_awready(f_awready),
        .s_axil_wdata(w_data_q), .s_axil_wstrb(w_strb_q),
        .s_axil_wvalid(f_wvalid), .s_axil_wready(f_wready),
        .s_axil_bresp(f_bresp), .s_axil_bvalid(f_bvalid), .s_axil_bready(1'b1),
        .s_axil_araddr(s_axil_araddr[7:0]), .s_axil_arprot(s_axil_arprot),
        .s_axil_arvalid(f_arvalid), .s_axil_arready(f_arready),
        .s_axil_rdata(f_rdata), .s_axil_rresp(f_rresp), .s_axil_rvalid(f_rvalid),
        .s_axil_rready(s_axil_rready && !rd_tw_q),
        .d_kb(d_kb), .d_n(d_n), .d_m(d_m), .d_ac_base(d_ac_base), .d_wc_base(d_wc_base), .d_p_exp(d_p_exp),
        .model_en(model_en), .desc_we(desc_we), .desc_layer(desc_layer), .desc_word(desc_word),
        .desc_data(desc_data), .mlayer(mlayer),
        .start(start), .relu_en(relu_en), .enc_en(enc_en), .enc_up(enc_up), .enc_base(enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .ro_stalls(ro_stalls), .enc_pend_w(enc_pend_w),
        .acc_over(e_acc_over), .ro_clocks_busy(ro_clocks_busy),
        .eng_clr(eng_clr), .busy(busy), .done(done), .acc_we_seen(acc_we_seen), .fires(fires), .phase(phase),
        .st_we(st_we), .st_addr(st_addr), .st_data(st_data),
        .o_req(o_req), .o_addr(o_addr), .o_data(o_data), .o_valid(o_valid), .words_loaded(words_loaded),
        .st_pulses(st_pulses), .acc_bytes(acc_bytes),
        .dbg_word(dbg_word), .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles),
        .dbg_addr(dbg_addr), .dbg_req(dbg_req),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng),
        .tick_top(tick_top), .start_pulses(start_pulses), .clr_pulses(clr_pulses),
        .wl_cycles(wl_cycles_q), .wl_tuples(wl_tuples_q),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .bw_lane_we(bw_lane_we), .bw_lane_addr(bw_lane_addr), .bw_lane_idx(bw_lane_idx), .bw_lane_data(bw_lane_data),
        .wait_cycles(wait_cycles),
        .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_credits(win_credits), .win_w(win_w),
        .win_bcnt(win_bcnt), .img_n(img_n), .acc_words(acc_words),
        .ro_go(ro_go), .ro_busy(ro_busy), .ro_sent(ro_sent));

    // ------------------------------------------------------------------ the descriptor and the run values
    // THE NEXT LAYER'S POINT IS READ BESIDE THE CURRENT ENTRY, for the requantisation the encoder applies. When the
    // current entry is the last one there is no next layer, and the encoder is off for it anyway; reading the entry
    // itself keeps a written value on the port and no X.
    logic signed [8:0] desc_p_next;
    logic signed [8:0] e_p_next;
    desc_ram #(.ENTRIES(DESC_ENTRIES)) u_desc (
        .clk(clk), .we(desc_we), .wr_layer(desc_layer), .wr_word(desc_word), .wr_data(desc_data),
        .rd_layer(mlayer), .q(desc_q),
        .rd_layer_n(desc_q.last ? mlayer : (mlayer + 4'd1)), .p_next(desc_p_next));
    // ONE LAYER MODE HAS NO NEXT LAYER, so the encoder encodes at this layer's own point and the shift is zero.
    assign e_p_next = model_en_eff ? desc_p_next : e_p_exp;

    run_sel #(.AW(AW)) u_sel (
        .model_en(model_en_eff), .desc(desc_q),
        .r_kb(d_kb), .r_n(d_n), .r_m(d_m), .r_ac(d_ac_base), .r_wc(d_wc_base), .r_acc_words(acc_words),
        .r_p_exp(d_p_exp), .r_relu(relu_en), .r_enc(enc_en), .r_up(enc_up),
        .e_kb(e_kb), .e_n(e_n), .e_m(e_m), .e_ac(e_ac), .e_wc(e_wc), .e_bias(e_bias_base),
        .e_acc_words(e_acc_words), .e_p_exp(e_p_exp), .e_relu(e_relu), .e_enc(e_enc), .e_up(e_up), .e_last(e_last),
        .e_wstream(e_wstream));

    assign e_enc_base = model_en_eff ? desc_q.enc_base : enc_base;

    assign eng_base = e_acc_base;

    assign ro_start  = model_en_eff ? run_done : ro_go;
    assign ro_tlast  = model_en_eff ? (e_last && batch_last_img) : 1'b1;

    always_ff @(posedge clk) begin
        if (clr)                 ro_flush <= 2'd0;
        else if (ro_start)       ro_flush <= 2'd1;
        else if (ro_flush == 2'd1) ro_flush <= 2'd2;
        else if (ro_flush == 2'd2 && !ro_busy) ro_flush <= 2'd0;
    end

    assign quiet_w = (ro_flush == 2'd0) && !enc_pend_w && !enc_hold && !run_done;
    assign axis_beats = 32'd0;
    assign out_ok  = !model_en_eff || e_last;

    // ------------------------------------------------------------------ the stream in and the block assembler
    logic        gb_valid, gb_ready;
    payload_t    gb_block[BLOCK];
    logic [BLOCK-1:0] gb_msk;
    scale_t      gb_scale;

    axis_block_asm #(.BEAT(8)) u_gearbox (
        .clk(clk), .clr(clr),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
        .blk_valid(gb_valid), .blk_payload(gb_block), .blk_msk(gb_msk), .blk_scale(gb_scale), .blk_ready(gb_ready),
        .beats(), .last_seen(axis_last_seen));

    logic s_valid;
    assign s_valid  = gb_valid;
    assign gb_ready = s_ready;

    always_ff @(posedge clk) begin
        if (eng_clr) begin
            acc_bytes <= '0;
        end else begin
            if (s_valid && s_ready) acc_bytes <= acc_bytes + 32'd17;
        end
    end

    assign eng_req  = ro_busy ? ro_req : o_req;
    assign eng_addr = ro_busy ? ro_addr : o_addr;

    logic                    sh_ser_valid;
    logic [7:0]              sh_ser_idx;
    logic signed [ACC_W-1:0] sh_ser_data[4];
    // Register the stream start and its descriptor fields once. The descriptor RAM read is
    // combinational and the counter update logic behind it was the worst timing path.
    logic                    ro_start_q;
    logic [15:0]             ro_img_n_q;
    logic [AW-1:0]           ro_acc_words_q;
    logic [AW-1:0]           ro_base_q;
    logic                    ro_tlast_q;
    always_ff @(posedge clk) begin
        if (clr) ro_start_q <= 1'b0;
        else     ro_start_q <= ro_start;
        ro_img_n_q     <= model_en_eff ? (e_wstream ? img_n : 16'd1) : img_n;
        ro_acc_words_q <= e_acc_words;
        ro_base_q      <= model_en_eff ? eng_base : {AW{1'b0}};
        ro_tlast_q     <= ro_tlast;
    end
    generate
        if (LANES == 64) begin : g_out_wide
            // The 64-lane path delivers one 16-value block per clock from out_path64. The wide
            // output packer consumes that stream at line rate and sends 512-bit beats internally;
            // the serializer presents the same 64-bit lane order on the result port.
            logic signed [ACC_W:0] wide_sum[BLOCK];
            always_comb for (int k = 0; k < BLOCK; k++) wide_sum[k] = out_sum_eff[k];
            out_stream_wide #(.AW(AW), .LANES(LANES), .BLOCK(BLOCK)) u_out (
                .clk(clk), .clr(clr),
                .start(ro_start_q), .img_n(ro_img_n_q), .acc_words(ro_acc_words_q), .ends_packet(ro_tlast_q),
                .base(ro_base_q),
                .stall(enc_hold), .stalls(ro_stalls),
                .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid),
                .o_blk(out_block), .o_sum(wide_sum), .o_relu(out_relu_eff),
                .m_valid(out_mvalid), .m_data(out_mdata_w), .m_last(out_mlast_w),
                .m_ready(auto_active ? 1'b1 : m_axis_result_tready),
                .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));
        end else begin : g_out_narrow
            out_stream #(.AW(AW), .LANES(LANES)) u_out (
                .clk(clk), .clr(clr),
                .start(ro_start_q), .img_n(ro_img_n_q), .acc_words(ro_acc_words_q), .ends_packet(ro_tlast_q),
                .base(ro_base_q),
                .stall(enc_hold), .stalls(ro_stalls),
                .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid),
                .o_blk(out_block),
                .o_sum(out_sum_eff), .o_relu(out_relu_eff),
                .ser_valid(sh_ser_valid), .ser_idx(sh_ser_idx), .ser_data(sh_ser_data),
                .m_valid(out_mvalid), .m_data(out_mdata_w), .m_last(out_mlast_w),
                .m_ready(auto_active ? 1'b1 : m_axis_result_tready),
                .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));
        end
    endgenerate

    assign m_axis_result_tdata  = out_mdata_w;
    assign m_axis_result_tlast  = out_mlast_w;
    assign m_axis_result_tvalid = out_mvalid && out_ok && !auto_active;

    logic [NLAYER-1:0] h_rot;

    // ------------------------------------------------------------------ the streaming shell
    fwd_shell #(.AW(AW), .ACC_DEPTH(ACC_DEPTH_L), .ACC_RGN(ACC_RGN_L), .BIAS_DEPTH(BIAS_DEPTH_L), .ENC_RGN(8), .LANES(LANES), .FMT(SCALE_UE6M2)) u_engine (
        .clk(clk), .clr(eng_clr | auto_fwd_clr),
        .s_valid(s_valid), .s_block(gb_block), .s_msk(gb_msk), .s_scale(gb_scale), .s_ready(s_ready), .base_addr('0),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(img_done),
        .win_credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt),
        .d_kb(e_kb), .d_n(e_n), .d_m(e_m), .d_ac_base(e_ac), .d_wc_base(e_wc), .d_wstream(e_wstream),
        .d_w_base(desc_q.w_base),
        .d_p_exp(e_p_exp),
        .d_p_next(e_p_next),
        .rot_mask({13'd0, h_rot}),
        .d_img_n(img_n), .d_acc_words(acc_words),
        .model_en(model_en_eff), .desc_last(desc_q.last), .d_bias_base(e_bias_base),
        .quiet(quiet_w), .mlayer(mlayer), .stall(layer_stall),
        .run_done(run_done), .img_done(img_done), .acc_base_o(e_acc_base),
        .run_words_o(eng_words), .run_last_o(eng_last), .run_enc_o(enc_base_run),
        .acc_over(e_acc_over), .batch_done(batch_done), .batch_last_img(batch_last_img),
        .start(auto_active ? auto_fwd_start : start), .busy(busy), .done(done),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .bw_lane_we(bw_lane_we), .bw_lane_addr(bw_lane_addr), .bw_lane_idx(bw_lane_idx), .bw_lane_data(bw_lane_data),
        .o_req(eng_req), .o_addr(eng_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid), .o_addr_out(o_addr_out),
        .o_data(o_data), .o_relu(o_relu), .o_block(out_block), .o_sum(o_sum),
        .o_ser_valid(sh_ser_valid), .o_ser_idx(sh_ser_idx), .o_ser_data(sh_ser_data),
        .words_loaded(words_loaded),
        .fires(fires), .phase(phase), .acc_we_seen(acc_we_seen),
        .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng),
        .wait_cycles(wait_cycles), .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at), .ac_base_dbg(ac_base_dbg),
        .relu_en(e_relu), .enc_en(e_enc), .enc_up(e_up), .enc_base(e_enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_hold(enc_hold), .enc_pend(enc_pend_w),
        .eng_start(sh_start), .eng_kb(sh_kb), .eng_n(sh_n), .eng_m(sh_m), .eng_wstream(sh_wstream),
        .wload_start(wload_start), .wload_tiles(wload_tiles), .wload_kb(wload_kb), .wload_base(wload_base),
        .wload_beats(wload_beats), .wload_pbeats(wload_pbeats), .wload_poff(wload_poff),
        .eng_ac_base(sh_ac_base), .eng_wc_base(sh_wc_base), .eng_acc_base(sh_acc_base), .eng_p_exp(sh_p_exp),
        .eng_busy(sh_busy), .eng_done(sh_done), .eng_walk_busy(sh_walk_busy),
        .eng_rd_en(sh_rd_en), .eng_rd_addr(sh_rd_addr), .eng_rd_data(sh_rd_data),
        .st_we(sh_st_we), .st_addr(sh_st_addr), .st_block(sh_st_block), .st_scale(sh_st_scale),
        .st_msk(sh_st_msk),
        .tap_lane_valid(tap_lane_valid), .tap_lane_last(tap_lane_last), .tap_acc_we(tap_acc_we),
        .tap_acc_addr(tap_acc_addr), .tap_acc0(tap_acc0), .tap_first_fire(tap_first_fire),
        .tap_fires(tap_fires), .tap_phase(tap_phase),
        .sh_enc_p_exp(sh_enc_p_exp), .sh_enc_start(sh_enc_start), .sh_enc_up(sh_enc_up),
        .sh_enc_v(sh_enc_v), .sh_enc_vs(sh_enc_vs), .sh_enc_amax(sh_enc_amax), .sh_enc_amax_ok(sh_enc_amax_ok),
        .sh_enc_amax_take(sh_enc_amax_take), .sh_enc_p(sh_enc_p), .sh_enc_scale(sh_enc_scale),
        .sh_enc_clip(sh_enc_clip), .sh_enc_done(sh_enc_done),
        .sh_max_start(sh_max_start), .sh_max_valid(sh_max_valid), .sh_max_last(sh_max_last),
        .sh_max_v(sh_max_v), .sh_max_clr(sh_max_clr),
        .sh_amax_mag(sh_amax_mag), .sh_mag_now(max_mag_now), .sh_amax_done(sh_amax_done),
        .x_enc_start(tenc_start), .x_enc_p_exp(tenc_p_exp), .x_enc_up(tenc_up),
        .x_enc_v(tenc_v), .x_enc_vs(tenc_vs), .x_enc_amax(tenc_amax),
        .x_enc_done(x_enc_done_w), .x_enc_p(x_enc_p_w), .x_enc_scale(x_enc_scale_w), .x_enc_clip(x_enc_clip_w));

    // ============================================================================================================================
    // THE TRAINING WINDOW (addresses 0x100 and above) AND THE ONE ENGINE
    // ============================================================================================================================
    // THE MAP, byte addresses inside the 4K page. Every register is four-byte aligned so a real AXI master can reach it.
    //
    //   0x000..0x0FC   the inference register file (`axil_regs`), unchanged
    //   0x100..        the layer descriptors:  address = 0x100 + (layer << 7) + (field << 2), field 0..31 as `tr_regs`
    //                  layer 0 field 0 is also the control word: bits [NLW:0] = layer count, bit 8 = mode, write with
    //                  bit 8 set starts one step
    //   0x300 STATUS   read: [0] train_busy [1] train_done (sticky) [2] opt_w_pend [3] opt_b_pend [4] win_req
    //                       [6:5] win_sel [15:12] layer_q
    //   0x304 ACK      write: [0] win_ack pulse, [1] opt_w_done pulse, [2] opt_b_done pulse
    //   0x308 CLOCKS   read: train_clocks
    //   0x30C DWR_CNT  read: record words written since clear
    //   0x310 REC_BASE write: DDR byte address of record word 0 (the record master's base, latched at the step start)
    //   0x31C WIN_ADDR write: operand window fill address {blk[2:0], img[3:0], pos[5:0]}
    //   0x320 WIN_LO   write: low 32 bits of the value
    //   0x324 WIN_HI   write: bits [39:32] of the value; fires `wn_wr_en` and increments WIN_ADDR
    //   0x328 WIN_CNT  read: window values written since clear
    localparam int unsigned TAW = 8;
    localparam logic [11:0] DESC_BASE = 12'h100;
    localparam logic [11:0] DESC_END  = 12'h100 + 12'(NLAYER * 128);

    logic [NLW:0]  h_nlayer;
    logic          h_mode;

    logic signed [8:0] d_p_a[NLAYER], d_p_z[NLAYER], d_p_w[NLAYER], d_p_g_dw[NLAYER], d_p_g_da[NLAYER];
    logic [15:0] d_n_img[NLAYER], d_n_feat[NLAYER], d_n_cls[NLAYER];
    logic [15:0] d_nb_a[NLAYER], d_ng_a[NLAYER], d_ng_w[NLAYER];
    logic [15:0] d_base_a[NLAYER], d_base_z[NLAYER], d_base_w[NLAYER];
    logic [RAW-1:0] d_rec_base[NLAYER], d_rec_stride[NLAYER];
    logic [15:0] d_nrec_w[NLAYER], d_nrec_a[NLAYER], d_goff_w, d_goff_a;
    logic [31:0] d_onblk_w[NLAYER], d_onblk_b[NLAYER];
    logic [PW-1:0] d_oP_w[NLAYER], d_oP_b[NLAYER], d_opg_w[NLAYER], d_opg_b[NLAYER];
    logic signed [47:0] d_oct_w[NLAYER], d_oct_b[NLAYER], d_oat_w[NLAYER], d_oat_b[NLAYER];

    logic [11:0]    tw_off_w, tw_off_r;
    logic [NLW+4:0] tr_wr_addr, tr_rd_addr;
    logic [31:0]    tr_rd_data;
    logic           tr_wr_en;
    assign tw_off_w   = aw_addr_q - DESC_BASE;
    assign tw_off_r   = ar_addr_q - DESC_BASE;
    assign tr_wr_addr = {NLW'(tw_off_w >> 7), tw_off_w[6:2]};
    assign tr_rd_addr = {NLW'(tw_off_r >> 7), tw_off_r[6:2]};
    assign tr_wr_en   = tw_we && (aw_addr_q >= DESC_BASE) && (aw_addr_q < DESC_END);

    tr_regs #(.NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW)) u_tregs (
        .clk(clk), .clr(clr),
        .wr_en(tr_wr_en), .wr_addr(tr_wr_addr), .wr_data(w_data_q),
        .rd_en(1'b1), .rd_addr(tr_rd_addr), .rd_data(tr_rd_data), .rd_valid(),
        .nlayer(h_nlayer), .mode(h_mode), .rot(h_rot),
        .p_a(d_p_a), .p_z(d_p_z), .p_w(d_p_w), .p_g_dw(d_p_g_dw), .p_g_da(d_p_g_da),
        .n_img(d_n_img), .n_feat(d_n_feat), .n_cls(d_n_cls),
        .nb_a(d_nb_a), .ng_a(d_ng_a), .ng_w(d_ng_w),
        .base_a(d_base_a), .base_z(d_base_z), .base_w(d_base_w),
        .rec_base(d_rec_base), .rec_stride(d_rec_stride),
        .nrec_w(d_nrec_w), .nrec_a(d_nrec_a), .goff_w(d_goff_w), .goff_a(d_goff_a),
        .opt_nblk_w(d_onblk_w), .opt_nblk_b(d_onblk_b),
        .opt_P_w(d_oP_w), .opt_P_b(d_oP_b), .opt_pg_w(d_opg_w), .opt_pg_b(d_opg_b),
        .opt_ct_w(d_oct_w), .opt_ct_b(d_oct_b), .opt_at_w(d_oat_w), .opt_at_b(d_oat_b));

    // ---- the status, the answer pulses, the record read port and the operand window fill
    logic        win_req;
    logic [1:0]  win_sel;
    logic        win_ack_q;
    logic        opt_w_start, opt_b_start;
    logic        opt_w_done_q, opt_b_done_q;
    logic        opt_w_pend, opt_b_pend;
    logic        go, done_q;   // done_q is STICKY: the host polls over AXI and would miss a two-clock pulse

    logic        dwr_en;
    logic [RAW-1:0] dwr_addr;
    logic [63:0] dwr_data;
    logic [31:0] dwr_cnt, win_cnt;

    // ---- the record master: the DDR base and the writer's state
    logic [31:0] rec_base_q;
    logic        go_trig;
    logic        rec_busy;
    logic        rec_stall;
    logic [31:0] rec_words, rec_bursts;
    logic        rec_ovf, rec_berr;

    logic [12:0]     win_addr_q, wn_addr_q;
    logic [31:0]     win_lo_q;
    logic [39:0]     wn_val_q;
    logic            wn_wr_en_q, wn_wr_en;
    logic [2:0]      wn_wr_blk;
    logic [3:0]      wn_wr_img;
    logic [5:0]      wn_wr_pos;
    logic signed [39:0] wn_wr_val;

    logic        opt_start;
    logic [31:0] opt_nblk;
    logic [PW-1:0] opt_P, opt_pg;
    logic signed [47:0] opt_ct, opt_at;
    logic [1:0]  opt_layer;
    logic        opt_phase;
    logic [3:0]  layer_q;
    logic [31:0] train_clocks;
    logic        t_busy, t_done;
    logic        auto_mode_q;

    always_ff @(posedge clk) begin
        if (clr) begin
            go          <= 1'b0;
            done_q      <= 1'b0;
            win_ack_q   <= 1'b0;
            opt_w_done_q <= 1'b0;
            opt_b_done_q <= 1'b0;
            opt_w_pend  <= 1'b0;
            opt_b_pend  <= 1'b0;
            dwr_cnt     <= '0;
            win_cnt     <= '0;
            rec_base_q  <= '0;
            auto_mode_q <= 1'b0;
            win_addr_q  <= '0;
            win_lo_q    <= '0;
            wn_wr_en_q  <= 1'b0;
            wn_addr_q   <= '0;
            wn_val_q    <= '0;
        end else begin
            // the answer pulses are one clock wide; the host polls STATUS and writes ACK
            win_ack_q    <= 1'b0;
            opt_w_done_q <= 1'b0;
            opt_b_done_q <= 1'b0;
            wn_wr_en_q   <= 1'b0;
            // THE STEP IS NOT DONE UNTIL THE RECORDS ARE IN DDR. `t_done` stays high while `go` is high (train_step
            // holds S_DONE), so the sticky done waits for the record master to drain its buffers and collect its B
            // responses; a host that reads the records as soon as it sees done never reads a record still in flight.
            if (go_trig || auto_train_start) begin
                go <= 1'b1;
                done_q <= 1'b0;
            end else if (t_done && !rec_busy) begin
                go <= 1'b0;
                done_q <= 1'b1;
            end
            if (tw_we) begin
                case (aw_addr_q)
                    12'h304: begin
                        win_ack_q    <= w_data_q[0];
                        opt_w_done_q <= w_data_q[1];
                        opt_b_done_q <= w_data_q[2];
                    end
                    12'h310: rec_base_q  <= w_data_q;
                    12'h440: auto_mode_q <= w_data_q[0];
                    12'h31C: win_addr_q  <= w_data_q[12:0];
                    12'h320: win_lo_q    <= w_data_q;
                    12'h324: begin
                        wn_wr_en_q <= 1'b1;
                        wn_addr_q  <= win_addr_q;
                        wn_val_q   <= {w_data_q[7:0], win_lo_q};
                        win_addr_q <= win_addr_q + 13'd1;
                        win_cnt    <= win_cnt + 32'd1;
                    end
                    default: ;
                endcase
            end
            if (opt_w_start) opt_w_pend <= 1'b1;
            else if (opt_w_done_q) opt_w_pend <= 1'b0;
            if (opt_b_start) opt_b_pend <= 1'b1;
            else if (opt_b_done_q) opt_b_pend <= 1'b0;
            if (dwr_en) dwr_cnt <= dwr_cnt + 32'd1;
        end
    end

    assign wn_wr_en  = auto_wn_en ? 1'b1 : wn_wr_en_q;
    assign wn_wr_blk = auto_wn_en ? 3'd0 : wn_addr_q[12:10];
    assign wn_wr_img = auto_wn_en ? auto_wn_img : wn_addr_q[9:6];
    assign wn_wr_pos = auto_wn_en ? auto_wn_pos : wn_addr_q[5:0];
    assign wn_wr_val = auto_wn_en ? auto_wn_val : $signed(wn_val_q);

    // ---- THE RECORD WRITER TO DDR: one write-only AXI4 master, one burst per twelve-word record
    assign go_trig = tw_we && (aw_addr_q == DESC_BASE) && w_data_q[8];

    rec_wr_dual #(.AW(RAW), .NWORD(12), .AXI_AW(32)) u_recwr (
        .clk(clk), .clr(clr),
        .start0(go_trig || auto_train_start), .base_addr0(rec_base_q),
        .wr_en0(dwr_en), .wr_addr0(dwr_addr), .wr_data0(dwr_data),
        .start1(1'b0), .base_addr1(32'd0),
        .wr_en1(1'b0), .wr_addr1('0), .wr_data1(64'd0),
        .m_axi_awaddr0(m_axi_rec_awaddr), .m_axi_awlen0(m_axi_rec_awlen), .m_axi_awsize0(m_axi_rec_awsize),
        .m_axi_awburst0(m_axi_rec_awburst), .m_axi_awlock0(m_axi_rec_awlock), .m_axi_awcache0(m_axi_rec_awcache),
        .m_axi_awprot0(m_axi_rec_awprot), .m_axi_awqos0(m_axi_rec_awqos), .m_axi_awregion0(m_axi_rec_awregion),
        .m_axi_awvalid0(m_axi_rec_awvalid), .m_axi_awready0(m_axi_rec_awready),
        .m_axi_wdata0(m_axi_rec_wdata), .m_axi_wstrb0(m_axi_rec_wstrb), .m_axi_wlast0(m_axi_rec_wlast),
        .m_axi_wvalid0(m_axi_rec_wvalid), .m_axi_wready0(m_axi_rec_wready),
        .m_axi_bresp0(m_axi_rec_bresp), .m_axi_bvalid0(m_axi_rec_bvalid), .m_axi_bready0(m_axi_rec_bready),
        .m_axi_awaddr1(m_axi_rec2_awaddr), .m_axi_awlen1(m_axi_rec2_awlen), .m_axi_awsize1(m_axi_rec2_awsize),
        .m_axi_awburst1(m_axi_rec2_awburst), .m_axi_awlock1(m_axi_rec2_awlock), .m_axi_awcache1(m_axi_rec2_awcache),
        .m_axi_awprot1(m_axi_rec2_awprot), .m_axi_awqos1(m_axi_rec2_awqos), .m_axi_awregion1(m_axi_rec2_awregion),
        .m_axi_awvalid1(m_axi_rec2_awvalid), .m_axi_awready1(m_axi_rec2_awready),
        .m_axi_wdata1(m_axi_rec2_wdata), .m_axi_wstrb1(m_axi_rec2_wstrb), .m_axi_wlast1(m_axi_rec2_wlast),
        .m_axi_wvalid1(m_axi_rec2_wvalid), .m_axi_wready1(m_axi_rec2_wready),
        .m_axi_bresp1(m_axi_rec2_bresp), .m_axi_bvalid1(m_axi_rec2_bvalid), .m_axi_bready1(m_axi_rec2_bready),
        .busy0(), .busy1(), .wr_stall0(rec_stall), .wr_stall1(),
        .words0(), .words1(), .bursts0(), .bursts1(),
        .ovf0(), .ovf1(), .berr0(), .berr1(),
        .busy(rec_busy), .words(rec_words), .bursts(rec_bursts),
        .ovf(rec_ovf), .berr(rec_berr));

    // ------------------------------------------------------------------ the three parallel weight read masters (5.191.5a)
    // Each port reads its own 3-beat chunk of every group from its own HP port. The merge block holds one FIFO per
    // port and emits one beat from each port per clock (192 bits per clock). `wload_poff = 48*tiles` bytes separates
    // the three contiguous port substreams inside the layer's weight buffer.
    logic        w_start_top;
    logic [31:0] w_base_top, w_pbeats_top, w_poff_top;
    logic        tr_wload_start;
    logic [31:0] tr_wload_tiles, tr_wload_base, tr_wload_beats, tr_wload_pbeats, tr_wload_poff;
    logic [7:0]  tr_wload_kb;
    logic        tr_wbeat_valid, tr_wbeat_ready;
    assign w_start_top  = t_busy ? tr_wload_start  : wload_start;
    assign w_base_top   = t_busy ? tr_wload_base   : wload_base;
    assign w_pbeats_top = t_busy ? tr_wload_pbeats : wload_pbeats;
    assign w_poff_top   = t_busy ? tr_wload_poff   : wload_poff;
    weight_axi_rd #(.AXI_AW(32), .MAX_BURST(64), .OUTSTANDING(16)) u_wread0 (
        .clk(clk), .clr(clr), .start(w_start_top), .base_addr(w_base_top), .n_beats(w_pbeats_top),
        .beat_valid(wm_in_valid[0]), .beat_ready(wm_in_ready[0]), .beat_data(wm_in_data[0]), .beat_last(),
        .busy(), .done(), .beats(), .bursts(), .err(),
        .m_axi_araddr(m_axi_w_araddr), .m_axi_arlen(m_axi_w_arlen), .m_axi_arsize(m_axi_w_arsize),
        .m_axi_arburst(m_axi_w_arburst), .m_axi_arlock(m_axi_w_arlock), .m_axi_arcache(m_axi_w_arcache),
        .m_axi_arprot(m_axi_w_arprot), .m_axi_arqos(m_axi_w_arqos), .m_axi_arregion(m_axi_w_arregion),
        .m_axi_arvalid(m_axi_w_arvalid), .m_axi_arready(m_axi_w_arready),
        .m_axi_rdata(m_axi_w_rdata), .m_axi_rresp(m_axi_w_rresp), .m_axi_rlast(m_axi_w_rlast),
        .m_axi_rvalid(m_axi_w_rvalid), .m_axi_rready(m_axi_w_rready));

    weight_axi_rd #(.AXI_AW(32), .MAX_BURST(64), .OUTSTANDING(16)) u_wread1 (
        .clk(clk), .clr(clr), .start(w_start_top), .base_addr(w_base_top + w_poff_top), .n_beats(w_pbeats_top),
        .beat_valid(wm_in_valid[1]), .beat_ready(wm_in_ready[1]), .beat_data(wm_in_data[1]), .beat_last(),
        .busy(), .done(), .beats(), .bursts(), .err(),
        .m_axi_araddr(m_axi_w1_araddr), .m_axi_arlen(m_axi_w1_arlen), .m_axi_arsize(m_axi_w1_arsize),
        .m_axi_arburst(m_axi_w1_arburst), .m_axi_arlock(m_axi_w1_arlock), .m_axi_arcache(m_axi_w1_arcache),
        .m_axi_arprot(m_axi_w1_arprot), .m_axi_arqos(m_axi_w1_arqos), .m_axi_arregion(m_axi_w1_arregion),
        .m_axi_arvalid(m_axi_w1_arvalid), .m_axi_arready(m_axi_w1_arready),
        .m_axi_rdata(m_axi_w1_rdata), .m_axi_rresp(m_axi_w1_rresp), .m_axi_rlast(m_axi_w1_rlast),
        .m_axi_rvalid(m_axi_w1_rvalid), .m_axi_rready(m_axi_w1_rready));

    weight_axi_rd #(.AXI_AW(32), .MAX_BURST(64), .OUTSTANDING(16)) u_wread2 (
        .clk(clk), .clr(clr), .start(w_start_top),
        .base_addr(w_base_top + w_poff_top + w_poff_top), .n_beats(w_pbeats_top),
        .beat_valid(wm_in_valid[2]), .beat_ready(wm_in_ready[2]), .beat_data(wm_in_data[2]), .beat_last(),
        .busy(), .done(), .beats(), .bursts(), .err(),
        .m_axi_araddr(m_axi_w2_araddr), .m_axi_arlen(m_axi_w2_arlen), .m_axi_arsize(m_axi_w2_arsize),
        .m_axi_arburst(m_axi_w2_arburst), .m_axi_arlock(m_axi_w2_arlock), .m_axi_arcache(m_axi_w2_arcache),
        .m_axi_arprot(m_axi_w2_arprot), .m_axi_arqos(m_axi_w2_arqos), .m_axi_arregion(m_axi_w2_arregion),
        .m_axi_arvalid(m_axi_w2_arvalid), .m_axi_arready(m_axi_w2_arready),
        .m_axi_rdata(m_axi_w2_rdata), .m_axi_rresp(m_axi_w2_rresp), .m_axi_rlast(m_axi_w2_rlast),
        .m_axi_rvalid(m_axi_w2_rvalid), .m_axi_rready(m_axi_w2_rready));

    assign wm_tuple = wm_out_valid && wm_out_ready;
    always_ff @(posedge clk) begin
        if (clr) begin
            wl_load_active <= 1'b0;
        end else begin
            if (wload_start)      wl_load_active <= 1'b1;
            else if (wm_done)     wl_load_active <= 1'b0;
        end
    end
    weight_merge3 #(.PORTS(3), .DEPTH(32), .AW(5)) u_wmerge (
        .clk(clk), .clr(clr), .start(w_start_top), .n_tuples(w_pbeats_top),
        .in_valid(wm_in_valid), .in_ready(wm_in_ready), .in_data(wm_in_data),
        .out_valid(wm_out_valid), .out_ready(wm_out_ready), .out_data(wm_out_data), .out_last(),
        .busy(), .done(wm_done), .tuples_done());

    // ---- compact hardwired masked-softmax engine (softmax register window 0x37C..0x3A4)
    logic [31:0] aux_rdata;
    logic        aux_sel;

    logic        aux_tw_we_eff;
    logic [11:0] aux_waddr_eff, aux_raddr_eff;
    logic [31:0] aux_wdata_eff;
    assign aux_tw_we_eff = auto_aux_active ? auto_aux_we : tw_we;
    assign aux_waddr_eff = auto_aux_active ? auto_aux_waddr : aw_addr_q;
    assign aux_wdata_eff = auto_aux_active ? auto_aux_wdata : w_data_q;
    assign aux_raddr_eff = auto_aux_active ? auto_aux_raddr : ar_addr_q;
    softmax_compact u_sm (
        .clk(clk), .clr(clr),
        .tw_we(aux_tw_we_eff), .aw_addr(aux_waddr_eff), .w_data(aux_wdata_eff),
        .ar_addr(aux_raddr_eff), .aux_rdata(aux_rdata), .aux_sel(aux_sel));

    // ---- the read data of the training window, combinational from the accepted address
    always_comb begin
        tw_rdata = 32'd0;
        if ((ar_addr_q >= DESC_BASE) && (ar_addr_q < DESC_END)) begin
            tw_rdata = tr_rd_data;
        end else if (auto_rd_sel) begin
            tw_rdata = auto_rdata;
        end else if (aux_sel) begin
            tw_rdata = aux_rdata;
        end else begin
            case (ar_addr_q[7:2])
                // STATUS: [0] train_busy [1] done (sticky) [2] opt_w_pend [3] opt_b_pend [4] win_req [6:5] win_sel
                // [7] record overflow [8] record AXI error [15:12] layer_q
                6'd0:    tw_rdata = {16'd0, layer_q, 3'd0, rec_berr, rec_ovf, win_sel, win_req,
                                     opt_b_pend, opt_w_pend, done_q, t_busy};
                6'd2:    tw_rdata = train_clocks;
                6'd3:    tw_rdata = dwr_cnt;
                6'd10:   tw_rdata = win_cnt;
                default: tw_rdata = 32'd0;
            endcase
        end
    end

    // THE STAGE-2 CORE: one engine, one activation store, streaming backward.
    assign tr_wbeat_valid = t_busy ? wm_out_valid : 1'b0;
    assign wm_out_ready = t_busy ? tr_wbeat_ready : wl3_beat_ready;

    assign opt_start   = 1'b0;
    assign opt_w_start = 1'b0;
    assign opt_b_start = 1'b0;
    assign opt_nblk    = 32'd0;
    assign opt_P       = '0;
    assign opt_pg      = '0;
    assign opt_ct      = '0;
    assign opt_at      = '0;
    assign opt_layer   = 2'd0;
    assign opt_phase   = 1'b0;
    assign win_req     = 1'b0;
    assign win_sel     = 2'd0;

    train_s2 #(.NLAYER(NLAYER), .NLW(NLW), .BLOCK(16), .LANES(LANES), .GW(48), .PW(PW), .RAW(RAW), .TAW(TAW),
               .ACC_DEPTH(ACC_DEPTH_L)) u_train (
        .clk(clk), .clr(clr), .start(go), .mode(h_mode | auto_mode_q), .rot_mask(h_rot), .rec_stall(rec_stall),
        .fwd_start(sh_start), .fwd_kb(sh_kb), .fwd_n(sh_n), .fwd_m(sh_m), .fwd_wstream(sh_wstream),
        .fwd_ac_base((TAW+4)'(sh_ac_base)), .fwd_wc_base((TAW+4)'(sh_wc_base)), .fwd_p(sh_p_exp),
        .wl_start(wload_start), .wl_tiles(wload_tiles), .wl_kb(wload_kb),
        .wl3_beat_valid(t_busy ? 1'b0 : wm_out_valid), .wl3_beat_data(wm_out_data),
        .wl3_beat_ready(wl3_beat_ready), .wl_super_loaded(wl_super_loaded),
        .fwd_acc_base(sh_acc_base), .fwd_ext_rd(1'b1),
        .ext_rd_en(sh_rd_en), .ext_rd_addr(sh_rd_addr), .ext_rd_data(sh_rd_data),
        .dbg_en(dbg_req), .dbg_addr(15'(dbg_addr)), .dbg_word(dbg_word),
        .dbg_lane_valid(tap_lane_valid), .dbg_acc_we(tap_acc_we), .dbg_acc_addr(tap_acc_addr),
        .dbg_acc0(tap_acc0), .dbg_first_fire(tap_first_fire), .dbg_fires(tap_fires), .dbg_phase(tap_phase),
        .walk_busy(sh_walk_busy),
        .blk_we(sh_st_we), .blk_addr((TAW+4)'(sh_st_addr)), .blk_data(sh_st_block), .blk_scale(sh_st_scale),
        .blk_msk(sh_st_msk), .fwd_busy(sh_busy), .fwd_done(sh_done),
        .p_z(d_p_z), .p_w(d_p_w),
        .n_img(d_n_img), .n_feat(d_n_feat), .n_cls(d_n_cls), .ng_a(d_ng_a),
        .base_a(d_base_a), .base_z(d_base_z), .base_w(d_base_w), .nrec_w(d_nrec_w), .wv_tiles(d_nb_a),
        .rec_base(d_rec_base), .rec_stride(d_rec_stride),
        .wn_wr_en(wn_wr_en), .wn_wr_blk(wn_wr_blk), .wn_wr_img(wn_wr_img), .wn_wr_pos(wn_wr_pos), .wn_wr_val(wn_wr_val),
        .tr_wload_start(tr_wload_start), .tr_wload_tiles(tr_wload_tiles), .tr_wload_kb(tr_wload_kb),
        .tr_wload_base(tr_wload_base), .tr_wload_beats(tr_wload_beats),
        .tr_wload_pbeats(tr_wload_pbeats), .tr_wload_poff(tr_wload_poff),
        .tr_wbeat_valid(tr_wbeat_valid), .tr_wbeat_data(wm_out_data), .tr_wbeat_ready(tr_wbeat_ready),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data),
        .layer_q(layer_q), .clocks(train_clocks), .busy(t_busy), .done(t_done),
        .tenc_start(tenc_start), .tenc_p_exp(tenc_p_exp), .tenc_up(tenc_up),
        .tenc_v(tenc_v), .tenc_vs(tenc_vs), .tenc_amax(tenc_amax), .tenc_amax_ok(tenc_amax_ok),
        .tenc_p(tenc_p), .tenc_scale(tenc_scale), .tenc_clip(tenc_clip), .tenc_done(tenc_done),
        .tmax_start(tmax_start), .tmax_valid(tmax_valid), .tmax_last(tmax_last), .tmax_v(tmax_v),
        .tmax_mag(tmax_mag), .tmax_done(tmax_done));

    // ------------------------------------------------------------------ the training maximum unit
    // The encoder itself is the 64-lane collector's encoder inside `fwd_shell`; the training
    // maximum handshake keeps its own small maximum unit.
    logic [ACC_W-1:0] tmax_mag_u;
    logic [ACC_W-1:0] tmax_mag_now_u[4];
    amax16p #(.UNITS(4)) u_tmax (
        .clk(clk), .clr(clr),
        .start(tmax_start), .in_valid(tmax_valid), .in_last(tmax_last),
        .v(tmax_v), .mag_now_o(tmax_mag_now_u), .mag(tmax_mag_u), .done(tmax_done));
    assign tmax_mag = $signed(tmax_mag_u);

    // ------------------------------------------------------------------ encoder selection
    // On the 64-lane path the collector inside `fwd_shell` holds the encoder, so training uses the
    // external request port there and no second encoder exists. On the small and intermediate lane
    // paths `fwd_shell` has no encoder of its own; one `enc_share` serves the forward collector and
    // the training stage through its two sides.
    generate
        if (LANES == 64) begin : g_wide_enc
            assign tenc_done = x_enc_done_w;
            always_comb for (int k = 0; k < BLOCK; k++) tenc_p[k] = x_enc_p_w[k];
            assign tenc_scale = x_enc_scale_w;
            assign tenc_clip  = x_enc_clip_w;
            always_comb for (int k = 0; k < 4; k++) max_mag_now[k] = $signed(tmax_mag_now_u[k]);
        end else begin : g_ext_enc
            logic signed [ACC_W-1:0] enc_a_v[BLOCK];
            logic                     enc_a_vs[BLOCK];
            logic signed [ACC_W-1:0]  enc_a_amax;
            logic signed [ACC_W-1:0]  enc_max_v[4];
            logic signed [ACC_W-1:0]  enc_t_amax_mag;
            logic                     enc_t_amax_done;
            always_comb begin
                for (int k = 0; k < BLOCK; k++) begin
                    enc_a_v[k] = '0;
                    enc_a_vs[k] = 1'b0;
                end
                enc_a_amax = '0;
                for (int k = 0; k < 4; k++) enc_max_v[k] = '0;
            end
            enc_share #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(1), .UNITS(4), .STOCH(1'b0), .HAS_AUX(1'b1)) u_enc (
                .clk(clk), .clr(clr), .s_clr(eng_clr | auto_fwd_clr), .s_max_clr(sh_max_clr),
                .sel_train(t_busy),
                .seed_back(16'd0), .seed_store(16'd0), .seed_load(1'b0), .store_sel(1'b0),
                .s_p_exp(sh_enc_p_exp), .s_start(sh_enc_start), .s_up(sh_enc_up),
                .s_v(sh_enc_v), .s_vs(sh_enc_vs), .s_amax(sh_enc_amax), .s_amax_ok(sh_enc_amax_ok),
                .s_amax_take(sh_enc_amax_take), .s_p(sh_enc_p), .s_scale(sh_enc_scale),
                .s_clip(sh_enc_clip), .s_done(sh_enc_done),
                .s_max_start(sh_max_start), .s_max_valid(sh_max_valid), .s_max_last(sh_max_last),
                .s_max_v(sh_max_v), .s_amax_mag(sh_amax_mag), .s_amax_done(sh_amax_done),
                .t_p_exp(tenc_p_exp), .t_start(tenc_start), .t_up(tenc_up),
                .t_v(tenc_v), .t_vs(tenc_vs),
                .a_v(enc_a_v), .a_vs(enc_a_vs), .sel_aux(1'b0), .a_amax(enc_a_amax),
                .t_amax(tenc_amax), .t_amax_ok(tenc_amax_ok),
                .t_p(tenc_p), .t_scale(tenc_scale), .t_clip(tenc_clip), .t_done(tenc_done),
                .t_max_start(1'b0), .t_max_valid(1'b0), .t_max_last(1'b0), .t_max_v(enc_max_v),
                .t_amax_mag(enc_t_amax_mag), .t_amax_done(enc_t_amax_done),
                .max_mag_now(max_mag_now));
        end
    endgenerate

    // ------------------------------------------------------------------ the autonomous controller
    // The wide path hands raw 49-bit sums to the controller. The controller activates four values per
    // capture-write clock, which costs four activation units instead of sixteen in parallel here.
    logic signed [ACC_W:0] auto_row[16];
    logic                  auto_relu;
    generate
        if (LANES == 64) begin : g_auto_raw
            for (genvar a = 0; a < 16; a++) begin : g_row
                assign auto_row[a] = o_sum[a];
            end
            assign auto_relu = o_relu;
        end else begin : g_auto_act
            for (genvar a = 0; a < 16; a++) begin : g_row
                if (a < LANES) assign auto_row[a] = {o_data[a][ACC_W-1], o_data[a]};
                else           assign auto_row[a] = '0;
            end
            assign auto_relu = 1'b0;
        end
    endgenerate
    auto_ctrl u_auto (
        .clk(clk), .clr(clr),
        .tw_we(tw_we), .aw_addr(aw_addr_q), .w_data(w_data_q),
        .auto_active(auto_active), .auto_fwd_start(auto_fwd_start), .auto_fwd_clr(auto_fwd_clr),
        .fwd_done(done), .eng_last(eng_last),
        .row_valid(o_valid && (out_block == 2'd0)), .row_relu(auto_relu), .row_d(auto_row),
        .train_done(t_done && !rec_busy), .auto_train_start(auto_train_start),
        .auto_aux_active(auto_aux_active), .auto_aux_we(auto_aux_we),
        .auto_aux_waddr(auto_aux_waddr), .auto_aux_wdata(auto_aux_wdata),
        .auto_aux_raddr(auto_aux_raddr), .aux_rdata(aux_rdata),
        .auto_wn_en(auto_wn_en), .auto_wn_img(auto_wn_img),
        .auto_wn_pos(auto_wn_pos), .auto_wn_val(auto_wn_val),
        .rd_addr(ar_addr_q), .rd_data(auto_rdata), .rd_sel(auto_rd_sel));

endmodule
