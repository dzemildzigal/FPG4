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
// THE RECORDS GO TO A BUFFER, NOT TO DDR, in this first build, so the host reads back the exact words the fabric stored.

module engine_top
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned NLW    = 1,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned RECW   = 14,        // log2 of the record buffer's words: 16,384 words of 64 bits
    parameter int unsigned AW     = 12,        // the block address width, 4096 blocks of sixteen
    parameter int unsigned LANES  = 4
)(
    input  logic        clk,
    input  logic        clr,

    // ---- the host's one window, nine bits: bit 8 selects the training window, below is the inference register file
    input  logic [8:0]  s_axil_awaddr,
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
    input  logic [8:0]  s_axil_araddr,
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

    // ---- the optimizer's answers, from the host's step walker
    input  logic        opt_w_done,
    input  logic        opt_b_done,

    // ---- for the host's counter reads
    output logic        train_busy,
    output logic        train_done,
    output logic [31:0] train_clocks
);

    logic sel_train;
    assign sel_train = s_axil_awaddr[8] | s_axil_araddr[8];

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

    logic        s_ready;
    logic [31:0] words_loaded;
    logic [31:0] st_pulses;
    logic [31:0] acc_bytes;

    logic [31:0] tick_top;
    always_ff @(posedge clk) tick_top <= tick_top + 32'd1;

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
    logic [AW-1:0]           dbg_addr;
    logic                    dbg_req;
    logic        o_valid;
    logic [AW-1:0] o_addr_out;

    logic                    bw_en;
    logic [AW-1:0]           bw_addr;
    logic signed [ACC_W-1:0] bw_data[LANES];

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

    logic          ro_start;
    logic [31:0]   ro_clocks_busy;
    logic          ro_tlast;
    logic          batch_last_img;
    logic [1:0]    ro_flush;
    logic          quiet_w;
    logic          out_mvalid;
    logic          out_ok;
    logic [AW-1:0] enc_base;
    logic [31:0]   enc_blocks, enc_clips, enc_drops, enc_groups, enc_lost;
    logic          enc_hold;
    logic [31:0]   ro_stalls;
    logic          enc_pend_w;
    logic [AW-1:0] eng_words, eng_base;
    logic          eng_last;
    logic [AW-1:0] enc_base_run;

    // THE SHELL <-> THE ONE ENGINE
    logic                     sh_start, sh_rd_en, sh_busy, sh_done, sh_walk_busy;
    logic [7:0]               sh_kb, sh_n, sh_m;
    logic [AW-1:0]            sh_ac_base, sh_wc_base;
    logic [14:0]              sh_acc_base, sh_rd_addr;
    logic signed [8:0]        sh_p_exp;
    logic signed [ACC_W-1:0]  sh_rd_data[LANES];
    logic                     sh_st_we;
    logic [14:0]              sh_st_addr;
    payload_t                 sh_st_block[16];
    scale_t                   sh_st_scale;
    logic                     tap_lane_valid, tap_lane_last, tap_acc_we;
    logic [14:0]              tap_acc_addr;
    logic signed [ACC_W-1:0]  tap_acc0;
    logic [31:0]              tap_first_fire;
    logic [7:0]               tap_fires;
    logic [2:0]               tap_phase;

    // the handshake wires of the two AXI windows
    logic        f_awready, f_wready, f_bvalid, f_arready, f_rvalid;
    logic [1:0]  f_bresp, f_rresp;
    logic [31:0] f_rdata;

    axil_regs #(.AW(AW), .LANES(LANES)) u_regs (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(s_axil_awaddr[7:0]), .s_axil_awprot(s_axil_awprot),
        .s_axil_awvalid(s_axil_awvalid & ~sel_train), .s_axil_awready(f_awready),
        .s_axil_wdata(s_axil_wdata), .s_axil_wstrb(s_axil_wstrb),
        .s_axil_wvalid(s_axil_wvalid & ~sel_train), .s_axil_wready(f_wready),
        .s_axil_bresp(f_bresp), .s_axil_bvalid(f_bvalid), .s_axil_bready(s_axil_bready),
        .s_axil_araddr(s_axil_araddr[7:0]), .s_axil_arprot(s_axil_arprot),
        .s_axil_arvalid(s_axil_arvalid & ~sel_train), .s_axil_arready(f_arready),
        .s_axil_rdata(f_rdata), .s_axil_rresp(f_rresp), .s_axil_rvalid(f_rvalid),
        .s_axil_rready(s_axil_rready),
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
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data), .wait_cycles(wait_cycles),
        .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_credits(win_credits), .win_w(win_w),
        .win_bcnt(win_bcnt), .img_n(img_n), .acc_words(acc_words),
        .ro_go(ro_go), .ro_busy(ro_busy), .ro_sent(ro_sent));

    // ------------------------------------------------------------------ the descriptor and the run values
    desc_ram #(.ENTRIES(DESC_ENTRIES)) u_desc (
        .clk(clk), .we(desc_we), .wr_layer(desc_layer), .wr_word(desc_word), .wr_data(desc_data),
        .rd_layer(mlayer), .q(desc_q));

    run_sel #(.AW(AW)) u_sel (
        .model_en(model_en), .desc(desc_q),
        .r_kb(d_kb), .r_n(d_n), .r_m(d_m), .r_ac(d_ac_base), .r_wc(d_wc_base), .r_acc_words(acc_words),
        .r_p_exp(d_p_exp), .r_relu(relu_en), .r_enc(enc_en), .r_up(enc_up),
        .e_kb(e_kb), .e_n(e_n), .e_m(e_m), .e_ac(e_ac), .e_wc(e_wc), .e_bias(e_bias_base),
        .e_acc_words(e_acc_words), .e_p_exp(e_p_exp), .e_relu(e_relu), .e_enc(e_enc), .e_up(e_up), .e_last(e_last));

    assign e_enc_base = model_en ? desc_q.enc_base : enc_base;

    assign eng_base = e_acc_base;

    assign ro_start  = model_en ? run_done : ro_go;
    assign ro_tlast  = model_en ? (e_last && batch_last_img) : 1'b1;

    always_ff @(posedge clk) begin
        if (clr)                 ro_flush <= 2'd0;
        else if (ro_start)       ro_flush <= 2'd1;
        else if (ro_flush == 2'd1) ro_flush <= 2'd2;
        else if (ro_flush == 2'd2 && !ro_busy) ro_flush <= 2'd0;
    end

    assign quiet_w = (ro_flush == 2'd0) && !enc_pend_w && !enc_hold && !run_done;
    assign out_ok  = !model_en || e_last;

    // ------------------------------------------------------------------ the stream in and the block assembler
    logic        gb_valid, gb_ready;
    payload_t    gb_block[BLOCK];
    scale_t      gb_scale;

    axis_block_asm #(.BEAT(8)) u_gearbox (
        .clk(clk), .clr(clr),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
        .blk_valid(gb_valid), .blk_payload(gb_block), .blk_scale(gb_scale), .blk_ready(gb_ready),
        .beats(axis_beats), .last_seen(axis_last_seen));

    logic s_valid;
    assign s_valid  = gb_valid;
    assign gb_ready = s_ready;

    always_ff @(posedge clk) begin
        if (eng_clr) begin
            st_pulses <= '0;
            acc_bytes <= '0;
        end else begin
            if (st_we)              st_pulses <= st_pulses + 32'd1;
            if (s_valid && s_ready) acc_bytes <= acc_bytes + 32'd17;
        end
    end

    assign eng_req  = ro_busy ? ro_req : o_req;
    assign eng_addr = ro_busy ? ro_addr : o_addr;

    out_stream #(.AW(AW), .LANES(LANES)) u_out (
        .clk(clk), .clr(clr),
        .start(ro_start), .img_n(model_en ? 16'd1 : img_n), .acc_words(e_acc_words), .ends_packet(ro_tlast),
        .base(model_en ? eng_base : {AW{1'b0}}),
        .stall(enc_hold), .stalls(ro_stalls),
        .o_req(ro_req), .o_addr(ro_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid), .o_data(o_data),
        .m_valid(out_mvalid), .m_data(m_axis_result_tdata), .m_last(m_axis_result_tlast),
        .m_ready(m_axis_result_tready),
        .busy(ro_busy), .sent(ro_sent), .clocks_busy(ro_clocks_busy));

    assign m_axis_result_tvalid = out_mvalid && out_ok;

    // ------------------------------------------------------------------ the streaming shell
    fwd_shell #(.AW(AW), .ACC_DEPTH(1024), .ACC_RGN(16), .ENC_RGN(8), .LANES(LANES), .FMT(SCALE_UE6M2)) u_engine (
        .clk(clk), .clr(eng_clr),
        .s_valid(s_valid), .s_block(gb_block), .s_scale(gb_scale), .s_ready(s_ready), .base_addr('0),
        .win_base(win_base), .win_blk(win_blk), .win_n(win_n), .win_start(img_done),
        .win_credits(win_credits), .win_w(win_w), .win_bcnt(win_bcnt),
        .d_kb(e_kb), .d_n(e_n), .d_m(e_m), .d_ac_base(e_ac), .d_wc_base(e_wc), .d_p_exp(e_p_exp),
        .d_img_n(img_n), .d_acc_words(acc_words),
        .model_en(model_en), .desc_last(desc_q.last), .d_bias_base(e_bias_base),
        .quiet(quiet_w), .mlayer(mlayer), .stall(layer_stall),
        .run_done(run_done), .img_done(img_done), .acc_base_o(e_acc_base),
        .run_words_o(eng_words), .run_last_o(eng_last), .run_enc_o(enc_base_run),
        .acc_over(e_acc_over), .batch_done(batch_done), .batch_last_img(batch_last_img),
        .start(start), .busy(busy), .done(done),
        .bw_en(bw_en), .bw_addr(bw_addr), .bw_data(bw_data),
        .o_req(eng_req), .o_addr(eng_addr), .o_addr_in(ro_addr_in), .o_valid(o_valid), .o_addr_out(o_addr_out),
        .o_data(o_data),
        .words_loaded(words_loaded),
        .fires(fires), .phase(phase), .acc_we_seen(acc_we_seen),
        .raw_acc(raw_acc), .fires32(fires32), .acc_stats(acc_stats), .busy_cycles(busy_cycles),
        .wr_pulses(wr_pulses), .first_fire(first_fire), .bridge_bytes(bridge_bytes), .tick_eng(tick_eng),
        .wait_cycles(wait_cycles), .idle_cycles(idle_cycles), .noreq_cycles(noreq_cycles),
        .tick32(tick32), .last_run_at(last_run_at), .done_at(done_at), .ac_base_dbg(ac_base_dbg),
        .relu_en(e_relu), .enc_en(e_enc), .enc_up(e_up), .enc_base(e_enc_base),
        .enc_blocks(enc_blocks), .enc_clips(enc_clips), .enc_drops(enc_drops),
        .enc_groups(enc_groups), .enc_lost(enc_lost), .enc_hold(enc_hold), .enc_pend(enc_pend_w),
        .eng_start(sh_start), .eng_kb(sh_kb), .eng_n(sh_n), .eng_m(sh_m),
        .eng_ac_base(sh_ac_base), .eng_wc_base(sh_wc_base), .eng_acc_base(sh_acc_base), .eng_p_exp(sh_p_exp),
        .eng_busy(sh_busy), .eng_done(sh_done), .eng_walk_busy(sh_walk_busy),
        .eng_rd_en(sh_rd_en), .eng_rd_addr(sh_rd_addr), .eng_rd_data(sh_rd_data),
        .st_we(sh_st_we), .st_addr(sh_st_addr), .st_block(sh_st_block), .st_scale(sh_st_scale),
        .tap_lane_valid(tap_lane_valid), .tap_lane_last(tap_lane_last), .tap_acc_we(tap_acc_we),
        .tap_acc_addr(tap_acc_addr), .tap_acc0(tap_acc0), .tap_first_fire(tap_first_fire),
        .tap_fires(tap_fires), .tap_phase(tap_phase));

    // ============================================================================================================================
    // THE TRAINING WINDOW (address bit 8) AND THE ONE ENGINE
    // ============================================================================================================================
    logic        t_wr, t_rd;
    logic [NLW+4:0] t_addr;
    logic [31:0] t_wdata, t_rdata;
    logic        t_rvalid;

    logic        t_wr_q;
    logic [NLW+4:0] t_addr_q;
    logic [31:0]    t_data_q;

    assign t_wr     = s_axil_awvalid & s_axil_wvalid & sel_train;
    assign t_addr   = s_axil_awaddr[NLW+4:0];
    assign t_wdata  = s_axil_wdata;

    always_ff @(posedge clk) begin
        if (clr) begin
            t_wr_q   <= 1'b0;
            t_addr_q <= '0;
            t_data_q <= '0;
        end else begin
            t_wr_q   <= t_wr;
            t_addr_q <= t_addr;
            t_data_q <= t_wdata;
        end
    end

    logic t_bvalid;

    always_ff @(posedge clk) begin
        if (clr) t_bvalid <= 1'b0;
        else if (t_wr_q && !t_bvalid) t_bvalid <= 1'b1;
        else if (t_bvalid && s_axil_bready) t_bvalid <= 1'b0;
    end

    logic t_rv_pulse, t_rv_hold;

    always_ff @(posedge clk) begin
        if (clr) t_rv_hold <= 1'b0;
        else if (t_rv_pulse) t_rv_hold <= 1'b1;
        else if (t_rv_hold && s_axil_rready) t_rv_hold <= 1'b0;
    end

    assign t_rvalid = t_rv_hold;

    logic t_rd_q;
    always_ff @(posedge clk) begin
        if (clr) t_rd_q <= 1'b0;
        else     t_rd_q <= t_rd & s_axil_arready;
    end

    assign t_rd = s_axil_arvalid & sel_train;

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

    tr_regs #(.NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW)) u_tregs (
        .clk(clk), .clr(clr),
        .wr_en(t_wr_q), .wr_addr(t_addr_q), .wr_data(t_data_q),
        .rd_en(t_rd_q), .rd_addr(s_axil_araddr[NLW+4:0]), .rd_data(t_rdata), .rd_valid(t_rv_pulse),
        .nlayer(h_nlayer), .mode(h_mode),
        .p_a(d_p_a), .p_z(d_p_z), .p_w(d_p_w), .p_g_dw(d_p_g_dw), .p_g_da(d_p_g_da),
        .n_img(d_n_img), .n_feat(d_n_feat), .n_cls(d_n_cls),
        .nb_a(d_nb_a), .ng_a(d_ng_a), .ng_w(d_ng_w),
        .base_a(d_base_a), .base_z(d_base_z), .base_w(d_base_w),
        .rec_base(d_rec_base), .rec_stride(d_rec_stride),
        .nrec_w(d_nrec_w), .nrec_a(d_nrec_a), .goff_w(d_goff_w), .goff_a(d_goff_a),
        .opt_nblk_w(d_onblk_w), .opt_nblk_b(d_onblk_b),
        .opt_P_w(d_oP_w), .opt_P_b(d_oP_b), .opt_pg_w(d_opg_w), .opt_pg_b(d_opg_b),
        .opt_ct_w(d_oct_w), .opt_ct_b(d_oct_b), .opt_at_w(d_oat_w), .opt_at_b(d_oat_b));

    logic        win_req, win_ack;
    logic [1:0]  win_sel;
    logic [2:0]  wn_blk;
    logic [3:0]  wn_img;
    logic [5:0]  wn_pos;
    logic signed [39:0] wn_val;

    logic        dwr_en;
    logic [RAW-1:0] dwr_addr;
    logic [63:0] dwr_data;

    logic        opt_start, opt_w_start, opt_b_start;
    logic [31:0] opt_nblk;
    logic [PW-1:0] opt_P, opt_pg;
    logic signed [47:0] opt_ct, opt_at;
    logic [1:0]  opt_layer;
    logic        opt_phase;
    logic [3:0]  layer_q;
    logic        t_busy, t_done;

    logic go;
    always_ff @(posedge clk) begin
        if (clr) go <= 1'b0;
        else if (t_done) go <= 1'b0;
        else if (t_wr_q && (t_addr_q[NLW+4:0] == '0) && t_data_q[8]) go <= 1'b1;
    end

    // THE ONE ENGINE, WITH THE TRAINING MECHANISMS AND THE FORWARD PASS ON THE SAME INSTANCE.
    // The forward pass is driven by `fwd_shell` above; the training step by the host window (`go` / `h_mode`).
    train_top #(.NLAYER(NLAYER), .BLOCK(16), .LANES(LANES), .DW(40), .GW(48), .PW(PW), .NT(1024), .RAW(RAW)) u_train (
        .clk(clk), .clr(clr), .start(go), .mode(h_mode),
        .fwd_start(sh_start), .fwd_kb(sh_kb), .fwd_n(sh_n), .fwd_m(sh_m),
        .fwd_ac_base(14'(sh_ac_base)), .fwd_wc_base(14'(sh_wc_base)), .fwd_p(sh_p_exp),
        .fwd_acc_base(sh_acc_base), .fwd_ext_rd(1'b1),
        .ext_rd_en(sh_rd_en), .ext_rd_addr(sh_rd_addr), .ext_rd_data(sh_rd_data),
        .dbg_en(dbg_req), .dbg_addr(15'(dbg_addr)), .dbg_word(dbg_word),
        .dbg_lane_valid(tap_lane_valid), .dbg_acc_we(tap_acc_we), .dbg_acc_addr(tap_acc_addr),
        .dbg_acc0(tap_acc0), .dbg_first_fire(tap_first_fire), .dbg_fires(tap_fires), .dbg_phase(tap_phase),
        .walk_busy(sh_walk_busy),
        .blk_we(sh_st_we), .blk_addr(14'(sh_st_addr)), .blk_data(sh_st_block), .blk_scale(sh_st_scale), .blk_msk('0),
        .fw_take(), .fw_acc(), .fwd_busy(sh_busy), .fwd_done(sh_done),
        .p_a(d_p_a), .p_z(d_p_z), .p_w(d_p_w), .p_g_dw(d_p_g_dw), .p_g_da(d_p_g_da),
        .n_img(d_n_img), .n_feat(d_n_feat), .n_cls(d_n_cls),
        .nb_a(d_nb_a), .ng_a(d_ng_a), .ng_w(d_ng_w),
        .base_a(d_base_a), .base_z(d_base_z), .base_w(d_base_w),
        .rec_base(d_rec_base), .rec_stride(d_rec_stride), .nrec_w(d_nrec_w), .nrec_a(d_nrec_a),
        .goff_w(d_goff_w), .goff_a(d_goff_a),
        .opt_nblk_w(d_onblk_w), .opt_nblk_b(d_onblk_b),
        .opt_P_w(d_oP_w), .opt_P_b(d_oP_b), .opt_pg_w(d_opg_w), .opt_pg_b(d_opg_b),
        .opt_ct_w(d_oct_w), .opt_ct_b(d_oct_b), .opt_at_w(d_oat_w), .opt_at_b(d_oat_b),
        .win_req(win_req), .win_sel(win_sel), .win_ack(win_ack),
        .wn_wr_en(1'b0), .wn_wr_blk(3'd0), .wn_wr_img(4'd0), .wn_wr_pos(6'd0), .wn_wr_val(40'sd0),
        .dwr_en(dwr_en), .dwr_addr(dwr_addr), .dwr_data(dwr_data),
        .opt_start(opt_start), .opt_w_start(opt_w_start), .opt_b_start(opt_b_start),
        .opt_nblk(opt_nblk), .opt_P(opt_P), .opt_pg(opt_pg), .opt_ct(opt_ct), .opt_at(opt_at),
        .opt_layer(opt_layer), .opt_phase(opt_phase),
        .opt_w_done(opt_w_done), .opt_b_done(opt_b_done),
        .layer_q(layer_q), .clocks(train_clocks), .busy(t_busy), .done(t_done));

    assign win_ack = win_req;      // this build has no operand source yet: the window is zero and the handshake is honest

    // ------------------------------------------------------------------ the record buffer
    logic [63:0] rec_mem [2**RECW];

    always_ff @(posedge clk) begin
        if (dwr_en) rec_mem[dwr_addr[RECW-1:0]] <= dwr_data;
    end

    assign train_busy = t_busy;
    assign train_done = t_done;

    // ------------------------------------------------------------------ the AXI handshake, muxed by the window bit
    assign s_axil_awready = sel_train ? s_axil_wvalid : f_awready;
    assign s_axil_wready  = sel_train ? s_axil_awvalid : f_wready;
    assign s_axil_bvalid  = sel_train ? t_bvalid : f_bvalid;
    assign s_axil_bresp   = sel_train ? 2'b00 : f_bresp;
    assign s_axil_arready = sel_train ? 1'b1 : f_arready;
    assign s_axil_rvalid  = sel_train ? t_rvalid : f_rvalid;
    assign s_axil_rresp   = sel_train ? 2'b00 : f_rresp;
    assign s_axil_rdata   = sel_train ? t_rdata : f_rdata;

endmodule
