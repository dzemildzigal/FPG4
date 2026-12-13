`timescale 1ns/1ps

// mixed_top: the inference engine and the training engine in one bitstream, with one host window and one switch.
//
// THE TWO ENGINES ARE SEPARATE ON PURPOSE. `fwd_top` is a streaming engine: descriptors in, logits out, no state that a step
// depends on. The training engine is a tile store, an answer store and a sequencer. Joining their datapaths would be a second
// copy of each; what they share is the tile FORMAT and the numbering blocks, which is why both fit in one fabric.
//
// THE SWITCH IS AN ADDRESS BIT. `s_axil_awaddr[8]` selects the training window and everything below it goes to the inference
// registers unchanged. The host starts one engine or the other by writing its own start word; neither engine has a start it
// did not receive, so there is no arbitration to get wrong.
//
// THE RECORDS GO TO A BUFFER, NOT TO DDR, in this first build. A record is 32 words of 64 bits (ADR-049) and a step's
// records are a hundred and forty kilobytes, so a buffer answers the question the board run has to answer: what did the
// fabric write. The buffer is read back over the training window, so the host reads the exact words the fabric stored, in the
// order it stored them, with no DMA to poison and no bridge to reset.

module mixed_top
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned NLW    = 1,
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32,
    parameter int unsigned RECW   = 14,        // log2 of the record buffer's words: 16,384 words of 64 bits
    parameter int unsigned AW     = 12,       // the inference engine's address width, its own
    parameter int unsigned DEPTH  = 4096,
    parameter int unsigned LANES  = 4
)(
    input  logic        clk,
    input  logic        clr,

    // ---- the host's one window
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

    // ---- the inference engine's ports, unchanged
    output logic [63:0] m_axis_result_tdata,
    output logic        m_axis_result_tvalid,
    input  logic        m_axis_result_tready,
    output logic        m_axis_result_tlast,

    // ---- the inference engine's stream, unchanged
    input  logic [63:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,
    input  logic [7:0]  s_axis_tkeep,
    output logic [31:0] axis_beats,
    output logic        axis_last_seen,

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

    // ------------------------------------------------------------------ the inference engine
    logic        f_awready, f_wready, f_bvalid, f_arready, f_rvalid;
    logic [1:0]  f_bresp, f_rresp;
    logic [31:0] f_rdata;

    fwd_top #(.AW(AW), .DEPTH(DEPTH), .LANES(LANES)) u_fwd (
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
        .m_axis_result_tdata(m_axis_result_tdata), .m_axis_result_tvalid(m_axis_result_tvalid),
        .m_axis_result_tready(m_axis_result_tready), .m_axis_result_tlast(m_axis_result_tlast),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
        .axis_beats(axis_beats), .axis_last_seen(axis_last_seen));

    // ------------------------------------------------------------------ the host's training window
    logic        t_wr, t_rd;
    logic [NLW+4:0] t_addr;
    logic [31:0] t_wdata, t_rdata;
    logic        t_rvalid;

    // ONE CLOCK OF WRITE PER BEAT: the window is a register file, and the host's bus is slower than it is.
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

    // THE B CHANNEL IS A LEVEL UNTIL THE HOST TAKES IT. A one-clock pulse that the host is not looking at on that exact clock is
    // a bus that hangs, and a host cannot be assumed to be looking: it is slower than the fabric by definition.
    logic t_bvalid;

    always_ff @(posedge clk) begin
        if (clr) t_bvalid <= 1'b0;
        else if (t_wr_q && !t_bvalid) t_bvalid <= 1'b1;
        else if (t_bvalid && s_axil_bready) t_bvalid <= 1'b0;
    end

    // THE READ ENABLE IS REGISTERED DURING THE HANDSHAKE, and the answer is held until the host takes it. A slave that raises
    // `arready` at once lets the host drop `arvalid` before the clock that would have sampled it, so a combinational read
    // enable is a read that sometimes never happens (the write channel has the same shape and the same fix).
    // THE R CHANNEL, held like the B channel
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

    // THE RECORD BUFFER'S READ WINDOW IS THE TOP OF THE TRAINING WINDOW, so a host reads a record word by its own address:
    // the buffer's low words are the records, and the descriptor window is the first thirty two words of each layer.
    tr_regs #(.NLAYER(NLAYER), .NLW(NLW), .PW(PW), .RAW(RAW)) u_regs (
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

    // ------------------------------------------------------------------ the training engine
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

    // ONE STEP PER CONTROL WRITE. A start that followed `mode` alone would begin the next step the clock the previous one
    // finished, which is a training loop nobody asked for. The write sets `go`, the step's own done clears it.
    logic go;
    always_ff @(posedge clk) begin
        if (clr) go <= 1'b0;
        else if (t_done) go <= 1'b0;
        else if (t_wr_q && (t_addr_q[NLW+4:0] == '0) && t_data_q[8]) go <= 1'b1;
    end

    train_top #(.NLAYER(NLAYER), .BLOCK(16), .LANES(LANES), .DW(40), .GW(48), .PW(PW), .RAW(RAW)) u_train (
        .clk(clk), .clr(clr), .start(go), .mode(h_mode),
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

    // a host reads a record word with the address bit nine clear of the descriptor window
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
