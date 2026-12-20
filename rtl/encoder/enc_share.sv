`timescale 1ns/1ps

// enc_share.sv
//
// ONE ENCODER AND ONE MAXIMUM UNIT, SHARED BY THE TWO PATHS THAT USE THEM.
//
// The streaming read-out path (`fwd_shell`'s collector) and the training stage (`tile_encode`) both turn sixteen values
// into one FPG4 block: the block's scale comes from the largest magnitude, and the sixteen payload codes come from the
// values and the scale. Before this block each path had its own `enc_block` (1,525 and 1,521 LUT) and its own
// `amax16p` (538 each). The two paths never run in the same clock because the one engine is busy with one of them at a
// time, so one of each serves both.
//
// `sel_train` picks the training side. The top drives it with the training step's `busy`: the streaming path runs while
// the training sequencer is idle, and the training step runs while the streaming path offers nothing.
//
// THE STROBES ARE GATED BY THE SIDE THAT OWNS THEM. `done`, `amax_take` and the maximum's `done` are ANDed with the
// selecting side, so an inactive side never sees the other side's strobe. The data outputs fan out to both, and a
// receiver reads them only on its own strobe.
//
// THE CLEARS KEEP THEIR OLD MEANING. The shared `clr` clears both paths. The streaming side also has its own clear
// `s_clr` (the register file's engine clear), and its maximum unit holds the collector's own clear `s_max_clr`, so a
// block aborted by disabling the encoder resets the maximum pipeline exactly as it did when the unit lived inside the
// collector.
//
// COST AFTER THE SHARE (from the synthesis map): one `enc_block` and one `amax16p` instead of two of each, plus the
// input muxes.

module enc_share
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT    = SCALE_UE6M2,
    parameter int unsigned LANES = BLOCK,   // values per block, sixteen
    parameter int unsigned QUNITS = 2,      // payload units inside enc_block
    parameter int unsigned UNITS = 4,       // values per group of the maximum unit
    parameter bit          STOCH = 1'b0,    // 1 = stochastic rounding on the training side
    parameter bit          HAS_AUX = 1'b0   // third encoder source bank for the aux microengine
)(
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     s_clr,
    input  logic                     s_max_clr,
    input  logic                     sel_train,
    input  logic [16*QUNITS-1:0]     seed_back,   // backward stream LFSR seeds
    input  logic [16*QUNITS-1:0]     seed_store,  // store stream LFSR seeds
    input  logic                     seed_load,   // one clock: load both LFSR states
    input  logic                     store_sel,   // 1 = aux/store phase uses the store seed

    // ---- the streaming side: `fwd_shell`'s collector and its encoder connection
    input  logic signed [8:0]        s_p_exp,
    input  logic                     s_start,
    input  logic                     s_up,
    input  logic signed [ACC_W-1:0]  s_v[LANES],
    input  logic                     s_vs[LANES],
    input  logic signed [ACC_W-1:0]  s_amax,
    input  logic                     s_amax_ok,
    output logic                     s_amax_take,
    output payload_t                 s_p[LANES],
    output scale_t                   s_scale,
    output logic                     s_clip,
    output logic                     s_done,
    input  logic                     s_max_start,
    input  logic                     s_max_valid,
    input  logic                     s_max_last,
    input  logic signed [ACC_W-1:0]  s_max_v[UNITS],
    output logic signed [ACC_W-1:0]  s_amax_mag,
    output logic                     s_amax_done,

    // ---- the training side: `tile_encode`
    input  logic signed [8:0]        t_p_exp,
    input  logic                     t_start,
    input  logic                     t_up,
    input  logic signed [ACC_W-1:0]  t_v[LANES],
    input  logic                     t_vs[LANES],
    input  logic signed [ACC_W-1:0]  a_v[LANES],   // aux source bank (HAS_AUX)
    input  logic                     a_vs[LANES],
    input  logic                     sel_aux,      // aux owns the encoder block
    input  logic signed [ACC_W-1:0]  a_amax,       // aux maximum (HAS_AUX)
    input  logic signed [ACC_W-1:0]  t_amax,
    input  logic                     t_amax_ok,
    output payload_t                 t_p[LANES],
    output scale_t                   t_scale,
    output logic                     t_clip,
    output logic                     t_done,
    input  logic                     t_max_start,
    input  logic                     t_max_valid,
    input  logic                     t_max_last,
    input  logic signed [ACC_W-1:0]  t_max_v[UNITS],
    output logic signed [ACC_W-1:0]  t_amax_mag,
    output logic                     t_amax_done,
    // |v| of the currently selected maximum-unit group. The collector and the
    // tile encoder both need this magnitude for the same group they send to
    // the maximum unit; sharing these four mag48 units saves 576 LUT.
    output logic signed [ACC_W-1:0]  max_mag_now[UNITS]
);

    // ------------------------------------------------------------------ the encoder's inputs, one side selected
    logic signed [8:0]       p_exp_m;
    logic                    start_m, up_m;
    payload_t                p_w[LANES];
    scale_t                  scale_w;
    logic                    clip_w, done_w, amax_take_w;

    always_comb begin
        p_exp_m   = sel_train ? t_p_exp   : s_p_exp;
        start_m   = sel_train ? t_start   : s_start;
        up_m      = sel_train ? t_up      : s_up;
    end

    enc_block_dual #(.FMT(FMT), .LANES(LANES), .QUNITS(QUNITS), .STOCH(STOCH), .STEP(1), .HAS_AUX(HAS_AUX)) u_enc (
        .clk(clk), .clr(clr | s_clr),
        .seed_bus(seed_back), .seed_bus2(seed_store), .seed_load(seed_load), .store_sel(store_sel),
        .p_exp(p_exp_m), .start(start_m), .up(up_m),
        .sel_train(sel_train),
        .s_v(s_v), .s_vs(s_vs), .t_v(t_v), .t_vs(t_vs),
        .a_v(a_v), .a_vs(a_vs), .sel_aux(sel_aux), .a_amax(a_amax),
        .s_amax(s_amax), .t_amax(t_amax), .s_amax_ok(s_amax_ok), .t_amax_ok(t_amax_ok),
        .amax_take(amax_take_w),
        .p(p_w), .scale(scale_w), .clip(clip_w), .nan(), .done(done_w), .draw_dbg());

    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            s_p[k] = p_w[k];
            t_p[k] = p_w[k];
        end
    end

    assign s_scale     = scale_w;
    assign t_scale     = scale_w;
    assign s_clip      = clip_w;
    assign t_clip      = clip_w;
    assign s_done      = done_w && !sel_train;
    assign t_done      = done_w &&  sel_train;
    assign s_amax_take = amax_take_w && !sel_train;

    // ------------------------------------------------------------------ the maximum unit, one side selected
    logic                    max_start_m, max_valid_m, max_last_m;
    logic signed [ACC_W-1:0] max_v_m[UNITS];
    logic [ACC_W-1:0]        max_mag_w;
    logic                    max_done_w;

    always_comb begin
        max_start_m = sel_train ? t_max_start : s_max_start;
        max_valid_m = sel_train ? t_max_valid : s_max_valid;
        max_last_m  = sel_train ? t_max_last  : s_max_last;
        for (int k = 0; k < UNITS; k++) max_v_m[k] = sel_train ? t_max_v[k] : s_max_v[k];
    end

    logic [ACC_W-1:0] max_mag_now_w[UNITS];
    amax16p #(.UNITS(UNITS)) u_amax (
        .clk(clk), .clr(clr | (s_max_clr & ~sel_train)),
        .start(max_start_m), .in_valid(max_valid_m), .in_last(max_last_m),
        .v(max_v_m), .mag_now_o(max_mag_now_w), .mag(max_mag_w), .done(max_done_w));
    always_comb for (int k = 0; k < UNITS; k++) max_mag_now[k] = $signed(max_mag_now_w[k]);

    assign s_amax_mag  = $signed(max_mag_w);
    assign t_amax_mag  = $signed(max_mag_w);
    assign s_amax_done = max_done_w && !sel_train;
    assign t_amax_done = max_done_w &&  sel_train;

endmodule
