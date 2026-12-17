`timescale 1ns/1ps

// store_project: the store moved by the step and put back on the FP4 grid. `fixp_train.store_project`, verbatim.
//
//     target = decode_store(wc, ws, P) - dw              dw is the step already at P, so its shift is nought
//     codes, scale = encode_blocks_sr(target.T, P, rng, "nearest")
//     err    = target - decode_store(codes, scale, P)    e, at the point, for `inject`
//
// THIS MODULE CONTAINS NO ARITHMETIC. It is a sequencer over six blocks that already pass their own benches: one
// `decode_at_p` used twice, sixteen `store_step`, one `amax16p` and one `enc_block` with its stochastic draw. That is the
// point of the block: `store_project` is four Python functions and every one of them already ran on silicon before this
// file existed. The only new thing here is the order they run in and the handshakes between them.
//
// `store_step` IS PER ELEMENT AND NOT PER BLOCK — its ports are scalars, one `stored` and one `step_v` — so this file
// instantiates sixteen of them, and the sixteen answer in the same two clocks. The alternative, one instance used
// sixteen times, costs thirty clocks a block for no saving in logic that matters.
//
// THE DRAW IS `enc_block`'s OWN, `STOCH` and `seed_bus`, which is ADR-035 and the L6d rung of the ladder. A stochastic
// payload cannot be bit-identical to numpy's generator by construction; its equivalence is statistical and it was
// measured by `tb_enc_sr` and by the L6d rung. This bench runs it with the draw OFF — the `nearest` payload — and
// proves the datapath around the draw bit for bit, which is where the constants live.
//
// THE MAXIMUM ARRIVES ON A PORT. `amax16p` takes all sixteen values in one group, so the block's maximum is final three
// clocks later, and `enc_block` gets it with `amax_ok` already high, exactly as `tile_encode` feeds it.

module store_project
  import fpg4_pkg::*;
#(
    parameter int unsigned N      = 16,
    parameter int unsigned PW     = 7,
    parameter int unsigned WW     = 8,
    parameter int unsigned QUNITS = 2,
    parameter bit          STOCH  = 1'b0
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  start,
    input  logic [PW-1:0]         P,
    input  logic [WW-1:0]         ws,             // the OLD scale code of this block
    input  logic [3:0]            code[N],        // the OLD payload codes
    input  logic signed [63:0]    dw[N],          // the step, already at P
    input  logic [16*QUNITS-1:0]  seed_bus,

    output logic [3:0]            new_code[N],
    output logic [WW-1:0]         new_ws,
    output logic signed [63:0]    target[N],
    output logic signed [63:0]    err[N],
    output logic                  clip,
    output logic                  busy,
    output logic                  done
);

    typedef enum logic [2:0] {S_IDLE, S_DEC1, S_SUB1, S_AMAX, S_ENC, S_DEC2, S_ERR} state_e;
    state_e st;

    logic [PW-1:0]      P_q;
    logic [WW-1:0]      ws_q;
    logic [3:0]         code_q[N];
    logic signed [ACC_W-1:0] dw_q[N];   // the step is at most 46 bits: `check_bits("the store target", target, 46)`

    // ---------------------------------------------------------------- the one decoder, used twice
    logic               dec_en, dec_valid;
    logic signed [47:0] dec_v[N];
    logic [WW-1:0]      ws_sel;
    logic [3:0]         code_sel[N];
    logic               enc_done;
    logic [3:0]         enc_p[N];
    logic [WW-1:0]      enc_scale;

    // THE DECODE FIRES ONE CLOCK AFTER THE LATCH, NOT ON IT. Firing it on the clock `start` is sampled means it reads
    // `ws_q` and `code_q` BEFORE they hold this block: the first version decoded the previous block's codes and every
    // answer was nought. `S_DEC1` exists for that one clock and nothing else.
    assign dec_en = (st == S_DEC1) || ((st == S_ENC) && enc_done);
    assign ws_sel = (st == S_ENC) ? enc_scale : ws_q;
    for (genvar i = 0; i < N; i++) assign code_sel[i] = (st == S_ENC) ? enc_p[i] : code_q[i];

    decode_at_p #(.N(N), .PW(PW), .WW(WW)) u_dec (
        .clk(clk), .clr(clr), .en(dec_en), .P(P_q), .ws(ws_sel), .code(code_sel),
        .v(dec_v), .valid(dec_valid));

    // ---------------------------------------------------------------- the two subtractions, sixteen of each
    logic                    sub1_start, sub2_start;
    logic                    s1_valid[N], s2_valid[N];
    logic signed [ACC_W-1:0] tgt[N], err_c[N];
    logic signed [ACC_W-1:0] dec_narrow[N], tgt_narrow[N], dw_narrow[N];

    for (genvar i = 0; i < N; i++) begin
        assign dec_narrow[i] = ACC_W'(dec_v[i]);
        assign tgt_narrow[i] = tgt[i];
        assign dw_narrow[i]  = dw_q[i];
    end

    assign sub1_start = (st == S_SUB1) && dec_valid;
    assign sub2_start = (st == S_DEC2) && dec_valid;

    for (genvar i = 0; i < N; i++) begin : g_sub1
        store_step u_s1 (
            .clk(clk), .clr(clr), .start(sub1_start),
            .stored(dec_narrow[i]), .step_v(dw_narrow[i]), .sh(9'sd0), .stored_new('0), .want_err(1'b0),
            .target(tgt[i]), .err(), .valid(s1_valid[i]), .clamped(), .sat_target(), .sat_err(),
            .saturations(), .elements());
    end
    // THE SUBTRACTION TAKES TWO CLOCKS AND THE BENCH MUST READ ITS OWN VALID, not a state that expects one. The first
    // version advanced the sequencer on the next clock, latched a target before the subtractor had answered, and sent
    // the block maximum an unregistered copy of the old store.
    logic s1_any;
    always_comb begin
        s1_any = 1'b0;
        for (int i = 0; i < N; i++) if (s1_valid[i]) s1_any = 1'b1;
    end

    for (genvar i = 0; i < N; i++) begin : g_sub2
        store_step u_s2 (
            .clk(clk), .clr(clr), .start(sub2_start),
            .stored(tgt_narrow[i]), .step_v('0), .sh(9'sd0), .stored_new(dec_narrow[i]), .want_err(1'b1),
            .target(), .err(err_c[i]), .valid(s2_valid[i]), .clamped(), .sat_target(), .sat_err(),
            .saturations(), .elements());
    end
    logic s2_any;
    always_comb begin
        s2_any = 1'b0;
        for (int i = 0; i < N; i++) if (s2_valid[i]) s2_any = 1'b1;
    end

    // ---------------------------------------------------------------- the block maximum
    logic             amax_start, amax_done;
    logic [ACC_W-1:0] amax_mag;

    assign amax_start = (st == S_SUB1) && s1_any;

    amax16p #(.UNITS(N)) u_amax (
        .clk(clk), .clr(clr), .start(amax_start), .in_valid(amax_start), .in_last(amax_start),
        .v(tgt), .mag(amax_mag), .done(amax_done), .mag_now_o());

    // ---------------------------------------------------------------- the encoder
    logic                    enc_start;
    logic                    enc_clip, enc_nan, enc_take;
    logic signed [ACC_W-1:0] enc_v[N];
    logic                    enc_vs[N];

    assign enc_start = (st == S_AMAX) && amax_done;
    for (genvar i = 0; i < N; i++) begin
        assign enc_v[i]  = (tgt[i] < 0) ? -tgt[i] : tgt[i];
        assign enc_vs[i] = (tgt[i] < 0);
    end

    enc_block #(.QUNITS(QUNITS), .STOCH(STOCH)) u_enc (
        .clk(clk), .clr(clr), .seed_bus(seed_bus), .p_exp(9'(P_q)), .start(enc_start), .up(1'b0),
        .v(enc_v), .vs(enc_vs), .amax(ACC_W'(amax_mag)), .amax_ok(1'b1), .amax_take(enc_take),
        .p(enc_p), .scale(enc_scale), .clip(enc_clip), .nan(enc_nan), .done(enc_done), .draw_dbg());

    // ---------------------------------------------------------------- the sequence
    assign busy = (st != S_IDLE);
    assign done = (st == S_ERR) && s2_any;
    // the outputs a run acts on belong to the run: `target` and `err` are the subtractors' own registers, live while the
    // sequencer is in the state that produced them
    for (genvar i = 0; i < N; i++) begin
        assign target[i] = 64'(tgt[i]);
        assign err[i]    = 64'(err_c[i]);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st       <= S_IDLE;
            P_q      <= '0;
            ws_q     <= '0;
            clip     <= 1'b0;
            new_ws   <= '0;
            for (int i = 0; i < N; i++) begin
                code_q[i]   <= '0;
                dw_q[i]     <= '0;
                new_code[i] <= '0;
            end
        end else begin
            // the outputs of a stage are latched on the clock its consumer starts, so each one is a measurement
            case (st)
                S_IDLE: if (start) begin
                    P_q  <= P;
                    ws_q <= ws;
                    for (int i = 0; i < N; i++) begin
                        code_q[i] <= code[i];
                        dw_q[i]   <= ACC_W'(dw[i]);
                    end
                    st <= S_DEC1;
                end
                S_DEC1: st <= S_SUB1;
                S_SUB1: if (s1_any) st <= S_AMAX;
                S_AMAX: if (amax_done) st <= S_ENC;
                S_ENC:  if (enc_done) st <= S_DEC2;
                S_DEC2: st <= S_ERR;
                S_ERR:  if (s2_any) st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
            if (st == S_ENC && enc_done) begin
                for (int i = 0; i < N; i++) new_code[i] <= enc_p[i];
                new_ws <= enc_scale;
                clip   <= enc_clip;
            end
        end
    end

endmodule
