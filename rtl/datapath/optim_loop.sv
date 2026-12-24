`timescale 1ns/1ps

// optim_loop: one block's whole optimizer pass, in `fixp_train.train_step`'s order. This is the layer loop.
//
// THE PYTHON THIS REPRODUCES, line for line, with nothing added and nothing left out:
//
//     eg  = pg - off
//     S,  ec      = m_ema(mm, me, g, eg)                    m = b1 m + (1 - b1) g, as a wide block sum
//     vm, ve      = v_ema(vm, ve, g, eg)                    v = b2 v + (1 - b2) g^2, per element
//     Sd, ed, hot = adam_delta(S, ec, vm, ve, ct, P)         CT_t m / sqrt(v), with the block's exponent
//     dw          = step_at((Sd, ed), P)                     the step in the store's own units
//     wc, ws, e   = store_project(wc, ws, dw, P, rng)        the store moved, re-gridded, and the error
//     S,  ec, np  = inject(S, ec, vm, ve, e, P, at, ws_new)  the error into the momentum, ADR-036
//     mm, me      = bfp_round(S, ec, m_bits)                 the momentum stored at 16 bits, one exponent per block
//     vm, ve      = v_store_r6(vm, ve)                       the second moment stored as r on the 6-bit grid
//
// EVERY BLOCK HERE PASSES ITS OWN BENCH. This file adds the order and the latencies between them, and nothing else. The
// order is the reference's and it matters in two places: `adam_delta` reads the NEW v, because `v_ema` ran before it;
// and `inject` reads the NEW scale code, because `store_project` ran before it.
//
// THE FIVE THINGS THE REFERENCE STORES AND THIS FILE RETURNS: the new store codes and scales, the stored momentum, the
// stored second moment, and the counters that must never be silent — the eps clamp, the step window, the injection
// guard, and the encoder's clip count.

module optim_loop
  import fpg4_pkg::*;
#(
    parameter int unsigned N       = 16,
    parameter int unsigned MW      = 16,     // the stored momentum's mantissa, `cfg["m_bits"]`
    parameter int unsigned VW      = 40,
    parameter int unsigned EW      = 11,
    parameter int unsigned GW      = 48,
    parameter int unsigned PW      = 7,
    parameter int unsigned WW      = 8,
    parameter int unsigned AW      = 48,
    parameter int unsigned QUNITS  = 2,
    parameter bit          STOCH   = 1'b0,
    parameter bit          R6      = 1'b1,
    parameter bit          BIAS    = 1'b0     // the bias column: the same chain with no store and no injection
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  start,
    input  logic [PW-1:0]         P,             // the layer's point
    input  logic [PW-1:0]         pg,            // the gradient's point
    input  logic signed [AW-1:0]  ct,
    input  logic signed [AW-1:0]  at,
    input  logic signed [EW-1:0]  me,            // the stored momentum's block exponent
    input  logic signed [MW-1:0]  mm[N],         // the stored momentum
    input  logic signed [EW-1:0]  ve_i[N],       // the stored second moment
    input  logic        [VW-1:0]  vm_i[N],
    input  logic signed [GW-1:0]  g[N],          // the gradient at `pg`
    input  logic [WW-1:0]         ws,            // the OLD scale code of this block
    input  logic [3:0]            wc[N],         // the OLD payload codes
    input  logic [16*QUNITS-1:0]  seed_bus,

    output logic signed [MW-1:0]  mm_o[N],       // the new stored momentum
    output logic signed [EW-1:0]  me_o,
    output logic signed [EW-1:0]  ve_o[N],       // the new stored second moment
    output logic        [VW-1:0]  vm_o[N],
    output logic [WW-1:0]         ws_o,          // the store's new scale code
    output logic [3:0]            wc_o[N],       // and its new payload codes
    output logic signed [63:0]    dw_o[N],       // the step, at P
    output logic signed [63:0]    err_o[N],      // the store's error, at P
    output logic [4:0]            hot_o,         // rows the eps clamp moved
    output logic [5:0]            clip_o,        // rows the step window moved
    output logic [4:0]            inj_o,         // errors the injection guard moved
    output logic                  enc_clip_o,    // values the block scale could not hold
    output logic                  busy,
    output logic                  done
);

    typedef enum logic [3:0] {S_IDLE, S_MV, S_TAKE, S_ADAM, S_STEP, S_STORE, S_INJ, S_BFR, S_VST, S_DONE} state_e;
    state_e st;

    // ONE-CYCLE START PULSES. `adam_delta` and `inject` hold a free-running pipeline behind a level enable. A level
    // held until `valid` feeds the same block into the pipeline on every clock and leaves residual valid pulses for
    // the next call to read. The flag sends one pulse on the first clock of the state, so one block enters the
    // pipeline and the pipeline is empty when the next block starts.
    logic adam_sent, inj_sent;
    always_ff @(posedge clk) begin
        if (clr) begin
            adam_sent <= 1'b0;
            inj_sent  <= 1'b0;
        end else begin
            if (st != S_ADAM) adam_sent <= 1'b0;
            else if (!adam_sent) adam_sent <= 1'b1;
            if (st != S_INJ) inj_sent <= 1'b0;
            else if (!inj_sent) inj_sent <= 1'b1;
        end
    end

    logic [PW-1:0]        P_q, pg_q;
    logic signed [AW-1:0] ct_q, at_q;
    logic [WW-1:0]        ws_q;
    logic [3:0]           wc_q[N];
    logic signed [MW-1:0] mm_q[N];
    logic signed [EW-1:0] me_q;

    // ---------------------------------------------------------------- the two moments
    logic                    m_valid, v_valid;
    logic signed [63:0]      S[N];
    logic signed [EW-1:0]    ec;
    logic        [VW-1:0]    vm_new[N];
    logic signed [EW-1:0]    ve_new[N];

    m_ema #(.N(N), .MW(MW), .GW(GW), .EW(EW)) u_m (
        .clk(clk), .clr(clr), .blk_en(st == S_MV), .me(me_q), .g_exp(EW'(pg_q) - EW'(68)),
        .m_vec(mm_q), .g_vec(g), .sum_vec(S), .ec(ec), .valid(m_valid));

    v_ema #(.N(N), .VW(VW), .GW(GW), .EW(EW)) u_v (
        .clk(clk), .clr(clr), .vec_en(st == S_MV), .g_exp(EW'(pg_q) - EW'(68)),
        .vm(vm_i), .ve(ve_i), .g(g), .vm_out(vm_new), .ve_out(ve_new), .valid(v_valid));

    logic signed [63:0] S_q[N];
    logic signed [EW-1:0] ec_q, ve_q[N];
    logic        [VW-1:0] vm_q[N];

    // ---------------------------------------------------------------- the Adam step
    logic signed [63:0]    Sd[N];
    logic signed [EW-1:0]  ed;
    logic [4:0]            hot_n;
    logic [5:0]            clip_n;
    logic                  adam_valid;

    adam_delta #(.N(N), .VW(VW), .EW(EW)) u_adam (
        .clk(clk), .clr(clr), .blk_en(st == S_ADAM && !adam_sent), .ec(ec_q), .ct(40'(ct_q)),
        .vm(vm_q), .ve(ve_q), .S(S_q), .Sd(Sd), .eb(ed), .hot_n(hot_n), .clip_n(clip_n), .valid(adam_valid));

    // ---------------------------------------------------------------- the step, at the point
    logic signed [63:0] dw[N];
    logic               step_valid;
    logic signed [EW-1:0] ed_b[N];              // `step_at` takes the exponent per element: one block exponent, sixteen times
    for (genvar i = 0; i < N; i++) assign ed_b[i] = ed;

    step_at #(.N(N), .EW(EW), .PW(PW)) u_step (
        .clk(clk), .clr(clr), .en(st == S_STEP), .p_target(P_q), .ed(ed_b), .Sd(Sd),
        .dw(dw), .valid(step_valid));

    // ---------------------------------------------------------------- the store, moved and re-gridded
    logic [3:0]            wc_new[N];
    logic [WW-1:0]         ws_new;
    logic signed [63:0]    tgt[N], err[N];
    logic                  sp_clip, sp_busy, sp_done;

    store_project #(.N(N), .PW(PW), .WW(WW), .QUNITS(QUNITS), .STOCH(STOCH)) u_store (
        .clk(clk), .clr(clr), .start(st == S_STORE), .P(P_q), .ws(ws_q), .code(wc_q), .dw(dw),
        .seed_bus(seed_bus), .new_code(wc_new), .new_ws(ws_new), .target(tgt), .err(err),
        .clip(sp_clip), .busy(sp_busy), .done(sp_done));

    // ---------------------------------------------------------------- the error into the momentum
    logic signed [63:0] S2[N];
    logic signed [EW-1:0] ec2;
    logic [4:0] inj_n;
    logic       inj_valid;
    logic [WW-1:0] ws_b[N];                     // `inject` takes the NEW scale code per element, same value
    for (genvar i = 0; i < N; i++) assign ws_b[i] = ws_new;

    inject #(.N(N), .VW(VW), .EW(EW), .PW(PW), .WW(WW), .AW(AW)) u_inj (
        .clk(clk), .clr(clr), .blk_en(st == S_INJ && !inj_sent), .P(P_q), .at(at_q), .ws(ws_b),
        .ec(ec_q), .S(S_q), .err(err), .vm(vm_q), .ve(ve_q),
        .S2(S2), .ec2(ec2), .clip_n(inj_n), .valid(inj_valid));

    // ---------------------------------------------------------------- the bias path
    // THE BIAS COLUMN IS THE SAME CHAIN MINUS TWO STAGES. `train_step` moves a bias with Adam on a register at
    // accumulator width: no FP4 store to re-grid, so no `store_project` and no error to inject. Everything else is
    // identical, which is why it is a parameter and not a second module.
    logic signed [63:0]   S2_use[N];
    logic signed [EW-1:0] ec2_use;
    for (genvar i = 0; i < N; i++) assign S2_use[i] = BIAS ? S_q[i] : S2[i];
    assign ec2_use = BIAS ? ec_q : ec2;

    // ---------------------------------------------------------------- the two stored forms
    logic signed [39:0]   mm_new[N];            // `bfp_round` answers at forty bits, the widest a stored mantissa gets
    logic signed [EW-1:0] me_new;
    logic                 bfr_valid;

    bfp_round #(.N(N), .EW(EW)) u_bfr (
        .clk(clk), .clr(clr), .en(st == S_BFR), .mbits(7'(MW)), .ec(ec2_use), .S(S2_use),
        .mm(mm_new), .me(me_new), .valid(bfr_valid));

    logic        [VW-1:0] vm_st[N];
    logic signed [EW-1:0] ve_st[N];
    logic                 vst_valid;

    v_store_r6 #(.N(N), .VW(VW), .EW(EW)) u_vst (
        .clk(clk), .clr(clr), .en(st == S_VST), .vm(vm_q), .ve(ve_q),
        .vms(vm_st), .ves(ve_st), .valid(vst_valid));

    // ---------------------------------------------------------------- the sequence
    assign busy = (st != S_IDLE);


    always_ff @(posedge clk) begin
        if (clr) begin
            st      <= S_IDLE;
            me_o    <= '0;
            P_q     <= '0;
            pg_q    <= '0;
            ct_q    <= '0;
            at_q    <= '0;
            ws_q    <= '0;
            me_q    <= '0;
            ec_q    <= '0;
            done    <= 1'b0;
            enc_clip_o <= 1'b0;
            hot_o   <= '0;
            clip_o  <= '0;
            inj_o   <= '0;
            for (int i = 0; i < N; i++) begin
                wc_q[i]  <= '0;
                mm_q[i]  <= '0;
                S_q[i]   <= '0;
                vm_q[i]  <= '0;
                ve_q[i]  <= '0;
                mm_o[i]  <= '0;
                ve_o[i]  <= '0;
                vm_o[i]  <= '0;
                wc_o[i]  <= '0;
                dw_o[i]  <= '0;
                err_o[i] <= '0;
            end
        end else begin
            done <= 1'b0;
            case (st)
                S_IDLE: if (start) begin
                    P_q  <= P;
                    pg_q <= pg;
                    ct_q <= ct;
                    at_q <= at;
                    ws_q <= ws;
                    me_q <= me;
                    for (int i = 0; i < N; i++) begin
                        wc_q[i] <= wc[i];
                        mm_q[i] <= mm[i];
                    end
                    st <= S_MV;                 // both moments on the next clock, after the latch (fault 143)
                end
                S_MV:   st <= S_TAKE;
                S_TAKE: if (m_valid && v_valid) begin
                    for (int i = 0; i < N; i++) begin
                        S_q[i]  <= S[i];
                        vm_q[i] <= vm_new[i];
                        ve_q[i] <= ve_new[i];
                    end
                    ec_q <= ec;
                    st   <= S_ADAM;             // `adam_delta` reads the NEW v (the reference's order)
                end
                S_ADAM: if (adam_valid) st <= S_STEP;
                S_STEP: if (step_valid) st <= BIAS ? S_BFR : S_STORE;
                S_STORE: if (sp_done) st <= S_INJ;
                S_INJ:  if (inj_valid) st <= S_BFR;
                // THE LATCH IS SPLIT. Everything `bfp_round` answers is ready when it strobes; the stored `v` needs one
                // more clock on the weight path and none on the bias path. Latching both in the `v_store_r6` state left
                // the bias with zeros, because that state never runs for a bias.
                S_BFR:  if (bfr_valid) begin
                    for (int i = 0; i < N; i++) begin
                        mm_o[i]  <= MW'(mm_new[i]);
                        wc_o[i]  <= BIAS ? wc_q[i] : wc_new[i];
                        dw_o[i]  <= dw[i];
                        err_o[i] <= err[i];
                        if (BIAS) begin
                            vm_o[i] <= vm_q[i];
                            ve_o[i] <= ve_q[i];
                        end
                    end
                    me_o       <= me_new;
                    ws_o       <= BIAS ? ws_q : ws_new;
                    hot_o      <= hot_n;
                    clip_o     <= clip_n;
                    inj_o      <= BIAS ? 5'd0 : inj_n;
                    enc_clip_o <= BIAS ? 1'b0 : sp_clip;
                    st         <= BIAS ? S_DONE : S_VST;
                end
                S_VST:  if (vst_valid) begin
                    for (int i = 0; i < N; i++) begin
                        vm_o[i] <= vm_st[i];
                        ve_o[i] <= ve_st[i];
                    end
                    st <= S_DONE;
                end
                S_DONE: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
