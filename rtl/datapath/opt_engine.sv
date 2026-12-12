`timescale 1ns/1ps

// opt_engine: one record in the DDR layout in, the same record moved out.
//
// ADR-049 put the state in memory as a record per block. `optim_loop` wants sixteen values on sixteen wires, a block
// exponent, a store record and a gradient. This block is the join: it takes the words `rec_buf` brings, puts the fields
// on the loop's ports, and packs the answers back into a record of the same shape.
//
// EVERY FIELD STARTS ON A WORD BOUNDARY AND IS PADDED TO WHOLE WORDS, as ADR-049 says, so the layout is a constant the
// host can compute. INSIDE a field the elements are contiguous: element i of `mm` occupies bits [i*MW, i*MW+MW) from the
// field's first bit. A forty-bit element does not align to a sixty-four-bit word and does not have to.
//
// THE STEP AND THE ERROR LEAVE THROUGH THEIR OWN PORTS. The state record carries `wc` and `ws`, which are the store; a
// step is a means, not a state.
//
// THE START IS ONE CLOCK DELAYED AND THAT IS THE WHOLE HANDSHAKE. `optim_loop` latches its inputs on the edge where
// `start` is high, so this block holds the record steady and pulses `start` one clock after the caller asks.

module opt_engine
  import fpg4_pkg::*;
  #(
    parameter int unsigned N     = 16,
    parameter int unsigned MW    = 16,
    parameter int unsigned VW    = 40,
    parameter int unsigned EW    = 11,
    parameter int unsigned GW    = 48,
    parameter int unsigned PW    = 7,
    parameter int unsigned WW    = 8,
    parameter int unsigned AW    = 48,
    parameter int unsigned QUNITS = 2,
    parameter bit          STOCH = 1'b0,
    parameter bit          R6    = 1'b1,
    parameter bit          BIAS  = 1'b0,
    // the record's word count, computed in the PORT LIST because a port needs it
    parameter int unsigned NWORDS = ((N*MW + 63)/64) + 1 + ((N*VW + 63)/64) + ((N*EW + 63)/64) + 1 + 1 + ((N*GW + 63)/64)
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [PW-1:0]        P,
    input  logic [PW-1:0]        pg,
    input  logic signed [AW-1:0] ct,
    input  logic signed [AW-1:0] at_in,
    input  logic [63:0]          seed_bus,

    input  logic [NWORDS*64-1:0] rec_i,
    output logic [NWORDS*64-1:0] rec_o,
    output logic [N*64-1:0]      dw_o,
    output logic [N*64-1:0]      err_o,
    output logic [4:0]           hot_o,
    output logic [4:0]           inj_o,
    output logic [5:0]           clip_o,
    output logic                 enc_clip_o,
    output logic                 busy,
    output logic                 done
  );

    localparam int WMM = ((N*MW + 63) / 64) * 64;
    localparam int WME = 64;
    localparam int WVM = ((N*VW + 63) / 64) * 64;
    localparam int WVE = ((N*EW + 63) / 64) * 64;
    localparam int WWC = 64;
    localparam int WWS = 64;
    localparam int OFF_ME = WMM;
    localparam int OFF_VM = OFF_ME + WME;
    localparam int OFF_VE = OFF_VM + WVM;
    localparam int OFF_WC = OFF_VE + WVE;
    localparam int OFF_WS = OFF_WC + WWC;
    localparam int OFF_G  = OFF_WS + WWS;

    logic signed [MW-1:0] mm_i[N];
    logic signed [EW-1:0] me_i, ve_i[N];
    logic [VW-1:0]        vm_i[N];
    logic [3:0]           wc_i[N];
    logic [WW-1:0]        ws_i;
    logic signed [GW-1:0] g_i[N];

    logic signed [MW-1:0] mm_new[N];
    logic signed [EW-1:0] me_new, ve_new[N];
    logic [VW-1:0]        vm_new[N];
    logic [3:0]           wc_new[N];
    logic [WW-1:0]        ws_new;

    always_comb begin
        for (int i = 0; i < N; i++) begin
            mm_i[i] = rec_i[0 + i*MW +: MW];
            vm_i[i] = rec_i[OFF_VM + i*VW +: VW];
            ve_i[i] = rec_i[OFF_VE + i*EW +: EW];
            wc_i[i] = rec_i[OFF_WC + i*4 +: 4];
            g_i[i]  = rec_i[OFF_G + i*GW +: GW];
        end
        me_i = rec_i[OFF_ME +: EW];
        ws_i = rec_i[OFF_WS +: WW];
    end

    always_comb begin
        rec_o = '0;
        for (int i = 0; i < N; i++) begin
            rec_o[0 + i*MW +: MW]      = mm_new[i];
            rec_o[OFF_VM + i*VW +: VW] = vm_new[i];
            rec_o[OFF_VE + i*EW +: EW] = ve_new[i];
            rec_o[OFF_WC + i*4 +: 4]   = wc_new[i];
        end
        rec_o[OFF_ME +: EW] = me_new;
        rec_o[OFF_WS +: WW] = ws_new;
    end

    logic l_start;
    logic signed [63:0] l_dw[N], l_err[N];
    logic [4:0] l_hot, l_inj;
    logic [5:0] l_clip;
    logic l_eclip, l_busy, l_done;

    optim_loop #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .QUNITS(QUNITS), .STOCH(STOCH), .R6(R6), .BIAS(BIAS)) u_loop (
        .clk(clk), .clr(clr), .start(l_start), .P(P), .pg(pg), .ct(ct), .at(at_in),
        .me(me_i), .mm(mm_i), .ve_i(ve_i), .vm_i(vm_i), .g(g_i), .ws(ws_i), .wc(wc_i), .seed_bus(seed_bus),
        .mm_o(mm_new), .me_o(me_new), .ve_o(ve_new), .vm_o(vm_new), .ws_o(ws_new), .wc_o(wc_new),
        .dw_o(l_dw), .err_o(l_err), .hot_o(l_hot), .clip_o(l_clip), .inj_o(l_inj),
        .enc_clip_o(l_eclip), .busy(l_busy), .done(l_done));

    always_ff @(posedge clk) begin
        if (clr) begin
            l_start    <= 1'b0;
            done       <= 1'b0;
            hot_o      <= '0;
            inj_o      <= '0;
            clip_o     <= '0;
            enc_clip_o <= 1'b0;
            dw_o       <= '0;
            err_o      <= '0;
        end else begin
            l_start <= start;
            done    <= l_done;
            if (l_done) begin
                hot_o      <= l_hot;
                inj_o      <= l_inj;
                clip_o     <= l_clip;
                enc_clip_o <= l_eclip;
                dw_o       <= '0;
                err_o      <= '0;
                for (int i = 0; i < N; i++) begin
                    dw_o[i*64 +: 64]  <= l_dw[i];
                    err_o[i*64 +: 64] <= l_err[i];
                end
            end
        end
    end

    assign busy = l_busy || start;

endmodule
