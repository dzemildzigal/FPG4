`timescale 1ns/1ps

// opt_rec: one optimizer record in ADR-049 layout in, the same record with the moved fields out.
//
// The layout is the one opt_engine defines: every field starts on a 64-bit word boundary, elements inside a
// field are contiguous. The gradient field is copied through unchanged (the optimizer reads it and never owns it).

module opt_rec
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
    parameter int unsigned NWORDS = ((N*MW + 63)/64) + 1 + ((N*VW + 63)/64) + ((N*EW + 63)/64) + 1 + 1 + ((N*GW + 63)/64)
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  start,
    input  logic [PW-1:0]         P,
    input  logic [PW-1:0]         pg,
    input  logic signed [AW-1:0]  ct,
    input  logic signed [AW-1:0]  at,
    input  logic [NWORDS*64-1:0]  rec_i,
    output logic [NWORDS*64-1:0]  rec_o,
    output logic [4:0]            hot_o,
    output logic [5:0]            clip_o,
    output logic [4:0]            inj_o,
    output logic                  enc_clip_o,
    output logic                  busy,
    output logic                  done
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

    logic signed [MW-1:0] mm_i[16], mm_o[16];
    logic signed [EW-1:0] me_i, me_o, ve_i[16], ve_o[16];
    logic [VW-1:0]        vm_i[16], vm_o[16];
    logic [3:0]           wc_i[16], wc_o[16];
    logic [WW-1:0]        ws_i, ws_o;
    logic signed [GW-1:0] g_i[16];
    logic signed [63:0]   dw_o[16], err_o[16];

    always_comb begin
        for (int i = 0; i < 16; i++) begin
            mm_i[i] = rec_i[0 + i*MW +: MW];
            vm_i[i] = rec_i[OFF_VM + i*VW +: VW];
            ve_i[i] = rec_i[OFF_VE + i*EW +: EW];
            wc_i[i] = rec_i[OFF_WC + i*4 +: 4];
            g_i[i]  = rec_i[OFF_G + i*GW +: GW];
        end
        me_i = rec_i[OFF_ME +: EW];
        ws_i = rec_i[OFF_WS +: WW];
    end

    opt_serial #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .QUNITS(QUNITS), .STOCH(STOCH), .R6(R6), .BIAS(BIAS)) u_opt (
        .clk(clk), .clr(clr), .start(start), .P(P), .pg(pg), .ct(ct), .at(at),
        .me(me_i), .mm(mm_i), .ve_i(ve_i), .vm_i(vm_i), .g(g_i), .ws(ws_i), .wc(wc_i), .seed_bus('0),
        .mm_o(mm_o), .me_o(me_o), .ve_o(ve_o), .vm_o(vm_o), .ws_o(ws_o), .wc_o(wc_o),
        .dw_o(dw_o), .err_o(err_o), .hot_o(hot_o), .clip_o(clip_o), .inj_o(inj_o),
        .enc_clip_o(enc_clip_o), .busy(busy), .done(done));

    always_comb begin
        rec_o = rec_i; // keep the gradient field and every untouched bit
        for (int i = 0; i < 16; i++) begin
            rec_o[0 + i*MW +: MW]      = mm_o[i];
            rec_o[OFF_VM + i*VW +: VW] = vm_o[i];
            rec_o[OFF_VE + i*EW +: EW] = ve_o[i];
            rec_o[OFF_WC + i*4 +: 4]   = wc_o[i];
        end
        rec_o[OFF_ME +: EW] = me_o;
        rec_o[OFF_WS +: WW] = ws_o;
    end
endmodule
