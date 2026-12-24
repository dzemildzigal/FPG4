`timescale 1ns/1ps

// Block-RAM fixed delay line. Latency L clocks, one transfer per clock.
// The block RAM read address points L-1 samples behind the write pointer.
// The block-RAM output register adds the final clock.
module opt_dly_bram #(
    parameter int unsigned W = 1,
    parameter int unsigned L = 3
)(
    input  logic         clk,
    input  logic         clr,
    input  logic [W-1:0] din,
    output logic [W-1:0] dout
);
    localparam int unsigned AW = 10;
    localparam logic [AW-1:0] OFF = AW'(L - 1);
    (* ram_style = "block" *) logic [W-1:0] mem [0:(1<<AW)-1];
    logic [AW-1:0] wptr;
    always_ff @(posedge clk) begin
        if (clr) wptr <= '0;
        else     wptr <= wptr + 1'b1;
    end
    always_ff @(posedge clk) begin
        mem[wptr] <= din;
        dout <= mem[wptr - OFF];
    end
endmodule

// opt_stream: streaming, fixed-latency optimizer chain.
// Two elements per beat, eight beats per sixteen-element block.
// Every arithmetic stage is pipelined. The block is feed-forward with no stall.

(* use_dsp = "no" *)
module opt_stream
  import fpg4_pkg::*;
#(
    parameter int unsigned MW    = 16,
    parameter int unsigned VW    = 40,
    parameter int unsigned EW    = 11,
    parameter int unsigned GW    = 48,
    parameter int unsigned PW    = 7,
    parameter int unsigned WW    = 8,
    parameter int unsigned AW    = 48,
    parameter int unsigned N8    = 2,
    parameter int unsigned PHW   = 3,
    parameter bit          R6    = 1'b1,
    parameter bit          BIAS  = 1'b0
)(
    input  logic                  clk,
    input  logic                  clr,

    input  logic                  in_valid,
    input  logic [PHW-1:0]        in_ph,
    input  logic [PW-1:0]         P,
    input  logic [PW-1:0]         pg,
    input  logic signed [AW-1:0]  ct,
    input  logic signed [AW-1:0]  at,
    input  logic signed [EW-1:0]  me,
    input  logic signed [MW-1:0]  mm[N8],
    input  logic signed [EW-1:0]  ve_i[N8],
    input  logic        [VW-1:0]  vm_i[N8],
    input  logic signed [GW-1:0]  g[N8],
    input  logic [WW-1:0]         ws,
    input  logic [3:0]            wc[N8],

    output logic                  out_valid,
    output logic [PHW-1:0]        out_ph,
    output logic signed [MW-1:0]  mm_o[N8],
    output logic signed [EW-1:0]  me_o,
    output logic signed [EW-1:0]  ve_o[N8],
    output logic        [VW-1:0]  vm_o[N8],
    output logic [WW-1:0]         ws_o,
    output logic [3:0]            wc_o[N8],
    output logic signed [63:0]    dw_o[N8],
    output logic signed [63:0]    err_o[N8],
    output logic [4:0]            hot_o,
    output logic [5:0]            clip_o,
    output logic [4:0]            inj_o,
    output logic                  enc_clip_o
);

    localparam int unsigned NB    = 16 / N8;
    localparam int unsigned MBITS = BIAS ? 40 : 16;
    localparam int unsigned M1W   = MW + 17;
    localparam int unsigned M1S   = MW + 5;
    localparam int unsigned M2S   = 53;
    localparam logic signed [31:0] NEG32 = -32'sd512;
    localparam logic signed [63:0] NEG64 = -64'sd512;
    localparam logic signed [12:0] NEG13 = -13'sd512;
    localparam logic signed [16:0] NEG17 = -17'sd512;
    localparam logic [63:0] SQRT2_64 = 64'h5a82_7999_fcef_3242;
    localparam logic signed [63:0] BIGFL = 64'sd1125899906842624;
    localparam int unsigned L_SH  = 7;
    localparam int unsigned L_MU  = 10;
    localparam int unsigned L_MUL = 12;
    localparam int unsigned L_MS  = 8;
    localparam int unsigned L_BLK = NB;

    // ------------------------------------------------------------------ helpers
    function automatic logic [3:0] mag4(input logic [2:0] c);
        case (c)
            3'd0: mag4 = 4'd0;
            3'd1: mag4 = 4'd1;
            3'd2: mag4 = 4'd2;
            3'd3: mag4 = 4'd3;
            3'd4: mag4 = 4'd4;
            3'd5: mag4 = 4'd6;
            3'd6: mag4 = 4'd8;
            default: mag4 = 4'd12;
        endcase
    endfunction

    function automatic logic [63:0] abs64u(input logic signed [63:0] v);
        logic [63:0] n;
        n = ~$unsigned(v) + 64'd1;
        abs64u = v[63] ? n : $unsigned(v);
    endfunction

    function automatic logic [6:0] bl7u(input logic [63:0] a);
        logic [31:0] nz1;
        logic [15:0] nz2;
        logic [7:0]  nz3;
        logic [3:0]  nz4;
        logic [1:0]  nz5;
        logic        nz6;
        logic [31:0] ix1;
        logic [1:0]  ix2 [0:15];
        logic [2:0]  ix3 [0:7];
        logic [3:0]  ix4 [0:3];
        logic [4:0]  ix5 [0:1];
        logic [5:0]  ix6;
        for (int i = 0; i < 32; i++) begin
            nz1[i] = a[2*i] | a[2*i+1];
            ix1[i] = a[2*i+1];
        end
        for (int i = 0; i < 16; i++) begin
            nz2[i] = nz1[2*i] | nz1[2*i+1];
            ix2[i] = {nz1[2*i+1], (nz1[2*i+1] ? ix1[2*i+1] : ix1[2*i])};
        end
        for (int i = 0; i < 8; i++) begin
            nz3[i] = nz2[2*i] | nz2[2*i+1];
            ix3[i] = {nz2[2*i+1], (nz2[2*i+1] ? ix2[2*i+1] : ix2[2*i])};
        end
        for (int i = 0; i < 4; i++) begin
            nz4[i] = nz3[2*i] | nz3[2*i+1];
            ix4[i] = {nz3[2*i+1], (nz3[2*i+1] ? ix3[2*i+1] : ix3[2*i])};
        end
        for (int i = 0; i < 2; i++) begin
            nz5[i] = nz4[2*i] | nz4[2*i+1];
            ix5[i] = {nz4[2*i+1], (nz4[2*i+1] ? ix4[2*i+1] : ix4[2*i])};
        end
        nz6 = nz5[0] | nz5[1];
        ix6 = {nz5[1], (nz5[1] ? ix5[1] : ix5[0])};
        if (!nz6) bl7u = 7'd0;
        else bl7u = 7'(ix6) + 7'd1;
    endfunction

    function automatic logic [2:0] nib_len(input logic [3:0] x);
        logic [2:0] l;
        l[2] = x[3];
        l[1] = (~x[3]) & (x[2] | x[1]);
        l[0] = (~x[3]) & (x[2] | ((~x[1]) & x[0]));
        nib_len = l;
    endfunction

    function automatic logic [39:0] bl7_s1(input logic [63:0] a);
        logic [7:0]  nz;
        logic [31:0] lv;
        logic [3:0]  hi, lo, blen;
        logic [2:0]  hl, ll;
        logic        hn, ln;
        for (int b = 0; b < 8; b++) begin
            hi = a[8*b+4 +: 4];
            lo = a[8*b   +: 4];
            hl = nib_len(hi);
            ll = nib_len(lo);
            hn = hi[3] | hi[2] | hi[1] | hi[0];
            ln = lo[3] | lo[2] | lo[1] | lo[0];
            if (hn) blen = {hl[2], ~hl[2], hl[1], hl[0]};
            else    blen = {1'b0, ll[2:0]};
            lv[4*b +: 4] = blen;
            nz[b] = hn | ln;
        end
        bl7_s1 = {nz, lv};
    endfunction

    function automatic logic [6:0] bl7_s2(input logic [39:0] p);
        logic [7:0]  nz;
        logic [3:0]  l0 [0:7];
        logic [3:0]  n1;
        logic [4:0]  l1 [0:3];
        logic [1:0]  n2;
        logic [5:0]  l2 [0:1];
        logic        n3;
        logic [6:0]  l3, lf;
        nz = p[39:32];
        for (int b = 0; b < 8; b++) l0[b] = p[4*b +: 4];
        for (int j = 0; j < 4; j++) begin
            n1[j] = nz[2*j] | nz[2*j+1];
            if (nz[2*j+1]) l1[j] = {l0[2*j+1][3], ~l0[2*j+1][3], l0[2*j+1][2:0]};
            else           l1[j] = {1'b0, l0[2*j]};
        end
        for (int j = 0; j < 2; j++) begin
            n2[j] = n1[2*j] | n1[2*j+1];
            if (n1[2*j+1]) l2[j] = {l1[2*j+1][4], ~l1[2*j+1][4], l1[2*j+1][3:0]};
            else           l2[j] = {1'b0, l1[2*j]};
        end
        n3 = n2[0] | n2[1];
        if (n2[1]) l3 = {l2[1][5], ~l2[1][5], l2[1][4:0]};
        else       l3 = {1'b0, l2[0]};
        lf = l3;
        bl7_s2 = lf;
    endfunction

    function automatic logic [6:0] bl7f(input logic signed [63:0] v);
        bl7f = bl7u(abs64u(v));
    endfunction

    function automatic logic signed [31:0] bl32v(input logic [6:0] b);
        bl32v = $signed({25'd0, b});
    endfunction

    function automatic logic signed [63:0] sx11(input logic [10:0] v);
        sx11 = {{53{v[10]}}, v};
    endfunction

    function automatic logic signed [8:0] shrs_s(input logic signed [31:0] n);
        if (n <= 32'sd0) shrs_s = 9'sd0;
        else if (n > 32'sd62) shrs_s = -9'sd62;
        else shrs_s = -n[8:0];
    endfunction

    function automatic logic signed [8:0] shc_s(input logic signed [31:0] s);
        if (s > 32'sd62) shc_s = 9'sd62;
        else if (s < -32'sd63) shc_s = -9'sd63;
        else shc_s = s[8:0];
    endfunction

    function automatic logic signed [8:0] rhes_s(input logic signed [31:0] n);
        if (n <= 32'sd0) rhes_s = 9'sd0;
        else if (n > 32'sd62) rhes_s = 9'sd62;
        else rhes_s = n[8:0];
    endfunction

    function automatic logic signed [8:0] shrs16(input logic signed [15:0] n);
        if (n[15] || !(|n[14:0])) shrs16 = 9'sd0;
        else if ((|n[14:6]) || (&n[5:0])) shrs16 = -9'sd62;
        else shrs16 = -n[8:0];
    endfunction
    function automatic logic signed [8:0] shrs9(input logic signed [8:0] v);
        logic [5:0] lo;
        logic lo_nz, all6, hi_nz, nz, common;
        logic [5:0] nv;
        logic [8:0] r;
        lo = v[5:0];
        lo_nz = |lo;
        all6 = &lo;
        hi_nz = v[7] | v[6];
        nz = hi_nz | lo_nz;
        nv[0] = v[0];
        nv[1] = v[1] ^ v[0];
        nv[2] = v[2] ^ (|v[1:0]);
        nv[3] = v[3] ^ (|v[2:0]);
        nv[4] = v[4] ^ (|v[3:0]);
        nv[5] = v[5] ^ (|v[4:0]);
        common = ~v[8] & ~hi_nz & ~all6;
        r[8] = ~v[8] & nz;
        r[7] = r[8];
        r[6] = r[8];
        r[5] = common & nv[5];
        r[4] = common & nv[4];
        r[3] = common & nv[3];
        r[2] = common & nv[2];
        r[1] = ~v[8] & (hi_nz | (lo_nz & (all6 | nv[1])));
        r[0] = common & v[0];
        shrs9 = $signed(r);
    endfunction
    function automatic logic signed [8:0] shc10(input logic signed [9:0] s);
        if (!s[9] && ((|s[8:6]) || (&s[5:0]))) shc10 = 9'sd62;
        else if (s[9] && ((!( &s[9:6] )) || !(|s[5:0]))) shc10 = -9'sd63;
        else shc10 = s[8:0];
    endfunction

    function automatic logic signed [8:0] shc14(input logic signed [13:0] s);
        if (!s[13] && ((|s[12:6]) || (&s[5:0]))) shc14 = 9'sd62;
        else if (s[13] && ((!( &s[13:6] )) || !(|s[5:0]))) shc14 = -9'sd63;
        else shc14 = s[8:0];
    endfunction


    function automatic logic signed [8:0] shc18(input logic signed [17:0] s);
        if (!s[17] && ((|s[16:6]) || (&s[5:0]))) shc18 = 9'sd62;
        else if (s[17] && ((!( &s[17:6] )) || !(|s[5:0]))) shc18 = -9'sd63;
        else shc18 = s[8:0];
    endfunction

    function automatic logic signed [8:0] shc16(input logic signed [15:0] s);
        if (!s[15] && ((|s[14:6]) || (&s[5:0]))) shc16 = 9'sd62;
        else if (s[15] && ((!( &s[15:6] )) || !(|s[5:0]))) shc16 = -9'sd63;
        else shc16 = s[8:0];
    endfunction

    function automatic logic signed [8:0] shc17(input logic signed [16:0] s);
        if (!s[16] && ((|s[15:6]) || (&s[5:0]))) shc17 = 9'sd62;
        else if (s[16] && ((!( &s[16:6] )) || !(|s[5:0]))) shc17 = -9'sd63;
        else shc17 = s[8:0];
    endfunction

    function automatic logic signed [8:0] rhes16(input logic signed [15:0] n);
        if (n[15] || !(|n[14:0])) rhes16 = 9'sd0;
        else if ((|n[14:6]) || (&n[5:0])) rhes16 = 9'sd62;
        else rhes16 = n[8:0];
    endfunction

    function automatic logic signed [63:0] shr24(input logic signed [63:0] v);
        logic [63:0] mag, half;
        logic [64:0] sum;
        mag  = v[63] ? (~64'(v) + 64'd1) : 64'(v);
        half = 64'd1 << 23;
        sum  = {1'b0, mag} + {1'b0, half};
        mag  = 64'(sum >> 24);
        shr24 = v[63] ? -$signed(mag) : $signed(mag);
    endfunction

    function automatic logic signed [63:0] shrn_clip(input logic signed [63:0] v,
                                                     input logic signed [31:0] n);
        logic [6:0] nn;
        logic signed [8:0] ss;
        if (n <= 0) nn = 7'd0;
        else if (n > 32'sd62) nn = 7'd62;
        else nn = 7'(n);
        if (nn == 7'd0) shrn_clip = v;
        else begin
            ss = -$signed({2'b00, nn});
            shrn_clip = shift_rn64(v, ss);
        end
    endfunction

    function automatic logic signed [63:0] shift_clip(input logic signed [63:0] v,
                                                      input logic signed [31:0] s);
        logic signed [8:0] ss;
        if (s > 32'sd62) ss = 9'sd62;
        else if (s < -32'sd63) ss = -9'sd63;
        else ss = s[8:0];
        shift_clip = shift_rn64(v, ss);
    endfunction

    function automatic logic signed [63:0] rhe_clip(input logic signed [63:0] v,
                                                    input logic signed [31:0] n);
        logic [6:0] nn;
        if (n <= 0) nn = 7'd0;
        else if (n > 32'sd62) nn = 7'd62;
        else nn = 7'(n);
        rhe_clip = rhe_shift64(v, nn);
    endfunction

    function automatic logic signed [63:0] decode_ev(input logic [3:0] code,
                                                     input logic [7:0] wsv,
                                                     input logic [7:0] pv);
        logic signed [63:0] h, nn, prod;
        logic signed [31:0] sh, sw, sp;
        h = 64'(mag4(code[2:0]));
        nn = 64'sd4 + 64'(wsv[1:0]);
        prod = h * nn;
        sw = $signed({24'd0, wsv});
        sp = $signed({24'd0, pv});
        sh = (sw >>> 2) + 32'sd34 - sp;
        decode_ev = shift_clip(prod, sh);
        if (code[3]) decode_ev = -decode_ev;
    endfunction

    // ------------------------------------------------------------------ stage 0 types
    typedef struct packed {
        logic [PHW-1:0]          ph;
        logic [N8-1:0][47:0]     g;
        logic [N8-1:0][MW-1:0]   mw;
        logic [N8-1:0][39:0]     vm;
        logic [N8-1:0][10:0]     ve;
        logic [N8-1:0][3:0]      wc;
        logic signed [10:0]      me;
        logic [7:0]              P;
        logic [7:0]              pg;
        logic signed [47:0]      ct;
        logic signed [47:0]      at;
        logic [7:0]              ws;
    } in_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2, egv;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][47:0]         g;
        logic [N8-1:0][M1S-1:0]      t6, t14;
        logic [N8-1:0][M2S-1:0]      t9, t10;
        logic [N8-1:0][47:0]         s66;
        logic [N8-1:0][40:0]         vm41;
        logic [N8-1:0][63:0]         gmag;
        logic signed [N8-1:0][31:0]  e1v;
    } s1a_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2, egv;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v;
        logic [N8-1:0][M1W-1:0]      m1a, m1b;
        logic [N8-1:0][61:0]         m2a, m2b;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][63:0]         gmag;
        logic [N8-1:0][6:0]          blg;
    } s1b_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2, egv;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v;
        logic [N8-1:0][M1W-1:0]      m1a, m1b;
        logic [N8-1:0][61:0]         m2a, m2b;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][63:0]         gmag;
        logic [N8-1:0][39:0]         blg_p;
    } s1b0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][23:0]         gnu;
    } s1c_base_t;

    typedef struct packed {
        logic [N8-1:0][31:0]         mlo;
        logic [N8-1:0][30:0]         mhi;
    } m2p_t;

    typedef struct packed {
        logic [N8-1:0][61:0]         m2;
    } m2f_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][23:0]         gnu;
    } s1c_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][47:0]         gnsq;
        logic [N8-1:0][6:0]          blm1, blm2;
    } s1d_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][47:0]         gnsq;
        logic [N8-1:0][63:0]         m1abs, m2abs;
    } s1d0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1;
        logic [N8-1:0][47:0]         gnsq;
        logic [N8-1:0][39:0]         blm1p, blm2p;
    } s1d1_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][6:0]          blvt1;
    } s1e_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  t1v, t2v;
        logic [N8-1:0][39:0]         blvt1p;
    } s1e0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][6:0]          blvt1, blvt2;
    } s1f_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [N8-1:0][31:0]  e1v, e2v;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][6:0]          blvt1;
        logic [N8-1:0][39:0]         blvt2p;
    } s1f0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][12:0]  e1v, e2v;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  vp1, vp2;
        logic [N8-1:0]               z1, z2;
    } s1g0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][12:0]  e1v, e2v;
        logic [N8-1:0][63:0]         vt1, vt2;
        logic signed [N8-1:0][12:0]  vp1, vp2;
        logic [N8-1:0]               z1, z2, ge;
    } s1g1_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][12:0]  vtt;
        logic [N8-1:0][63:0]         thi, tlo;
        logic signed [N8-1:0][12:0]  ehi, elo;
        logic [N8-1:0]               thi_nz, tlo_nz;
    } s1g_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][63:0]         thi, tlo;
        logic [N8-1:0]               thi_nz, tlo_nz;
        logic signed [N8-1:0][31:0]  ecv;
        logic signed [N8-1:0][13:0]  sh1r, sh2r;
        logic [N8-1:0]               vneg;
    } s1h_pre_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][63:0]         thi, tlo;
        logic [N8-1:0]               thi_nz, tlo_nz;
        logic signed [N8-1:0][31:0]  ecv;
        logic signed [N8-1:0][8:0]   sh1, sh2;
        logic [N8-1:0]               vneg;
    } s1h_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         sv;
    } s1j_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         q0s, q1s;
        logic [N8-1:0]               vneg;
    } s1j0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][32:0]         losum;
        logic [N8-1:0][31:0]         hi0, hi1;
        logic [N8-1:0]               vneg;
    } s1j1_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         sv;
        logic [N8-1:0][6:0]          blsv;
        logic [N8-1:0]               sv_nz;
    } s1k_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         sv;
        logic [N8-1:0][31:0]         lo_abs, hi_raw;
        logic [N8-1:0]               sgn, carry;
    } s1k0a_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         sv;
        logic [N8-1:0][63:0]         svabs;
    } s1k0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          me1, me2;
        logic signed [27:0]          ct2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][63:0]         sv;
        logic [N8-1:0][39:0]         blsvp;
    } s1k1_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [31:0]          me1, me2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [27:0]          ct2;
    } early_t;

    typedef struct packed {
        s1k_t                        k;
        logic [N8-1:0][63:0]         q;
    } n0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0]               nz;
        logic [N8-1:0]               carry;
        logic signed [N8-1:0][31:0]  ecv;
        logic [N8-1:0][6:0]          blsv;
        logic [N8-1:0][M1W-1:0]      m1;
        logic [N8-1:0][61:0]         m2;
        logic signed [N8-1:0][12:0]  mtop;
        logic signed [31:0]          me1, me2;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [27:0]          ct2;
    } n1_t;
    localparam int unsigned W_S1B = $bits(s1b_t);
    localparam int unsigned W_S1C = $bits(s1c_base_t);
    localparam int unsigned W_M2  = $bits(m2f_t);
    localparam int unsigned W_S1H = $bits(s1h_t);
    localparam int unsigned W_S1K = $bits(s1k_t);

    // ------------------------------------------------------------------ input register
    in_t s0;
    logic s0_v;
    always_ff @(posedge clk) begin
        if (clr) begin
            s0 <= '0;
            s0_v <= 1'b0;
        end else begin
            s0_v <= in_valid;
            s0.ph <= in_ph;
            s0.me <= me;
            s0.P <= 8'(P);
            s0.pg <= 8'(pg);
            s0.ct <= ct;
            s0.at <= at;
            s0.ws <= ws;
            for (int i = 0; i < N8; i++) begin
                s0.g[i] <= g[i];
                s0.mw[i] <= mm[i];
                s0.vm[i] <= vm_i[i];
                s0.ve[i] <= ve_i[i];
                s0.wc[i] <= wc[i];
            end
        end
    end

    // ------------------------------------------------------------------ S1 stage A
    s1a_t s1a;
    logic s1a_v;
    always_ff @(posedge clk) begin : p_s1a
        s1a_t c;
        logic signed [M1S-1:0] mwx, t6v, t14v;
        logic signed [M2S-1:0] gxs, t9v, t10v;
        logic [47:0] s66v;
        logic [63:0] gm;
        logic signed [31:0] e1x;
        if (clr) begin
            s1a <= '0;
            s1a_v <= 1'b0;
        end else begin
            s1a_v <= s0_v;
            c = '0;
            c.ph  = s0.ph;
            c.P   = s0.P;
            c.at  = s0.at;
            c.ws  = s0.ws;
            c.wc  = s0.wc;
            c.me1 = $signed(s0.me) - 32'sd16;
            c.me2 = $signed({24'd0, s0.pg}) - 32'sd84;
            c.egv = 32'($signed({24'd0, s0.pg}) - 64'sd68);
            c.ct2 = 28'($signed(s0.ct) >>> 20);
            for (int i = 0; i < N8; i++) begin
                c.g[i]   = s0.g[i];
                c.vm41[i] = {1'b0, s0.vm[i]};
                s66v = (48'({1'b0, s0.vm[i]}) << 6) + (48'({1'b0, s0.vm[i]}) << 1);
                c.s66[i] = s66v;
                gm = abs64u({{16{s0.g[i][47]}}, s0.g[i]});
                c.gmag[i] = gm;
                mwx = $signed({{(M1S-MW){s0.mw[i][MW-1]}}, s0.mw[i]});
                t6v = (mwx <<< 2) + (mwx <<< 1);
                t14v = (mwx <<< 4) - (mwx <<< 1);
                c.t6[i]  = t6v;
                c.t14[i] = t14v;
                gxs = $signed({{(M2S-48){s0.g[i][47]}}, s0.g[i]});
                t9v  = gxs + (gxs <<< 3);
                t10v = (gxs <<< 3) + (gxs <<< 1);
                c.t9[i]  = t9v;
                c.t10[i] = t10v;
                e1x = $signed({{21{s0.ve[i][10]}}, s0.ve[i]}) - 32'sd16;
                c.e1v[i] = e1x;
            end
            s1a <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage B (bl7 split)
    s1b0_t s1b0;
    logic s1b0_v;
    always_ff @(posedge clk) begin : p_s1b0
        s1b0_t c;
        logic signed [M1W-1:0] x6, x14;
        logic signed [61:0] gg, y9, y10;
        logic [56:0] vm57, s6657, v1p;
        if (clr) begin
            s1b0 <= '0;
            s1b0_v <= 1'b0;
        end else begin
            s1b0_v <= s1a_v;
            c = '0;
            c.ph  = s1a.ph;
            c.me1 = s1a.me1;
            c.me2 = s1a.me2;
            c.egv = s1a.egv;
            c.ct2 = s1a.ct2;
            c.P   = s1a.P;
            c.at  = s1a.at;
            c.wc  = s1a.wc;
            c.ws  = s1a.ws;
            c.e1v = s1a.e1v;
            for (int i = 0; i < N8; i++) begin
                x6  = $signed(s1a.t6[i]);
                x14 = $signed(s1a.t14[i]);
                c.m1a[i] = (x14 <<< 12) + (x6 <<< 8);
                c.m1b[i] = (x6 <<< 4) + x6;
                gg  = $signed({{(62-48){s1a.g[i][47]}}, s1a.g[i]});
                y9  = $signed(s1a.t9[i]);
                y10 = $signed(s1a.t10[i]);
                c.m2a[i] = (gg <<< 12) + (y9 <<< 8);
                c.m2b[i] = (y9 <<< 4) + y10;
                vm57  = {16'd0, s1a.vm41[i]};
                s6657 = {9'd0, s1a.s66[i]};
                v1p   = (vm57 << 16) - s6657;
                c.vt1[i] = {7'd0, v1p};
                c.gmag[i] = s1a.gmag[i];
                c.blg_p[i] = bl7_s1(s1a.gmag[i]);
            end
            s1b0 <= c;
        end
    end

    s1b_t s1b;
    logic s1b_v;
    always_ff @(posedge clk) begin : p_s1b
        s1b_t c;
        s1b0_t x;
        if (clr) begin
            s1b <= '0;
            s1b_v <= 1'b0;
        end else begin
            s1b_v <= s1b0_v;
            x = s1b0_t'(s1b0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.egv = x.egv;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.e1v = x.e1v;
            c.m1a = x.m1a;
            c.m1b = x.m1b;
            c.m2a = x.m2a;
            c.m2b = x.m2b;
            c.vt1 = x.vt1;
            c.gmag = x.gmag;
            for (int i = 0; i < N8; i++) c.blg[i] = bl7_s2(x.blg_p[i]);
            s1b <= c;
        end
    end

    // ------------------------------------------------------------------ S1 gn shift bank
    logic [1:0] gn_mode [N8];
    logic signed [63:0] gn_v [N8];
    logic signed [8:0]  gn_s [N8];
    logic [4*N8-1:0] gn_tag;
    logic [W_S1B-1:0] gn_ctx;
    logic gn_ov;
    logic signed [63:0] gn_q [N8];
    logic [4*N8-1:0] gn_otag;

    always_comb begin
        for (int i = 0; i < N8; i++) begin
            logic [6:0] ns;
            gn_mode[i] = 2'd0;
            gn_v[i] = $signed(s1b.gmag[i]);
            ns = (s1b.blg[i] > 7'd23) ? 7'(s1b.blg[i] - 7'd23) : 7'd0;
            gn_s[i] = -$signed({2'b00, ns});
            gn_tag[4*i +: 4] = 4'd0;
        end
    end

    opt_shift_ctx #(.W(W_S1B), .LANES(N8)) u_sh_gn (
        .clk(clk), .clr(clr),
        .in_valid(s1b_v), .in_mode(gn_mode), .in_v(gn_v), .in_s(gn_s), .in_tag(gn_tag),
        .in_ctx(s1b), .out_valid(gn_ov), .out_q(gn_q), .out_tag(gn_otag), .out_ctx(gn_ctx));

    // ------------------------------------------------------------------ S1 stage C
    s1c_base_t s1c;
    logic s1c_v;
    always_ff @(posedge clk) begin : p_s1c
        s1c_base_t c;
        s1b_t b;
        logic signed [M1W-1:0] a1, b1;
        logic signed [8:0] egv2, gs2, tmp9;
        logic [6:0] gs7;
        logic [63:0] gnq;
        if (clr) begin
            s1c <= '0;
            s1c_v <= 1'b0;
        end else begin
            s1c_v <= gn_ov;
            b = s1b_t'(gn_ctx);
            c = '0;
            c.ph  = b.ph;
            c.me1 = b.me1;
            c.me2 = b.me2;
            c.ct2 = b.ct2;
            c.P   = b.P;
            c.at  = b.at;
            c.wc  = b.wc;
            c.ws  = b.ws;
            c.e1v = b.e1v;
            for (int i = 0; i < N8; i++) begin
                a1 = $signed(b.m1a[i]); b1 = $signed(b.m1b[i]);
                c.m1[i] = a1 + b1;
                gnq = $unsigned(gn_q[i]);
                c.gnu[i] = gnq[23:0];
                gs7 = (b.blg[i] > 7'd23) ? 7'(b.blg[i] - 7'd23) : 7'd0;
                egv2 = ($signed(b.egv[8:0]) <<< 1) - 9'sd16;
                gs2  = $signed({2'b00, gs7}) <<< 1;
                tmp9 = egv2 + gs2;
                c.e2v[i] = {{23{tmp9[8]}}, tmp9};
                c.vt1[i] = b.vt1[i];
            end
            s1c <= c;
        end
    end

    m2p_t m2p;
    always_ff @(posedge clk) begin : p_m2p
        m2p_t c;
        s1b_t b;
        logic signed [61:0] a2, b2;
        logic [31:0] slo;
        logic [30:0] sh0;
        if (clr) begin
            m2p <= '0;
        end else begin
            b = s1b_t'(gn_ctx);
            c = '0;
            for (int i = 0; i < N8; i++) begin
                a2 = $signed(b.m2a[i]); b2 = $signed(b.m2b[i]);
                slo = {1'b0, a2[30:0]} + {1'b0, b2[30:0]};
                sh0 = a2[61:31] + b2[61:31];
                c.mlo[i] = slo;
                c.mhi[i] = sh0;
            end
            m2p <= c;
        end
    end

    m2f_t m2f;
    always_ff @(posedge clk) begin : p_m2f
        m2f_t c;
        m2p_t x;
        logic [30:0] hs;
        if (clr) begin
            m2f <= '0;
        end else begin
            x = m2p_t'(m2p);
            c = '0;
            for (int i = 0; i < N8; i++) begin
                hs = x.mhi[i] + {30'd0, x.mlo[i][31]};
                c.m2[i] = {hs, x.mlo[i][30:0]};
            end
            m2f <= c;
        end
    end

    // ------------------------------------------------------------------ S1 gnsq
    logic [47:0] gnsq_q [N8];
    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_gnsq
            opt_umul #(.AW(24), .BW(24), .OW(48)) u_gnsq (
                .clk(clk), .clr(clr), .a(s1c.gnu[gi]), .b(s1c.gnu[gi]), .q(gnsq_q[gi]));
        end
    endgenerate

    logic [W_S1C-1:0] s1c_dly;
    logic [W_M2-1:0]  m2f_dly;
    logic s1c_vd;
    opt_dly #(.W(W_S1C), .L(L_MU)) u_dly_s1c (.clk(clk), .din(s1c), .dout(s1c_dly));
    opt_dly #(.W(W_M2), .L(L_MU - 1)) u_dly_m2f (.clk(clk), .din(m2f), .dout(m2f_dly));
    opt_vld_dly #(.L(L_MU)) u_vd_s1c (.clk(clk), .clr(clr), .din(s1c_v), .dout(s1c_vd));

    // ------------------------------------------------------------------ S1 stage D (abs, bl7 split)
    s1d0_t s1d0;
    logic s1d0_v;
    always_ff @(posedge clk) begin : p_s1d0
        s1d0_t c;
        s1c_t d;
        s1c_base_t bd;
        m2f_t md;
        logic signed [M1W-1:0] m1s;
        logic signed [61:0] m2s;
        logic signed [63:0] m1x, m2x;
        if (clr) begin
            s1d0 <= '0;
            s1d0_v <= 1'b0;
        end else begin
            s1d0_v <= s1c_vd;
            bd = s1c_base_t'(s1c_dly);
            md = m2f_t'(m2f_dly);
            d = '0;
            d.ph  = bd.ph;
            d.me1 = bd.me1;
            d.me2 = bd.me2;
            d.ct2 = bd.ct2;
            d.P   = bd.P;
            d.at  = bd.at;
            d.wc  = bd.wc;
            d.ws  = bd.ws;
            d.e1v = bd.e1v;
            d.e2v = bd.e2v;
            d.m1  = bd.m1;
            d.m2  = md.m2;
            d.vt1 = bd.vt1;
            c = '0;
            c.ph  = d.ph;
            c.me1 = d.me1;
            c.me2 = d.me2;
            c.ct2 = d.ct2;
            c.P   = d.P;
            c.at  = d.at;
            c.wc  = d.wc;
            c.ws  = d.ws;
            c.e1v = d.e1v;
            c.e2v = d.e2v;
            c.m1  = d.m1;
            c.m2  = d.m2;
            c.vt1 = d.vt1;
            for (int i = 0; i < N8; i++) begin
                c.gnsq[i] = gnsq_q[i];
                m1s = $signed(d.m1[i]);
                m2s = $signed(d.m2[i]);
                m1x = {{(64-M1W){m1s[M1W-1]}}, m1s};
                m2x = {{2{m2s[61]}}, m2s};
                c.m1abs[i] = abs64u(m1x);
                c.m2abs[i] = abs64u(m2x);
            end
            s1d0 <= c;
        end
    end

    s1d1_t s1d1;
    logic s1d1_v;
    always_ff @(posedge clk) begin : p_s1d1
        s1d1_t c;
        s1d0_t x;
        if (clr) begin
            s1d1 <= '0;
            s1d1_v <= 1'b0;
        end else begin
            s1d1_v <= s1d0_v;
            x = s1d0_t'(s1d0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            for (int i = 0; i < N8; i++) begin
                c.e1v[i] = x.e1v[i];
                c.e2v[i] = x.e2v[i];
                c.m1[i]  = x.m1[i];
                c.m2[i]  = x.m2[i];
                c.vt1[i] = x.vt1[i];
                c.gnsq[i]= x.gnsq[i];
                c.blm1p[i] = bl7_s1(x.m1abs[i]);
                c.blm2p[i] = bl7_s1(x.m2abs[i]);
            end
            s1d1 <= c;
        end
    end

    s1d_t s1d;
    logic s1d_v;
    always_ff @(posedge clk) begin : p_s1d
        s1d_t c;
        s1d1_t x;
        if (clr) begin
            s1d <= '0;
            s1d_v <= 1'b0;
        end else begin
            s1d_v <= s1d1_v;
            x = s1d1_t'(s1d1);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            for (int i = 0; i < N8; i++) begin
                c.e1v[i] = x.e1v[i];
                c.e2v[i] = x.e2v[i];
                c.m1[i]  = x.m1[i];
                c.m2[i]  = x.m2[i];
                c.vt1[i] = x.vt1[i];
                c.gnsq[i]= x.gnsq[i];
                c.blm1[i] = bl7_s2(x.blm1p[i]);
                c.blm2[i] = bl7_s2(x.blm2p[i]);
            end
            s1d <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage E (split add/max and bl7)
    s1e0_t s1e0;
    logic s1e0_v;
    always_ff @(posedge clk) begin : p_s1e0
        s1e0_t c;
        s1d_t d;
        logic [54:0] vt2p;
        logic signed [12:0] t1, t2, me1n, me2n;
        if (clr) begin
            s1e0 <= '0;
            s1e0_v <= 1'b0;
        end else begin
            s1e0_v <= s1d_v;
            d = s1d_t'(s1d);
            c = '0;
            c.ph  = d.ph;
            c.me1 = d.me1;
            c.me2 = d.me2;
            c.ct2 = d.ct2;
            c.P   = d.P;
            c.at  = d.at;
            c.wc  = d.wc;
            c.ws  = d.ws;
            c.e1v = d.e1v;
            c.e2v = d.e2v;
            c.m1  = d.m1;
            c.m2  = d.m2;
            c.vt1 = d.vt1;
            me1n = $signed(d.me1[12:0]);
            me2n = $signed(d.me2[12:0]);
            for (int i = 0; i < N8; i++) begin
                vt2p = (55'(d.gnsq[i]) << 6) + (55'(d.gnsq[i]) << 1);
                c.vt2[i] = {9'd0, vt2p};
                c.blvt1p[i] = bl7_s1(d.vt1[i]);
                t1 = (d.blm1[i] != 7'd0) ? (me1n + $signed({6'd0, d.blm1[i]})) : NEG13;
                t2 = (d.blm2[i] != 7'd0) ? (me2n + $signed({6'd0, d.blm2[i]})) : NEG13;
                c.t1v[i] = t1;
                c.t2v[i] = t2;
            end
            s1e0 <= c;
        end
    end

    s1e_t s1e;
    logic s1e_v;
    always_ff @(posedge clk) begin : p_s1e
        s1e_t c;
        s1e0_t x;
        if (clr) begin
            s1e <= '0;
            s1e_v <= 1'b0;
        end else begin
            s1e_v <= s1e0_v;
            x = s1e0_t'(s1e0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.e1v = x.e1v;
            c.e2v = x.e2v;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.vt1 = x.vt1;
            c.vt2 = x.vt2;
            for (int i = 0; i < N8; i++) begin
                c.mtop[i] = ($signed(x.t1v[i]) >= $signed(x.t2v[i])) ? $signed(x.t1v[i]) : $signed(x.t2v[i]);
                c.blvt1[i] = bl7_s2(x.blvt1p[i]);
            end
            s1e <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage F (bl7 split)
    s1f0_t s1f0;
    logic s1f0_v;
    always_ff @(posedge clk) begin : p_s1f0
        s1f0_t c;
        s1e_t e;
        if (clr) begin
            s1f0 <= '0;
            s1f0_v <= 1'b0;
        end else begin
            s1f0_v <= s1e_v;
            e = s1e_t'(s1e);
            c = '0;
            c.ph  = e.ph;
            c.me1 = e.me1;
            c.me2 = e.me2;
            c.ct2 = e.ct2;
            c.P   = e.P;
            c.at  = e.at;
            c.wc  = e.wc;
            c.ws  = e.ws;
            c.e1v = e.e1v;
            c.e2v = e.e2v;
            c.m1  = e.m1;
            c.m2  = e.m2;
            c.vt1 = e.vt1;
            c.vt2 = e.vt2;
            c.mtop = e.mtop;
            c.blvt1 = e.blvt1;
            for (int i = 0; i < N8; i++)
                c.blvt2p[i] = bl7_s1(e.vt2[i]);
            s1f0 <= c;
        end
    end

    s1f_t s1f;
    logic s1f_v;
    always_ff @(posedge clk) begin : p_s1f
        s1f_t c;
        s1f0_t x;
        if (clr) begin
            s1f <= '0;
            s1f_v <= 1'b0;
        end else begin
            s1f_v <= s1f0_v;
            x = s1f0_t'(s1f0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.e1v = x.e1v;
            c.e2v = x.e2v;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.vt1 = x.vt1;
            c.vt2 = x.vt2;
            c.mtop = x.mtop;
            c.blvt1 = x.blvt1;
            for (int i = 0; i < N8; i++)
                c.blvt2[i] = bl7_s2(x.blvt2p[i]);
            s1f <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage G1 (add, narrow)
    s1g0_t s1g0;
    logic s1g0_v;
    always_ff @(posedge clk) begin : p_s1g0
        s1g0_t c;
        s1f_t f;
        logic signed [12:0] e1x, e2x, bl1x, bl2x, vp1, vp2;
        logic z1v, z2v;
        if (clr) begin
            s1g0 <= '0;
            s1g0_v <= 1'b0;
        end else begin
            s1g0_v <= s1f_v;
            f = s1f_t'(s1f);
            c = '0;
            c.ph  = f.ph;
            c.me1 = f.me1;
            c.me2 = f.me2;
            c.ct2 = f.ct2;
            c.P   = f.P;
            c.at  = f.at;
            c.wc  = f.wc;
            c.ws  = f.ws;
            c.m1  = f.m1;
            c.m2  = f.m2;
            c.mtop = f.mtop;
            for (int i = 0; i < N8; i++) begin
                e1x = $signed(f.e1v[i][12:0]);
                e2x = $signed(f.e2v[i][12:0]);
                bl1x = $signed({6'd0, f.blvt1[i]});
                bl2x = $signed({6'd0, f.blvt2[i]});
                z1v = (f.blvt1[i] != 7'd0);
                z2v = (f.blvt2[i] != 7'd0);
                vp1 = z1v ? (e1x + bl1x) : NEG13;
                vp2 = z2v ? (e2x + bl2x) : NEG13;
                c.e1v[i] = e1x;
                c.e2v[i] = e2x;
                c.vt1[i] = f.vt1[i];
                c.vt2[i] = f.vt2[i];
                c.vp1[i] = vp1;
                c.vp2[i] = vp2;
                c.z1[i]  = z1v;
                c.z2[i]  = z2v;
            end
            s1g0 <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage G2 (compare)
    s1g1_t s1g1;
    logic s1g1_v;
    always_ff @(posedge clk) begin : p_s1g1
        s1g1_t c;
        s1g0_t x;
        if (clr) begin
            s1g1 <= '0;
            s1g1_v <= 1'b0;
        end else begin
            s1g1_v <= s1g0_v;
            x = s1g0_t'(s1g0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.e1v = x.e1v;
            c.e2v = x.e2v;
            c.vt1 = x.vt1;
            c.vt2 = x.vt2;
            c.vp1 = x.vp1;
            c.vp2 = x.vp2;
            c.z1  = x.z1;
            c.z2  = x.z2;
            for (int i = 0; i < N8; i++)
                c.ge[i] = ($signed(x.vp1[i]) >= $signed(x.vp2[i]));
            s1g1 <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage G3 (select)
    s1g_t s1g;
    logic s1g_v;
    always_ff @(posedge clk) begin : p_s1g
        s1g_t c;
        s1g1_t x;
        logic signed [12:0] eh, el;
        if (clr) begin
            s1g <= '0;
            s1g_v <= 1'b0;
        end else begin
            s1g_v <= s1g1_v;
            x = s1g1_t'(s1g1);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            for (int i = 0; i < N8; i++) begin
                if (x.ge[i]) begin
                    c.vtt[i] = x.vp1[i];
                    c.thi[i] = x.vt1[i];
                    c.tlo[i] = x.vt2[i];
                    eh = x.z1[i] ? x.e1v[i] : NEG13;
                    el = x.e2v[i];
                    c.thi_nz[i] = x.z1[i];
                    c.tlo_nz[i] = x.z2[i];
                end else begin
                    c.vtt[i] = x.vp2[i];
                    c.thi[i] = x.vt2[i];
                    c.tlo[i] = x.vt1[i];
                    eh = x.e2v[i];
                    el = x.z1[i] ? x.e1v[i] : NEG13;
                    c.thi_nz[i] = x.z2[i];
                    c.tlo_nz[i] = x.z1[i];
                end
                c.ehi[i] = eh;
                c.elo[i] = el;
            end
            s1g <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage H0 (ecv and raw shifts, narrow)
    s1h_pre_t s1h0;
    logic s1h0_v;
    always_ff @(posedge clk) begin : p_s1h0
        s1h_pre_t c;
        s1g_t g;
        logic signed [13:0] vt14, ecv14, ehi14, elo14, sh1x, sh2x;
        if (clr) begin
            s1h0 <= '0;
            s1h0_v <= 1'b0;
        end else begin
            s1h0_v <= s1g_v;
            g = s1g_t'(s1g);
            c = '0;
            c.ph  = g.ph;
            c.me1 = g.me1;
            c.me2 = g.me2;
            c.ct2 = g.ct2;
            c.P   = g.P;
            c.at  = g.at;
            c.wc  = g.wc;
            c.ws  = g.ws;
            c.m1  = g.m1;
            c.m2  = g.m2;
            c.mtop = g.mtop;
            for (int i = 0; i < N8; i++) begin
                c.thi[i] = g.thi[i];
                c.tlo[i] = g.tlo[i];
                c.thi_nz[i] = g.thi_nz[i];
                c.tlo_nz[i] = g.tlo_nz[i];
                c.vneg[i] = (g.vtt[i] == NEG13);
                vt14  = $signed({{1{g.vtt[i][12]}}, g.vtt[i]});
                ecv14 = vt14 - 14'sd60;
                c.ecv[i] = {{18{ecv14[13]}}, ecv14};
                ehi14 = $signed({{1{g.ehi[i][12]}}, g.ehi[i]});
                elo14 = $signed({{1{g.elo[i][12]}}, g.elo[i]});
                sh1x = ehi14 - vt14 + 14'sd60;
                sh2x = elo14 - vt14 + 14'sd60;
                c.sh1r[i] = sh1x;
                c.sh2r[i] = sh2x;
            end
            s1h0 <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage H (clamp)
    s1h_t s1h;
    logic s1h_v;
    always_ff @(posedge clk) begin : p_s1h
        s1h_t c;
        s1h_pre_t x;
        if (clr) begin
            s1h <= '0;
            s1h_v <= 1'b0;
        end else begin
            s1h_v <= s1h0_v;
            x = s1h_pre_t'(s1h0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            for (int i = 0; i < N8; i++) begin
                c.thi[i] = x.thi[i];
                c.tlo[i] = x.tlo[i];
                c.thi_nz[i] = x.thi_nz[i];
                c.tlo_nz[i] = x.tlo_nz[i];
                c.ecv[i] = x.ecv[i];
                c.sh1[i] = shc14(x.sh1r[i]);
                c.sh2[i] = shc14(x.sh2r[i]);
                c.vneg[i] = x.vneg[i];
            end
            s1h <= c;
        end
    end

    // ------------------------------------------------------------------ S1 shift thi/tlo
    logic [1:0] s1s_mode [2*N8];
    logic signed [63:0] s1s_v [2*N8];
    logic signed [8:0] s1s_s [2*N8];
    logic [8*N8-1:0] s1s_tag;
    logic [W_S1H-1:0] s1s_ctx;
    logic s1s_ov;
    logic signed [63:0] s1s_q [2*N8];
    logic [8*N8-1:0] s1s_otag;

    always_comb begin
        for (int i = 0; i < N8; i++) begin
            s1s_mode[2*i] = 2'd0;
            s1s_v[2*i] = $signed(s1h.thi[i]);
            s1s_s[2*i] = shc_s($signed(s1h.sh1[i]));
            s1s_tag[4*(2*i) +: 4] = 4'd0;
            s1s_mode[2*i+1] = 2'd0;
            s1s_v[2*i+1] = $signed(s1h.tlo[i]);
            s1s_s[2*i+1] = shc_s($signed(s1h.sh2[i]));
            s1s_tag[4*(2*i+1) +: 4] = 4'd0;
        end
    end

    opt_shift_ctx #(.W(W_S1H), .LANES(2*N8)) u_sh_s1 (
        .clk(clk), .clr(clr),
        .in_valid(s1h_v), .in_mode(s1s_mode), .in_v(s1s_v), .in_s(s1s_s), .in_tag(s1s_tag),
        .in_ctx(s1h), .out_valid(s1s_ov), .out_q(s1s_q), .out_tag(s1s_otag), .out_ctx(s1s_ctx));

    // ------------------------------------------------------------------ S1 stage J (3 stages)
    s1j0_t s1j0;
    logic s1j0_v;
    always_ff @(posedge clk) begin : p_s1j0
        s1j0_t c;
        s1h_t h;
        logic signed [63:0] q0, q1;
        if (clr) begin
            s1j0 <= '0;
            s1j0_v <= 1'b0;
        end else begin
            s1j0_v <= s1s_ov;
            h = s1h_t'(s1s_ctx);
            c = '0;
            c.ph  = h.ph;
            c.me1 = h.me1;
            c.me2 = h.me2;
            c.ct2 = h.ct2;
            c.P   = h.P;
            c.at  = h.at;
            c.wc  = h.wc;
            c.ws  = h.ws;
            c.m1  = h.m1;
            c.m2  = h.m2;
            c.mtop = h.mtop;
            c.ecv = h.ecv;
            for (int i = 0; i < N8; i++) begin
                q0 = $signed(s1s_q[2*i]);
                q1 = $signed(s1s_q[2*i+1]);
                c.q0s[i] = h.thi_nz[i] ? $unsigned(q0) : 64'd0;
                c.q1s[i] = h.tlo_nz[i] ? $unsigned(q1) : 64'd0;
                c.vneg[i] = h.vneg[i];
            end
            s1j0 <= c;
        end
    end

    s1j1_t s1j1;
    logic s1j1_v;
    always_ff @(posedge clk) begin : p_s1j1
        s1j1_t c;
        s1j0_t x;
        if (clr) begin
            s1j1 <= '0;
            s1j1_v <= 1'b0;
        end else begin
            s1j1_v <= s1j0_v;
            x = s1j0_t'(s1j0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.ecv = x.ecv;
            for (int i = 0; i < N8; i++) begin
                c.losum[i] = {1'b0, x.q0s[i][31:0]} + {1'b0, x.q1s[i][31:0]};
                c.hi0[i] = x.q0s[i][63:32];
                c.hi1[i] = x.q1s[i][63:32];
                c.vneg[i] = x.vneg[i];
            end
            s1j1 <= c;
        end
    end

    s1j_t s1j;
    logic s1j_v;
    always_ff @(posedge clk) begin : p_s1j
        s1j_t c;
        s1j1_t x;
        logic [31:0] hisum;
        if (clr) begin
            s1j <= '0;
            s1j_v <= 1'b0;
        end else begin
            s1j_v <= s1j1_v;
            x = s1j1_t'(s1j1);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.ecv = x.ecv;
            for (int i = 0; i < N8; i++) begin
                hisum = x.hi0[i] + x.hi1[i] + {31'd0, x.losum[i][32]};
                c.sv[i] = x.vneg[i] ? 64'd0 : $unsigned({hisum, x.losum[i][31:0]});
            end
            s1j <= c;
        end
    end

    // ------------------------------------------------------------------ S1 stage K (abs split, bl7 split)
    s1k0a_t s1k0a;
    logic s1k0a_v;
    always_ff @(posedge clk) begin : p_s1k0a
        s1k0a_t c;
        s1j_t j;
        logic [31:0] lo;
        logic sg;
        if (clr) begin
            s1k0a <= '0;
            s1k0a_v <= 1'b0;
        end else begin
            s1k0a_v <= s1j_v;
            j = s1j_t'(s1j);
            c = '0;
            c.ph  = j.ph;
            c.me1 = j.me1;
            c.me2 = j.me2;
            c.ct2 = j.ct2;
            c.P   = j.P;
            c.at  = j.at;
            c.wc  = j.wc;
            c.ws  = j.ws;
            c.m1  = j.m1;
            c.m2  = j.m2;
            c.mtop = j.mtop;
            c.ecv = j.ecv;
            c.sv  = j.sv;
            for (int i = 0; i < N8; i++) begin
                sg = j.sv[i][63];
                lo = j.sv[i][31:0];
                c.lo_abs[i] = sg ? (~lo + 32'd1) : lo;
                c.hi_raw[i] = j.sv[i][63:32];
                c.sgn[i] = sg;
                c.carry[i] = sg && (lo == 32'd0);
            end
            s1k0a <= c;
        end
    end

    s1k0_t s1k0;
    logic s1k0_v;
    always_ff @(posedge clk) begin : p_s1k0
        s1k0_t c;
        s1k0a_t x;
        logic [31:0] hi_neg, hi_abs;
        if (clr) begin
            s1k0 <= '0;
            s1k0_v <= 1'b0;
        end else begin
            s1k0_v <= s1k0a_v;
            x = s1k0a_t'(s1k0a);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.ecv = x.ecv;
            c.sv  = x.sv;
            for (int i = 0; i < N8; i++) begin
                hi_neg = ~x.hi_raw[i] + {31'd0, x.carry[i]};
                hi_abs = x.sgn[i] ? hi_neg : x.hi_raw[i];
                c.svabs[i] = {hi_abs, x.lo_abs[i]};
            end
            s1k0 <= c;
        end
    end

    s1k1_t s1k1;
    logic s1k1_v;
    always_ff @(posedge clk) begin : p_s1k1
        s1k1_t c;
        s1k0_t x;
        if (clr) begin
            s1k1 <= '0;
            s1k1_v <= 1'b0;
        end else begin
            s1k1_v <= s1k0_v;
            x = s1k0_t'(s1k0);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.ecv = x.ecv;
            c.sv  = x.sv;
            for (int i = 0; i < N8; i++)
                c.blsvp[i] = bl7_s1(x.svabs[i]);
            s1k1 <= c;
        end
    end

    s1k_t s1k;
    logic s1k_v;
    always_ff @(posedge clk) begin : p_s1k
        s1k_t c;
        s1k1_t x;
        if (clr) begin
            s1k <= '0;
            s1k_v <= 1'b0;
        end else begin
            s1k_v <= s1k1_v;
            x = s1k1_t'(s1k1);
            c = '0;
            c.ph  = x.ph;
            c.me1 = x.me1;
            c.me2 = x.me2;
            c.ct2 = x.ct2;
            c.P   = x.P;
            c.at  = x.at;
            c.wc  = x.wc;
            c.ws  = x.ws;
            c.m1  = x.m1;
            c.m2  = x.m2;
            c.mtop = x.mtop;
            c.ecv = x.ecv;
            c.sv  = x.sv;
            for (int i = 0; i < N8; i++) begin
                c.blsv[i] = bl7_s2(x.blsvp[i]);
                c.sv_nz[i] = |x.sv[i];
            end
            s1k <= c;
        end
    end

    // ------------------------------------------------------------------ S1 norm shift
    logic [1:0] s1n_mode [N8];
    logic signed [63:0] s1n_v [N8];
    logic signed [8:0] s1n_s [N8];
    logic [4*N8-1:0] s1n_tag;
    logic [W_S1K-1:0] s1n_ctx;
    logic s1n_ov;
    logic signed [63:0] s1n_q [N8];
    logic [4*N8-1:0] s1n_otag;

    always_comb begin
        for (int i = 0; i < N8; i++) begin
            logic signed [15:0] nsh;
            nsh = 16'sd40 - $signed({9'd0, s1k.blsv[i]});
            s1n_mode[i] = 2'd0;
            s1n_v[i] = $signed(s1k.sv[i]);
            s1n_s[i] = shc16(nsh);
            s1n_tag[4*i +: 4] = 4'd0;
        end
    end

    opt_shift_ctx #(.W(W_S1K), .LANES(N8)) u_sh_s1n (
        .clk(clk), .clr(clr),
        .in_valid(s1k_v), .in_mode(s1n_mode), .in_v(s1n_v), .in_s(s1n_s), .in_tag(s1n_tag),
        .in_ctx(s1k), .out_valid(s1n_ov), .out_q(s1n_q), .out_tag(s1n_otag), .out_ctx(s1n_ctx));

    // ------------------------------------------------------------------ early output (3 stages)
    n0_t n0_ctx;
    logic n0_v;
    always_ff @(posedge clk) begin : p_n0
        n0_t c;
        if (clr) begin n0_ctx <= '0; n0_v <= 1'b0; end
        else begin
            n0_v <= s1n_ov;
            c.k = s1k_t'(s1n_ctx);
            for (int i = 0; i < N8; i++) c.q[i] = $unsigned(s1n_q[i]);
            n0_ctx <= c;
        end
    end

    n1_t n1_ctx;
    logic n1_v;
    always_ff @(posedge clk) begin : p_n1
        n1_t c;
        n0_t x;
        logic [63:0] qq;
        logic zero, carry;
        if (clr) begin n1_ctx <= '0; n1_v <= 1'b0; end
        else begin
            n1_v <= n0_v;
            x = n0_t'(n0_ctx);
            c = '0;
            c.ph = x.k.ph; c.me1 = x.k.me1; c.me2 = x.k.me2; c.ct2 = x.k.ct2;
            c.P = x.k.P; c.at = x.k.at; c.wc = x.k.wc; c.ws = x.k.ws;
            c.m1 = x.k.m1; c.m2 = x.k.m2; c.mtop = x.k.mtop;
            for (int i = 0; i < N8; i++) begin
                qq = x.q[i];
                zero = ~x.k.sv_nz[i];
                carry = |qq[63:40];
                c.nz[i] = ~zero;
                c.carry[i] = carry;
                c.ecv[i] = x.k.ecv[i];
                c.blsv[i] = x.k.blsv[i];
                if (zero) c.vm[i] = 40'd0;
                else c.vm[i] = carry ? qq[40:1] : qq[39:0];
            end
            n1_ctx <= c;
        end
    end

    early_t early;
    logic early_v;
    always_ff @(posedge clk) begin : p_early
        early_t c;
        n1_t x;
        logic signed [31:0] vv;
        if (clr) begin early <= '0; early_v <= 1'b0; end
        else begin
            early_v <= n1_v;
            x = n1_t'(n1_ctx);
            c = '0;
            c.ph = x.ph; c.me1 = x.me1; c.me2 = x.me2; c.ct2 = x.ct2;
            c.P = x.P; c.at = x.at; c.wc = x.wc; c.ws = x.ws;
            c.m1 = x.m1; c.m2 = x.m2; c.mtop = x.mtop;
            for (int i = 0; i < N8; i++) begin
                c.vm[i] = x.vm[i];
                if (!x.nz[i]) c.ve[i] = 11'd0;
                else begin
                    vv = $signed(x.ecv[i]) + bl32v(x.blsv[i]) - 32'sd40
                         + (x.carry[i] ? 32'sd1 : 32'sd0);
                    c.ve[i] = 11'(vv);
                end
            end
            early <= c;
        end
    end

    // ------------------------------------------------------------------ post-S1 types
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [27:0]          ct2;
        logic signed [11:0]          cap;
        logic [N8-1:0]               live, hot;
        logic [N8-1:0]               vm_nz, vehot;
    } s3_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0][63:0]         m1x, m2x;
        logic signed [N8-1:0][8:0]   sh1, sh2;
        logic [N8-1:0]               vm_nz, vehot;
    } s3p_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic signed [N8-1:0][63:0]  m1x, m2x;
        logic signed [N8-1:0][13:0]  d1, d2;
    } s3a_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         comb;
        logic [N8-1:0]               live;
        logic [N8-1:0][7:0]          e2;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0]               clip_lane;
    } a0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic signed [9:0]           sh10;
    } a1_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
    } a2c_t;

    typedef struct packed {
        a2c_t                        ctx;
        logic [N8-1:0][63:0]         tgt;
    } a2_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw;
        logic [N8-1:0][63:0]         err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic signed [8:0]           i0l_s;
        logic [6:0]                  nsmall;
    } e0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw;
        logic [N8-1:0][63:0]         err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [N8-1:0][63:0]         v2;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0]               inj_lane;
        logic [4:0]                  inj_cnt;
    } i0_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw;
        logic [N8-1:0][63:0]         err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [4:0]                  inj_cnt;
    } i2_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw;
        logic [N8-1:0][63:0]         err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [4:0]                  inj_cnt;
        logic signed [7:0]           bs;
        logic                        bover;
    } b0_t;

    localparam int unsigned E0W = $bits(e0_t);
    localparam int unsigned I0W = $bits(i0_t);
    localparam int unsigned I2W = $bits(i2_t);
    localparam int unsigned B0W = $bits(b0_t);
    localparam int unsigned A0W = $bits(a0_t);
    localparam int unsigned A2W = $bits(a2_t);
    localparam int unsigned S3W = $bits(s3_t);
    localparam int unsigned S3PW = $bits(s3p_t);

    // ------------------------------------------------------------------ P1 block reductions (pipelined keys)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][39:0]         blvp;
        logic [N8-1:0]               nz;
        logic [N8-1:0][10:0]         ve;
        logic signed [N8-1:0][12:0]  mtop;
    } p1a_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0]               nz;
        logic [N8-1:0][10:0]         ve;
        logic signed [N8-1:0][12:0]  mtop;
        logic [N8-1:0][6:0]          blv;
    } p1b_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [N8-1:0][11:0]  fl;
        logic signed [N8-1:0][12:0]  topv;
    } p1c_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [N8-1:0][12:0]  topv;
        logic signed [N8-1:0][11:0]  fl;
        logic                        sel_top, sel_fl;
        logic signed [12:0]          top_key;
        logic signed [11:0]          fl_key;
    } p1d_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [12:0]          top_key;
        logic signed [11:0]          fl_key;
    } p1e_t;
    typedef struct packed {
        logic signed [12:0]          top_minus;
        logic                        top_isneg;
        logic signed [11:0]          cap;
    } p1r_t;

    p1a_t p1a;
    logic p1a_v;
    always_ff @(posedge clk) begin : p_p1a
        p1a_t c;
        logic [63:0] vm64;
        logic signed [12:0] tv;
        if (clr) begin p1a <= '0; p1a_v <= 1'b0; end
        else begin
            p1a_v <= early_v;
            c = '0;
            c.ph = early.ph;
            for (int i = 0; i < N8; i++) begin
                vm64 = {24'd0, early.vm[i]};
                c.nz[i] = (vm64 != 64'd0);
                c.blvp[i] = bl7_s1(vm64);
                c.ve[i] = early.ve[i];
                tv = $signed(early.mtop[i]);
                if (tv[12] && !(&tv[11:9])) tv = NEG13;
                c.mtop[i] = tv;
            end
            p1a <= c;
        end
    end

    p1b_t p1b;
    logic p1b_v;
    always_ff @(posedge clk) begin : p_p1b
        p1b_t c;
        p1a_t x;
        if (clr) begin p1b <= '0; p1b_v <= 1'b0; end
        else begin
            p1b_v <= p1a_v;
            x = p1a_t'(p1a);
            c = '0;
            c.ph = x.ph;
            for (int i = 0; i < N8; i++) begin
                c.nz[i] = x.nz[i];
                c.ve[i] = x.ve[i];
                c.mtop[i] = x.mtop[i];
                c.blv[i] = bl7_s2(x.blvp[i]);
            end
            p1b <= c;
        end
    end

    p1c_t p1c;
    logic p1c_v;
    always_ff @(posedge clk) begin : p_p1c
        p1c_t c;
        p1b_t x;
        logic signed [11:0] vv, bb;
        if (clr) begin p1c <= '0; p1c_v <= 1'b0; end
        else begin
            p1c_v <= p1b_v;
            x = p1b_t'(p1b);
            c = '0;
            c.ph = x.ph;
            for (int i = 0; i < N8; i++) begin
                vv = $signed({{1{x.ve[i][10]}}, x.ve[i]});
                bb = $signed({5'd0, x.blv[i]});
                if (x.nz[i]) c.fl[i] = vv + bb - 12'sd1;
                else         c.fl[i] = 12'sd2047;
                c.topv[i] = x.mtop[i];
            end
            p1c <= c;
        end
    end

    p1d_t p1d;
    logic p1d_v;
    always_ff @(posedge clk) begin : p_p1d
        p1d_t c;
        p1c_t x;
        logic signed [11:0] mn;
        logic signed [12:0] mx, tv;
        if (clr) begin p1d <= '0; p1d_v <= 1'b0; end
        else begin
            p1d_v <= p1c_v;
            x = p1c_t'(p1c);
            c = '0;
            c.ph = x.ph;
            if (N8 == 2) begin
                c.topv = x.topv;
                c.fl = x.fl;
                c.sel_top = ($signed(x.topv[1]) > $signed(x.topv[0]));
                c.sel_fl  = ($signed(x.fl[1]) < $signed(x.fl[0]));
            end else begin
                mn = 12'sd2047;
                mx = NEG13;
                for (int i = 0; i < N8; i++) begin
                    if ($signed(x.fl[i]) < mn) mn = $signed(x.fl[i]);
                    tv = $signed(x.topv[i]);
                    if (tv > mx) mx = tv;
                end
                c.fl_key = mn;
                c.top_key = mx;
            end
            p1d <= c;
        end
    end

    p1e_t p1e;
    logic p1e_v;
    always_ff @(posedge clk) begin : p_p1e
        p1e_t c;
        p1d_t x;
        if (clr) begin p1e <= '0; p1e_v <= 1'b0; end
        else begin
            p1e_v <= p1d_v;
            x = p1d_t'(p1d);
            c = '0;
            c.ph = x.ph;
            if (N8 == 2) begin
                c.top_key = x.sel_top ? $signed(x.topv[1]) : $signed(x.topv[0]);
                c.fl_key  = x.sel_fl  ? $signed(x.fl[1])   : $signed(x.fl[0]);
            end else begin
                c.top_key = x.top_key;
                c.fl_key = x.fl_key;
            end
            p1e <= c;
        end
    end

    logic p1t_ov, p1t_od;
    logic [PHW-1:0] p1t_oph;
    logic [12:0] p1_top_red;
    opt_blk_core #(.W(1), .KW(13), .NB(NB), .PHW(PHW), .OP(0)) u_p1_top_core (
        .clk(clk), .clr(clr),
        .in_valid(p1e_v), .in_ph(p1e.ph), .in_data(1'b0), .in_key(p1e.top_key),
        .out_valid(p1t_ov), .out_ph(p1t_oph), .out_data(p1t_od), .out_red(p1_top_red));

    logic p1f_ov, p1f_od;
    logic [PHW-1:0] p1f_oph;
    logic [11:0] p1_fl_red;
    opt_blk_core #(.W(1), .KW(12), .NB(NB), .PHW(PHW), .OP(1)) u_p1_fl_core (
        .clk(clk), .clr(clr),
        .in_valid(p1e_v), .in_ph(p1e.ph), .in_data(1'b0), .in_key(p1e.fl_key),
        .out_valid(p1f_ov), .out_ph(p1f_oph), .out_data(p1f_od), .out_red(p1_fl_red));

    // Capture the block-core reduction outputs first so the arithmetic only meets a plain flop.
    typedef struct packed {
        logic signed [12:0] top_red;
        logic signed [11:0] cap;
    } p1rr_t;
    p1rr_t p1rr;
    always_ff @(posedge clk) begin : p_p1rr
        logic [11:0] flr;
        if (clr) p1rr <= '0;
        else begin
            flr = p1_fl_red;
            p1rr.top_red <= $signed(p1_top_red);
            p1rr.cap     <= 12'sd62 + $signed({flr[11:1], 1'b0});
        end
    end
    p1r_t p1r;
    always_ff @(posedge clk) begin : p_p1r
        if (clr) begin
            p1r <= '0;
        end else begin
            p1r.top_minus <= $signed(p1rr.top_red) - 13'sd60;
            p1r.top_isneg <= ($signed(p1rr.top_red) == NEG13);
            p1r.cap <= p1rr.cap;
        end
    end

    early_t early_dly;
    logic early_vd;
    localparam int unsigned P1_D = 7 + NB;
    opt_dly #(.W($bits(early_t)), .L(P1_D)) u_dly_early (.clk(clk), .din(early), .dout(early_dly));
    opt_vld_dly #(.L(P1_D)) u_vd_early (.clk(clk), .clr(clr), .din(early_v), .dout(early_vd));

    // ------------------------------------------------------------------ stage S3 (pre-shift, 2 stages)
    s3a_t s3a_ctx;
    logic s3a_v;
    always_ff @(posedge clk) begin : p_s3a
        s3a_t c;
        early_t e;
        logic signed [31:0] mec;
        logic signed [15:0] mf16, mfclr;
        logic signed [63:0] tx;
        logic signed [M1W-1:0] m1s;
        logic signed [61:0] m2s;
        logic signed [63:0] m1x, m2x;
        logic signed [13:0] mec14, me114, me214;
        if (clr) begin s3a_ctx <= '0; s3a_v <= 1'b0; end
        else begin
            s3a_v <= early_vd;
            e = early_t'(early_dly);
            c = '0;
            c.ph  = e.ph;
            c.P   = e.P;
            c.at  = e.at;
            c.ws  = e.ws;
            c.wc  = e.wc;
            c.vm  = e.vm;
            c.ve  = e.ve;
            c.ct2 = e.ct2;
            c.cap = p1r.cap;
            mec = p1r.top_isneg ? 32'sd0 : {{19{p1r.top_minus[12]}}, p1r.top_minus};
            c.ec_m = mec;
            mec14 = p1r.top_isneg ? 14'sd0 : $signed({{1{p1r.top_minus[12]}}, p1r.top_minus});
            me114 = $signed({{2{e.me1[11]}}, e.me1[11:0]});
            me214 = $signed({{6{e.me2[7]}}, e.me2[7:0]});
            for (int i = 0; i < N8; i++) begin
                m1s = $signed(e.m1[i]);
                m2s = $signed(e.m2[i]);
                m1x = {{(64-M1W){m1s[M1W-1]}}, m1s};
                m2x = {{2{m2s[61]}}, m2s};
                c.m1x[i] = m1x;
                c.m2x[i] = m2x;
                c.d1[i] = me114 - mec14;
                c.d2[i] = me214 - mec14;
            end
            s3a_ctx <= c;
        end
    end

    s3p_t s3p_ctx;
    logic s3p_v;
    always_ff @(posedge clk) begin : p_s3pre
        s3p_t c;
        s3a_t x;
        if (clr) begin s3p_ctx <= '0; s3p_v <= 1'b0; end
        else begin
            s3p_v <= s3a_v;
            x = s3a_t'(s3a_ctx);
            c = '0;
            c.ph  = x.ph;
            c.P   = x.P;
            c.at  = x.at;
            c.ws  = x.ws;
            c.wc  = x.wc;
            c.vm  = x.vm;
            c.ve  = x.ve;
            c.ct2 = x.ct2;
            c.ec_m = x.ec_m;
            c.cap = x.cap;
            c.m1x = x.m1x;
            c.m2x = x.m2x;
            for (int i = 0; i < N8; i++) begin
                c.sh1[i] = shc14($signed(x.d1[i]));
                c.sh2[i] = shc14($signed(x.d2[i]));
                c.vm_nz[i] = |x.vm[i];
                c.vehot[i] = ($signed(x.ve[i]) <= -11'sd87);
            end
            s3p_ctx <= c;
        end
    end

    logic [1:0] s3s_mode [2*N8];
    logic signed [63:0] s3s_v [2*N8];
    logic signed [8:0] s3s_s [2*N8];
    logic [8*N8-1:0] s3s_tag;
    logic [S3PW-1:0] s3s_ctx;
    logic s3s_ov;
    logic signed [63:0] s3s_q [2*N8];
    logic [8*N8-1:0] s3s_otag;

    always_comb begin
        for (int i = 0; i < N8; i++) begin
            s3s_mode[2*i] = 2'd0;
            s3s_v[2*i] = $signed(s3p_ctx.m1x[i]);
            s3s_s[2*i] = $signed(s3p_ctx.sh1[i]);
            s3s_tag[4*(2*i) +: 4] = 4'd0;
            s3s_mode[2*i+1] = 2'd0;
            s3s_v[2*i+1] = $signed(s3p_ctx.m2x[i]);
            s3s_s[2*i+1] = $signed(s3p_ctx.sh2[i]);
            s3s_tag[4*(2*i+1) +: 4] = 4'd0;
        end
    end

    opt_shift_ctx #(.W(S3PW), .LANES(2*N8)) u_sh_s3 (
        .clk(clk), .clr(clr),
        .in_valid(s3p_v), .in_mode(s3s_mode), .in_v(s3s_v), .in_s(s3s_s), .in_tag(s3s_tag),
        .in_ctx(s3p_ctx), .out_valid(s3s_ov), .out_q(s3s_q), .out_tag(s3s_otag), .out_ctx(s3s_ctx));

    s3_t s3_ctx;
    logic s3_v;
    always_ff @(posedge clk) begin : p_s3
        s3_t c;
        s3p_t p;
        logic signed [63:0] sum;
        if (clr) begin
            s3_ctx <= '0;
            s3_v <= 1'b0;
        end else begin
            s3_v <= s3s_ov;
            p = s3p_t'(s3s_ctx);
            c = '0;
            c.ph = p.ph;
            c.P = p.P;
            c.at = p.at;
            c.ws = p.ws;
            c.wc = p.wc;
            c.vm = p.vm;
            c.ve = p.ve;
            c.cap = p.cap;
            c.ec_m = p.ec_m;
            c.ct2 = p.ct2;
            c.vm_nz = p.vm_nz;
            c.vehot = p.vehot;
            for (int i = 0; i < N8; i++) begin
                sum = $signed(s3s_q[2*i]) + $signed(s3s_q[2*i+1]);
                c.sm[i] = $unsigned(sum);
            end
            s3_ctx <= c;
        end
    end

    typedef struct packed {
        s3_t                         base;
        logic [N8-1:0][10:0]         or6;
    } s3h0_t;
    typedef struct packed {
        s3_t                         base;
        logic [N8-1:0][1:0]          or12;
    } s3h1_t;
    s3h0_t s3h0_ctx;
    logic s3h0_v;
    always_ff @(posedge clk) begin : p_s3lh0
        s3h0_t c;
        s3_t q;
        if (clr) begin s3h0_ctx <= '0; s3h0_v <= 1'b0; end
        else begin
            s3h0_v <= s3_v;
            q = s3_t'(s3_ctx);
            c.base = q;
            for (int i = 0; i < N8; i++) begin
                for (int k = 0; k < 10; k++)
                    c.or6[i][k] = |q.sm[i][6*k +: 6];
                c.or6[i][10] = |q.sm[i][63:60];
            end
            s3h0_ctx <= c;
        end
    end
    s3h1_t s3h1_ctx;
    logic s3h1_v;
    always_ff @(posedge clk) begin : p_s3lh1
        s3h1_t c;
        s3h0_t x;
        if (clr) begin s3h1_ctx <= '0; s3h1_v <= 1'b0; end
        else begin
            s3h1_v <= s3h0_v;
            x = s3h0_t'(s3h0_ctx);
            c.base = x.base;
            for (int i = 0; i < N8; i++) begin
                c.or12[i][0] = |x.or6[i][5:0];
                c.or12[i][1] = |x.or6[i][10:6];
            end
            s3h1_ctx <= c;
        end
    end
    s3_t s3lh_ctx;
    logic s3lh_v;
    always_ff @(posedge clk) begin : p_s3lh
        s3_t c;
        s3h1_t x;
        if (clr) begin s3lh_ctx <= '0; s3lh_v <= 1'b0; end
        else begin
            s3lh_v <= s3h1_v;
            x = s3h1_t'(s3h1_ctx);
            c = x.base;
            for (int i = 0; i < N8; i++) begin
                c.live[i] = (|x.or12[i]) && c.vm_nz[i];
                c.hot[i]  = c.live[i] && c.vehot[i];
            end
            s3lh_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ vpow bank and delay
    localparam int unsigned VP_D = 26;
    logic                     vp_valid;
    logic [39:0]              vp_vm [N8];
    logic signed [10:0]       vp_ve [N8];
    logic [3:0]               vp_tag [N8];
    logic [30:0]              vp_mi [N8];
    logic signed [10:0]       vp_ri [N8];
    logic [30:0]              vp_ms [N8];
    logic signed [10:0]       vp_rs [N8];
    logic [3:0]               vp_to [N8];

    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_vp_in
            assign vp_vm[gi]  = s3lh_ctx.vm[gi];
            assign vp_ve[gi]  = $signed(s3lh_ctx.ve[gi]);
            assign vp_tag[gi] = 4'd0;
        end
    endgenerate

    opt_vpow_bank #(.LANES(N8)) u_vp (
        .clk(clk), .clr(clr),
        .in_valid(s3lh_v), .in_vm(vp_vm), .in_ve(vp_ve), .in_tag(vp_tag),
        .out_valid(vp_valid),
        .out_mant_inv(vp_mi), .out_re_inv(vp_ri),
        .out_mant_sq(vp_ms), .out_re_sq(vp_rs), .out_tag(vp_to));

    (* shreg_extract = "yes" *) s3_t vp_d [0:VP_D-1];
    always_ff @(posedge clk) begin
        vp_d[0] <= s3lh_ctx;
        for (int d = 1; d < VP_D; d++) vp_d[d] <= vp_d[d-1];
    end
    s3_t av_ctx;
    assign av_ctx = vp_d[VP_D-1];

    // ------------------------------------------------------------------ stage A0 (pipelined)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic signed [N8-1:0][31:0]  re;
        logic [N8-1:0][8:0]          rm2s;
    } a0p_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0][31:0]         lo_abs, hi_raw;
        logic [N8-1:0]               sgn, cy;
        logic signed [N8-1:0][31:0]  re;
        logic [N8-1:0][8:0]          rm2s;
    } a0a_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic signed [N8-1:0][31:0]  re;
        logic [N8-1:0][8:0]          rm2s;
        logic [N8-1:0][6:0]          bls7;
    } a0b_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic signed [N8-1:0][31:0]  re;
        logic [N8-1:0][8:0]          rm2s;
        logic [N8-1:0][63:0]         mag;
        logic [N8-1:0][39:0]         blsp;
    } a0bp_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0]               clip_lane;
        logic [N8-1:0][7:0]          e2;
        logic [N8-1:0][8:0]          rm2s;
        logic signed [N8-1:0][63:0]  mn2;
    } a0c_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0]               clip_lane;
        logic [N8-1:0][7:0]          e2;
    } a0cd_t;
    localparam int unsigned A0AW = $bits(a0a_t);
    localparam int unsigned A0BW = $bits(a0b_t);
    localparam int unsigned A0CW = $bits(a0c_t);

    a0p_t a0p_ctx;
    logic a0p_v;
    always_ff @(posedge clk) begin : p_a0p
        a0p_t c;
        logic hot;
        logic signed [31:0] rev;
        logic [31:0] rmu32;
        logic [7:0] rm2u;
        logic signed [8:0] rm2sv;
        if (clr) begin
            a0p_ctx <= '0;
            a0p_v <= 1'b0;
        end else begin
            a0p_v <= vp_valid;
            c = '0;
            c.ph   = av_ctx.ph;
            c.sm   = av_ctx.sm;
            c.ec_m = av_ctx.ec_m;
            c.vm   = av_ctx.vm;
            c.ve   = av_ctx.ve;
            c.P    = av_ctx.P;
            c.at   = av_ctx.at;
            c.wc   = av_ctx.wc;
            c.ws   = av_ctx.ws;
            c.cap  = av_ctx.cap;
            c.ct2  = av_ctx.ct2;
            for (int i = 0; i < N8; i++) begin
                c.sqm[i] = vp_ms[i];
                c.sqe[i] = vp_rs[i];
                hot = av_ctx.hot[i];
                rmu32 = hot ? 32'h40000000 : {1'b0, vp_mi[i]};
                rev = hot ? -32'sd6 : $signed({{21{vp_ri[i][10]}}, vp_ri[i]});
                rm2u = rmu32[31:24] + {7'd0, rmu32[23]};
                rm2sv = $signed({1'b0, rm2u});
                c.live[i]   = av_ctx.live[i];
                c.hot_lane[i] = hot;
                c.re[i]     = rev;
                c.rm2s[i]   = rm2sv;
            end
            a0p_ctx <= c;
        end
    end

    a0a_t a0a_ctx;
    logic a0a_v;
    always_ff @(posedge clk) begin : p_a0a
        a0a_t c;
        a0p_t x;
        logic [31:0] lo;
        logic sg;
        if (clr) begin
            a0a_ctx <= '0;
            a0a_v <= 1'b0;
        end else begin
            a0a_v <= a0p_v;
            x = a0p_t'(a0p_ctx);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap  = x.cap;
            c.ct2  = x.ct2;
            c.live = x.live;
            c.hot_lane = x.hot_lane;
            c.re   = x.re;
            c.rm2s = x.rm2s;
            for (int i = 0; i < N8; i++) begin
                lo = x.sm[i][31:0];
                sg = x.sm[i][63];
                c.sgn[i] = sg;
                c.lo_abs[i] = sg ? (~lo + 32'd1) : lo;
                c.hi_raw[i] = x.sm[i][63:32];
                c.cy[i] = sg && !(|lo);
            end
            a0a_ctx <= c;
        end
    end

    a0bp_t a0bp_ctx;
    logic a0bp_v;
    always_ff @(posedge clk) begin : p_a0bp
        a0bp_t c;
        a0a_t a;
        logic [31:0] hi;
        logic [63:0] mg;
        if (clr) begin a0bp_ctx <= '0; a0bp_v <= 1'b0; end
        else begin
            a0bp_v <= a0a_v;
            a = a0a_t'(a0a_ctx);
            c = '0;
            c.ph = a.ph; c.sm = a.sm; c.ec_m = a.ec_m; c.vm = a.vm; c.ve = a.ve;
            c.sqm = a.sqm; c.sqe = a.sqe; c.P = a.P; c.at = a.at; c.wc = a.wc; c.ws = a.ws;
            c.cap = a.cap; c.ct2 = a.ct2; c.live = a.live; c.hot_lane = a.hot_lane;
            c.re = a.re; c.rm2s = a.rm2s;
            for (int i = 0; i < N8; i++) begin
                hi = a.sgn[i] ? (~a.hi_raw[i] + {31'd0, a.cy[i]}) : a.hi_raw[i];
                mg = {hi, a.lo_abs[i]};
                c.mag[i] = mg;
            end
            a0bp_ctx <= c;
        end
    end

    a0bp_t a0b0_ctx;
    logic a0b0_v;
    always_ff @(posedge clk) begin : p_a0b0
        a0bp_t c;
        a0bp_t x;
        if (clr) begin a0b0_ctx <= '0; a0b0_v <= 1'b0; end
        else begin
            a0b0_v <= a0bp_v;
            x = a0bp_t'(a0bp_ctx);
            c = x;
            c.mag = '0;
            for (int i = 0; i < N8; i++)
                c.blsp[i] = bl7_s1(x.mag[i]);
            a0b0_ctx <= c;
        end
    end

    a0b_t a0b_ctx;
    logic a0b_v;
    always_ff @(posedge clk) begin : p_a0b
        a0b_t c;
        a0bp_t x;
        if (clr) begin
            a0b_ctx <= '0;
            a0b_v <= 1'b0;
        end else begin
            a0b_v <= a0b0_v;
            x = a0bp_t'(a0b0_ctx);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap = x.cap;
            c.ct2  = x.ct2;
            c.live = x.live;
            c.hot_lane = x.hot_lane;
            c.re   = x.re;
            c.rm2s = x.rm2s;
            for (int i = 0; i < N8; i++)
                c.bls7[i] = bl7_s2(x.blsp[i]);
            a0b_ctx <= c;
        end
    end

    logic [1:0] a0shift_mode [N8];
    logic signed [63:0] a0shift_v [N8];
    logic signed [8:0] a0shift_s [N8];
    logic [4*N8-1:0] a0shift_tag;
    logic [A0BW-1:0] a0shift_ctx;
    logic a0shift_ov;
    logic signed [63:0] a0shift_q [N8];
    logic [4*N8-1:0] a0shift_otag;

    logic [5:0] a0k1 [N8];
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            if (a0b_ctx.bls7[i] > 7'd32) a0k1[i] = 6'(a0b_ctx.bls7[i] - 7'd32);
            else a0k1[i] = 6'd0;
            a0shift_mode[i] = 2'd0;
            a0shift_v[i] = $signed(a0b_ctx.sm[i]);
            a0shift_s[i] = -$signed({3'b000, a0k1[i]});
            a0shift_tag[4*i +: 4] = 4'd0;
        end
    end

    opt_shift_ctx #(.W(A0BW), .LANES(N8), .CTX_FF(1'b1)) u_sh_a0 (
        .clk(clk), .clr(clr),
        .in_valid(a0b_v), .in_mode(a0shift_mode), .in_v(a0shift_v), .in_s(a0shift_s), .in_tag(a0shift_tag),
        .in_ctx(a0b_ctx), .out_valid(a0shift_ov), .out_q(a0shift_q), .out_tag(a0shift_otag), .out_ctx(a0shift_ctx));

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0][8:0]          rm2s;
        logic signed [N8-1:0][15:0]  e2sum, re4;
        logic signed [N8-1:0][63:0]  mn2;
    } a0c0_t;

    a0c0_t a0c0_ctx;
    logic a0c0_v;
    always_ff @(posedge clk) begin : p_a0c0
        a0c0_t c;
        a0b_t b;
        logic [5:0] k1v;
        if (clr) begin
            a0c0_ctx <= '0;
            a0c0_v <= 1'b0;
        end else begin
            a0c0_v <= a0shift_ov;
            b = a0b_t'(a0shift_ctx);
            c = '0;
            c.ph   = b.ph;
            c.sm   = b.sm;
            c.ec_m = b.ec_m;
            c.vm   = b.vm;
            c.ve   = b.ve;
            c.sqm  = b.sqm;
            c.sqe  = b.sqe;
            c.P    = b.P;
            c.at   = b.at;
            c.wc   = b.wc;
            c.ws   = b.ws;
            c.cap = b.cap;
            c.ct2  = b.ct2;
            c.live = b.live;
            c.hot_lane = b.hot_lane;
            c.rm2s = b.rm2s;
            for (int i = 0; i < N8; i++) begin
                if (b.bls7[i] > 7'd32) k1v = 6'(b.bls7[i] - 7'd32);
                else k1v = 6'd0;
                c.mn2[i] = a0shift_q[i];
                c.e2sum[i] = $signed(b.ec_m[15:0]) + $signed({10'd0, k1v});
                c.re4[i] = $signed(b.re[i][15:0]) + 16'sd4;
            end
            a0c0_ctx <= c;
        end
    end

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic signed [27:0]          ct2;
        logic [N8-1:0]               live;
        logic [N8-1:0]               hot_lane;
        logic [N8-1:0][8:0]          rm2s;
        logic signed [N8-1:0][15:0]  e2r;
        logic signed [N8-1:0][63:0]  mn2;
    } a0c1_t;

    a0c1_t a0c1_ctx;
    logic a0c1_v;
    always_ff @(posedge clk) begin : p_a0c1
        a0c1_t c;
        a0c0_t x;
        if (clr) begin
            a0c1_ctx <= '0;
            a0c1_v <= 1'b0;
        end else begin
            a0c1_v <= a0c0_v;
            x = a0c0_t'(a0c0_ctx);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap  = x.cap;
            c.ct2  = x.ct2;
            c.live = x.live;
            c.hot_lane = x.hot_lane;
            c.rm2s = x.rm2s;
            c.mn2  = x.mn2;
            for (int i = 0; i < N8; i++)
                c.e2r[i] = x.e2sum[i] + x.re4[i];
            a0c1_ctx <= c;
        end
    end

    a0c_t a0c_ctx;
    logic a0c_v;
    always_ff @(posedge clk) begin : p_a0c
        a0c_t c;
        a0c1_t x;
        logic signed [15:0] e2r, e2c;
        logic clp;
        if (clr) begin
            a0c_ctx <= '0;
            a0c_v <= 1'b0;
        end else begin
            a0c_v <= a0c1_v;
            x = a0c1_t'(a0c1_ctx);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap = x.cap;
            c.ct2  = x.ct2;
            c.live = x.live;
            c.hot_lane = x.hot_lane;
            c.rm2s = x.rm2s;
            for (int i = 0; i < N8; i++) begin
                c.mn2[i] = x.mn2[i];
                e2r = x.e2r[i];
                clp = x.live[i] && ((e2r < -16'sd96) || (e2r > 16'sd80));
                if (e2r < -16'sd96) e2c = -16'sd96;
                else if (e2r > 16'sd80) e2c = 16'sd80;
                else e2c = e2r;
                c.e2[i] = 8'(e2c);
                c.clip_lane[i] = clp;
            end
            a0c_ctx <= c;
        end
    end

    logic signed [42:0] a0_p1w [N8];
    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_a0m1
            opt_mul_s #(.AW(34), .BW(9), .OW(43)) u_m1 (
                .clk(clk), .clr(clr),
                .a($signed(a0c_ctx.mn2[gi][33:0])), .b($signed(a0c_ctx.rm2s[gi])), .q(a0_p1w[gi]));
        end
    endgenerate

    logic signed [27:0] a0c_ct2_d8;
    a0cd_t a0c_din, a0c_d16;
    logic a0c_v8, a0c_v16;
    always_comb begin
        a0c_din = '0;
        a0c_din.ph   = a0c_ctx.ph;
        a0c_din.sm   = a0c_ctx.sm;
        a0c_din.ec_m = a0c_ctx.ec_m;
        a0c_din.vm   = a0c_ctx.vm;
        a0c_din.ve   = a0c_ctx.ve;
        a0c_din.sqm  = a0c_ctx.sqm;
        a0c_din.sqe  = a0c_ctx.sqe;
        a0c_din.P    = a0c_ctx.P;
        a0c_din.at   = a0c_ctx.at;
        a0c_din.wc   = a0c_ctx.wc;
        a0c_din.ws   = a0c_ctx.ws;
        a0c_din.cap  = a0c_ctx.cap;
        a0c_din.live = a0c_ctx.live;
        a0c_din.hot_lane = a0c_ctx.hot_lane;
        a0c_din.clip_lane = a0c_ctx.clip_lane;
        a0c_din.e2   = a0c_ctx.e2;
    end
    opt_dly #(.W(28), .L(L_MUL)) u_dly_a0c8 (.clk(clk), .din(a0c_ctx.ct2), .dout(a0c_ct2_d8));
    opt_vld_dly #(.L(L_MUL)) u_vd_a0c8 (.clk(clk), .clr(clr), .din(a0c_v), .dout(a0c_v8));
    opt_dly_bram #(.W($bits(a0cd_t)), .L(2*L_MUL)) u_dly_a0c16 (.clk(clk), .clr(clr), .din(a0c_din), .dout(a0c_d16));
    opt_vld_dly #(.L(2*L_MUL)) u_vd_a0c16 (.clk(clk), .clr(clr), .din(a0c_v), .dout(a0c_v16));

    logic signed [63:0] a0_comb [N8];
    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_a0m2
            opt_mul_s #(.AW(43), .BW(28), .OW(64)) u_m2 (
                .clk(clk), .clr(clr),
                .a($signed(a0_p1w[gi])), .b($signed(a0c_ct2_d8)), .q(a0_comb[gi]));
        end
    endgenerate

    a0_t a0_ctx;
    logic a0_v;
    always_ff @(posedge clk) begin : p_a0out
        a0_t c;
        a0cd_t x;
        if (clr) begin
            a0_ctx <= '0;
            a0_v <= 1'b0;
        end else begin
            a0_v <= a0c_v16;
            x = a0cd_t'(a0c_d16);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap = x.cap;
            c.live = x.live;
            c.e2   = x.e2;
            c.hot_lane = x.hot_lane;
            c.clip_lane = x.clip_lane;
            for (int i = 0; i < N8; i++)
                c.comb[i] = $unsigned(a0_comb[i]);
            a0_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ P2 block reductions
    logic [7:0] p2_beat_eb;
    logic [9:0] p2_beat_cnt;
    always_comb begin : p_p2_beat
        logic signed [7:0] mx, ev;
        int unsigned hc, cc;
        logic [4:0] hc5, cc5;
        mx = -8'sd128;
        hc = 0; cc = 0;
        for (int i = 0; i < N8; i++) begin
            ev = $signed(a0_ctx.e2[i]);
            if (ev > mx) mx = ev;
            if (a0_ctx.hot_lane[i]) hc++;
            if (a0_ctx.clip_lane[i]) cc++;
        end
        hc5 = 5'(hc);
        cc5 = 5'(cc);
        p2_beat_eb = mx;
        p2_beat_cnt = {cc5, hc5};
    end

    logic [7:0] p2_beat_eb_q;
    logic [9:0] p2_beat_cnt_q;
    logic [PHW-1:0] p2_key_ph;
    logic p2_key_v;
    always_ff @(posedge clk) begin : p_p2_key
        if (clr) begin
            p2_beat_eb_q <= 8'd0;
            p2_beat_cnt_q <= 10'd0;
            p2_key_ph <= '0;
            p2_key_v <= 1'b0;
        end else begin
            p2_beat_eb_q <= p2_beat_eb;
            p2_beat_cnt_q <= p2_beat_cnt;
            p2_key_ph <= a0_ctx.ph;
            p2_key_v <= a0_v;
        end
    end

    logic p2e_ov, p2e_od;
    logic [PHW-1:0] p2e_oph;
    logic [7:0] p2_e2_red;
    opt_blk_core #(.W(1), .KW(8), .NB(NB), .PHW(PHW), .OP(0)) u_p2_eb_core (
        .clk(clk), .clr(clr),
        .in_valid(p2_key_v), .in_ph(p2_key_ph), .in_data(1'b0), .in_key(p2_beat_eb_q),
        .out_valid(p2e_ov), .out_ph(p2e_oph), .out_data(p2e_od), .out_red(p2_e2_red));

    logic p2c_ov, p2c_od;
    logic [PHW-1:0] p2c_oph;
    logic [9:0] p2_cnt_red;
    opt_blk_core #(.W(1), .KW(10), .NB(NB), .PHW(PHW), .OP(2)) u_p2_cnt_core (
        .clk(clk), .clr(clr),
        .in_valid(p2_key_v), .in_ph(p2_key_ph), .in_data(1'b0), .in_key(p2_beat_cnt_q),
        .out_valid(p2c_ov), .out_ph(p2c_oph), .out_data(p2c_od), .out_red(p2_cnt_red));

    a0_t a0_dly;
    logic a0_vd;
    opt_dly #(.W($bits(a0_t)), .L(NB+1)) u_dly_a0 (.clk(clk), .din(a0_ctx), .dout(a0_dly));
    opt_vld_dly #(.L(NB+1)) u_vd_a0 (.clk(clk), .clr(clr), .din(a0_v), .dout(a0_vd));

    // ------------------------------------------------------------------ stage A1 (pipelined shifts)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [N8-1:0]               live;
        logic [N8-1:0][63:0]         comb;
        logic signed [N8-1:0][8:0]   shift1, shift2;
    } a1x_t;
    localparam int unsigned A1XW = $bits(a1x_t);

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [N8-1:0]               live;
        logic [N8-1:0][63:0]         comb;
        logic signed [N8-1:0][8:0]   n1_raw;
        logic signed [9:0]           sh_raw;
    } a1p_t;

    a1p_t a1p_ctx;
    logic a1p_v;
    always_ff @(posedge clk) begin : p_a1pre0
        a1p_t c;
        a0_t d;
        logic signed [7:0] eb8, e2v8;
        logic signed [9:0] eb10, sh10;
        if (clr) begin
            a1p_ctx <= '0;
            a1p_v <= 1'b0;
        end else begin
            a1p_v <= a0_vd;
            d = a0_t'(a0_dly);
            c = '0;
            c.ph   = d.ph;
            c.sm   = d.sm;
            c.ec_m = d.ec_m;
            c.vm   = d.vm;
            c.ve   = d.ve;
            c.sqm  = d.sqm;
            c.sqe  = d.sqe;
            c.P    = d.P;
            c.at   = d.at;
            c.wc   = d.wc;
            c.ws   = d.ws;
            c.cap = d.cap;
            c.hot_cnt = p2_cnt_red[4:0];
            c.clip_cnt = 6'(p2_cnt_red[9:5]);
            eb8 = $signed(p2_e2_red);
            eb10 = $signed({{2{eb8[7]}}, eb8});
            sh10 = eb10 + 10'sd68 - $signed({2'b00, d.P});
            c.sh_raw = sh10;
            for (int i = 0; i < N8; i++) begin
                e2v8 = $signed(d.e2[i]);
                c.live[i] = d.live[i];
                c.comb[i] = d.comb[i];
                c.n1_raw[i] = $signed({eb8[7], eb8}) - $signed({e2v8[7], e2v8});
            end
            a1p_ctx <= c;
        end
    end

    a1x_t a1x_ctx;
    logic a1x_v;
    always_ff @(posedge clk) begin : p_a1pre
        a1x_t c;
        a1p_t x;
        if (clr) begin
            a1x_ctx <= '0;
            a1x_v <= 1'b0;
        end else begin
            a1x_v <= a1p_v;
            x = a1p_t'(a1p_ctx);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap = x.cap;
            c.hot_cnt = x.hot_cnt;
            c.clip_cnt = x.clip_cnt;
            c.live = x.live;
            c.comb = x.comb;
            for (int i = 0; i < N8; i++) begin
                c.shift1[i] = shrs9(x.n1_raw[i]);
                c.shift2[i] = shc10(x.sh_raw);
            end
            a1x_ctx <= c;
        end
    end

    typedef struct packed {
        logic [N8-1:0]               live;
        logic signed [N8-1:0][8:0]   shift2;
    } a1sctx_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
    } a1c_t;
    logic [1:0] a1s_mode [N8];
    logic signed [63:0] a1s_v [N8];
    logic signed [8:0] a1s_s [N8];
    logic [4*N8-1:0] a1s_tag;
    logic [$bits(a1sctx_t)-1:0] a1s_ctx;
    logic a1s_ov;
    logic signed [63:0] a1s_q [N8];
    logic [4*N8-1:0] a1s_otag;
    a1sctx_t a1s_din, a1x_d7;
    always_comb begin
        a1s_din = '0;
        a1s_din.live = a1x_ctx.live;
        a1s_din.shift2 = a1x_ctx.shift2;
        for (int i = 0; i < N8; i++) begin
            a1s_mode[i] = 2'd0;
            a1s_v[i] = $signed(a1x_ctx.comb[i]);
            a1s_s[i] = $signed(a1x_ctx.shift1[i]);
            a1s_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W($bits(a1sctx_t)), .LANES(N8)) u_sh_a1a (
        .clk(clk), .clr(clr),
        .in_valid(a1x_v), .in_mode(a1s_mode), .in_v(a1s_v), .in_s(a1s_s), .in_tag(a1s_tag),
        .in_ctx(a1s_din), .out_valid(a1s_ov), .out_q(a1s_q), .out_tag(a1s_otag), .out_ctx(a1s_ctx));
    assign a1x_d7 = a1sctx_t'(a1s_ctx);

    logic [1:0] a1b_mode [N8];
    logic signed [63:0] a1b_v [N8];
    logic signed [8:0] a1b_s [N8];
    logic [4*N8-1:0] a1b_tag;
    logic a1b_ctx_unused;
    logic a1b_ov;
    logic signed [63:0] a1b_q [N8];
    logic [4*N8-1:0] a1b_otag;
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            a1b_mode[i] = 2'd0;
            a1b_v[i] = a1x_d7.live[i] ? $signed(a1s_q[i]) : 64'sd0;
            a1b_s[i] = $signed(a1x_d7.shift2[i]);
            a1b_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W(1), .LANES(N8)) u_sh_a1b (
        .clk(clk), .clr(clr),
        .in_valid(a1s_ov), .in_mode(a1b_mode), .in_v(a1b_v), .in_s(a1b_s), .in_tag(a1b_tag),
        .in_ctx(1'b0), .out_valid(a1b_ov), .out_q(a1b_q), .out_tag(a1b_otag), .out_ctx(a1b_ctx_unused));
    a1c_t a1c_din, a1c_d14;
    always_comb begin
        a1c_din = '0;
        a1c_din.ph = a1x_ctx.ph;
        a1c_din.sm = a1x_ctx.sm;
        a1c_din.ec_m = a1x_ctx.ec_m;
        a1c_din.vm = a1x_ctx.vm;
        a1c_din.ve = a1x_ctx.ve;
        a1c_din.sqm = a1x_ctx.sqm;
        a1c_din.sqe = a1x_ctx.sqe;
        a1c_din.P = a1x_ctx.P;
        a1c_din.at = a1x_ctx.at;
        a1c_din.wc = a1x_ctx.wc;
        a1c_din.ws = a1x_ctx.ws;
        a1c_din.cap = a1x_ctx.cap;
        a1c_din.hot_cnt = a1x_ctx.hot_cnt;
        a1c_din.clip_cnt = a1x_ctx.clip_cnt;
    end
    opt_dly #(.W($bits(a1c_t)), .L(14)) u_dly_a1c14 (
        .clk(clk), .din(a1c_din), .dout(a1c_d14));

    a1_t a1_ctx;
    logic a1_v;
    always_ff @(posedge clk) begin : p_a1
        a1_t c;
        a1c_t x;
        if (clr) begin
            a1_ctx <= '0;
            a1_v <= 1'b0;
        end else begin
            a1_v <= a1b_ov;
            x = a1c_t'(a1c_d14);
            c = '0;
            c.ph   = x.ph;
            c.sm   = x.sm;
            c.ec_m = x.ec_m;
            c.vm   = x.vm;
            c.ve   = x.ve;
            c.sqm  = x.sqm;
            c.sqe  = x.sqe;
            c.P    = x.P;
            c.at   = x.at;
            c.wc   = x.wc;
            c.ws   = x.ws;
            c.cap = x.cap;
            c.hot_cnt = x.hot_cnt;
            c.clip_cnt = x.clip_cnt;
            for (int i = 0; i < N8; i++)
                c.dw[i] = $unsigned(a1b_q[i]);
            c.sh10 = $signed({4'b0000, x.ws[7:2]}) + 10'sd34 - $signed({2'b00, x.P});
            a1_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ stage A2 (pipelined decode)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wc;
        logic [7:0]                  ws;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [N8-1:0][63:0]         dw;
        logic signed [N8-1:0][63:0]  prod;
        logic signed [N8-1:0][8:0]   shc;
        logic [N8-1:0]               sign;
    } a2p_t;
    localparam int unsigned A2PW = $bits(a2p_t);

    a2p_t a2p_ctx;
    logic a2p_v;
    always_ff @(posedge clk) begin : p_a2pre
        a2p_t c;
        logic [6:0] prodv;
        logic [3:0] hv;
        logic [6:0] nnv;
        if (clr) begin
            a2p_ctx <= '0;
            a2p_v <= 1'b0;
        end else begin
            a2p_v <= a1_v;
            c = '0;
            c.ph   = a1_ctx.ph;
            c.sm   = a1_ctx.sm;
            c.ec_m = a1_ctx.ec_m;
            c.vm   = a1_ctx.vm;
            c.ve   = a1_ctx.ve;
            c.sqm  = a1_ctx.sqm;
            c.sqe  = a1_ctx.sqe;
            c.P    = a1_ctx.P;
            c.at   = a1_ctx.at;
            c.wc   = a1_ctx.wc;
            c.ws   = a1_ctx.ws;
            c.cap = a1_ctx.cap;
            c.hot_cnt = a1_ctx.hot_cnt;
            c.clip_cnt = a1_ctx.clip_cnt;
            nnv = 7'd4 + 7'(a1_ctx.ws[1:0]);
            for (int i = 0; i < N8; i++) begin
                hv = mag4(a1_ctx.wc[i][2:0]);
                prodv = 7'(hv) * nnv;
                c.dw[i] = a1_ctx.dw[i];
                c.prod[i] = $signed({57'd0, prodv});
                c.shc[i] = shc10(a1_ctx.sh10);
                c.sign[i] = a1_ctx.wc[i][3];
            end
            a2p_ctx <= c;
        end
    end

    logic [1:0] a2s_mode [N8];
    logic signed [63:0] a2s_v [N8];
    logic signed [8:0] a2s_s [N8];
    logic [4*N8-1:0] a2s_tag;
    logic [A2PW-1:0] a2s_ctx;
    logic a2s_ov;
    logic signed [63:0] a2s_q [N8];
    logic [4*N8-1:0] a2s_otag;
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            a2s_mode[i] = 2'd0;
            a2s_v[i] = $signed(a2p_ctx.prod[i]);
            a2s_s[i] = $signed(a2p_ctx.shc[i]);
            a2s_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W(A2PW), .LANES(N8)) u_sh_a2 (
        .clk(clk), .clr(clr),
        .in_valid(a2p_v), .in_mode(a2s_mode), .in_v(a2s_v), .in_s(a2s_s), .in_tag(a2s_tag),
        .in_ctx(a2p_ctx), .out_valid(a2s_ov), .out_q(a2s_q), .out_tag(a2s_otag), .out_ctx(a2s_ctx));

    a2p_t a2q_ctx;
    logic a2q_v;
    always_ff @(posedge clk) begin : p_a2dec
        a2p_t c, x;
        if (clr) begin
            a2q_ctx <= '0;
            a2q_v <= 1'b0;
        end else begin
            a2q_v <= a2s_ov;
            x = a2p_t'(a2s_ctx);
            c = x;
            for (int i = 0; i < N8; i++) begin
                c.prod[i] = x.sign[i] ? -$signed(a2s_q[i]) : $signed(a2s_q[i]);
                c.shc[i] = 9'sd0;
                c.sign[i] = 1'b0;
            end
            a2q_ctx <= c;
        end
    end

    a2_t a2_ctx;
    logic a2_v;
    always_ff @(posedge clk) begin : p_a2
        a2_t c;
        a2p_t d;
        logic signed [63:0] dec;
        if (clr) begin
            a2_ctx <= '0;
            a2_v <= 1'b0;
        end else begin
            a2_v <= a2q_v;
            d = a2p_t'(a2q_ctx);
            c = '0;
            c.ctx.ph   = d.ph;
            c.ctx.sm   = d.sm;
            c.ctx.ec_m = d.ec_m;
            c.ctx.vm   = d.vm;
            c.ctx.ve   = d.ve;
            c.ctx.sqm  = d.sqm;
            c.ctx.sqe  = d.sqe;
            c.ctx.P    = d.P;
            c.ctx.at   = d.at;
            c.ctx.wc   = d.wc;
            c.ctx.ws   = d.ws;
            c.ctx.cap = d.cap;
            c.ctx.hot_cnt = d.hot_cnt;
            c.ctx.clip_cnt = d.clip_cnt;
            for (int i = 0; i < N8; i++) begin
                dec = $signed(d.prod[i]);
                c.tgt[i] = dec - $signed(d.dw[i]);
            end
            a2_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ P2T block amax (pipelined)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         amag;
    } p2ta_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [47:0]                 amax;
    } p2tb_t;
    p2ta_t p2ta;
    logic p2ta_v;
    always_ff @(posedge clk) begin : p_p2ta
        p2ta_t c;
        if (clr) begin p2ta <= '0; p2ta_v <= 1'b0; end
        else begin
            p2ta_v <= a2_v;
            c = '0;
            c.ph = a2_ctx.ctx.ph;
            for (int i = 0; i < N8; i++)
                c.amag[i] = abs64u($signed(a2_ctx.tgt[i]));
            p2ta <= c;
        end
    end
    p2tb_t p2tb;
    logic p2tb_v;
    always_ff @(posedge clk) begin : p_p2tb
        p2tb_t c;
        p2ta_t x;
        logic [47:0] mx;
        if (clr) begin p2tb <= '0; p2tb_v <= 1'b0; end
        else begin
            p2tb_v <= p2ta_v;
            x = p2ta_t'(p2ta);
            c = '0;
            c.ph = x.ph;
            mx = 48'd0;
            for (int i = 0; i < N8; i++)
                if (x.amag[i][47:0] > mx) mx = x.amag[i][47:0];
            c.amax = mx;
            p2tb <= c;
        end
    end

    logic p2t_ov, p2t_od;
    logic [PHW-1:0] p2t_oph;
    logic [47:0] p2t_amax_red;
    opt_blk_core #(.W(1), .KW(48), .NB(NB), .PHW(PHW), .OP(4)) u_p2t_amax_core (
        .clk(clk), .clr(clr),
        .in_valid(p2tb_v), .in_ph(p2tb.ph), .in_data(1'b0), .in_key(p2tb.amax),
        .out_valid(p2t_ov), .out_ph(p2t_oph), .out_data(p2t_od), .out_red(p2t_amax_red));

    a2_t a2_dly;
    logic a2_vd;
    localparam int unsigned P2T_D = 2 + NB;
    opt_dly #(.W(A2W), .L(P2T_D)) u_dly_a2 (.clk(clk), .din(a2_ctx), .dout(a2_dly));
    opt_vld_dly #(.L(P2T_D)) u_vd_a2 (.clk(clk), .clr(clr), .din(a2_v), .dout(a2_vd));

    a2_t enc_a2d;
    logic enc_in_v;
    logic [47:0] enc_amax_q;
    logic [N8-1:0][31:0] enc_lo_abs;
    logic [N8-1:0][15:0] enc_hi_raw;
    logic [N8-1:0] enc_lo_cy, enc_vs_q;
    always_ff @(posedge clk) begin : p_enc_reg
        logic [31:0] lo;
        logic sg;
        a2_t ad;
        if (clr) begin
            enc_a2d <= '0;
            enc_in_v <= 1'b0;
            enc_amax_q <= '0;
            enc_lo_abs <= '0;
            enc_hi_raw <= '0;
            enc_lo_cy <= '0;
            enc_vs_q <= '0;
        end else begin
            ad = a2_t'(a2_dly);
            enc_a2d <= ad;
            enc_in_v <= a2_vd;
            enc_amax_q <= p2t_amax_red;
            for (int i = 0; i < N8; i++) begin
                lo = ad.tgt[i][31:0];
                sg = ad.tgt[i][63];
                enc_vs_q[i] <= sg;
                enc_lo_cy[i] <= sg && (lo == 32'd0);
                enc_lo_abs[i] <= sg ? (~lo + 32'd1) : lo;
                enc_hi_raw[i] <= ad.tgt[i][47:32];
            end
        end
    end

    // ------------------------------------------------------------------ encoder
    logic                    enc_up;
    logic signed [8:0]       enc_p_exp;
    logic signed [ACC_W-1:0] enc_v [N8];
    logic                    enc_vs [N8];
    logic                    enc_out_valid;
    payload_t                enc_p [N8];
    scale_t                  enc_scale;
    logic                    enc_clip;

    always_comb begin : p_enc_in
        logic [15:0] hi_abs;
        enc_p_exp = $signed({1'b0, enc_a2d.ctx.P});
        enc_up = 1'b0;
        for (int i = 0; i < N8; i++) begin
            hi_abs = enc_vs_q[i] ? (~enc_hi_raw[i] + {15'd0, enc_lo_cy[i]}) : enc_hi_raw[i];
            enc_v[i] = $signed({hi_abs, enc_lo_abs[i]});
            enc_vs[i] = enc_vs_q[i];
        end
    end

    enc_block_pipe #(.FMT(SCALE_UE6M2), .LANES(N8), .PRE_DELAY(0)) u_enc (
        .clk(clk), .clr(clr),
        .in_valid(enc_in_v), .p_exp(enc_p_exp), .up(enc_up),
        .v(enc_v), .vs(enc_vs), .amax(enc_amax_q),
        .out_valid(enc_out_valid), .p(enc_p), .scale(enc_scale), .clip(enc_clip));

    localparam int unsigned ENC_D = 17;
    (* shreg_extract = "yes" *) a2_t ed_ctx [0:ENC_D-1];
    always_ff @(posedge clk) begin
        ed_ctx[0] <= enc_a2d;
        for (int d = 1; d < ENC_D; d++) ed_ctx[d] <= ed_ctx[d-1];
    end
    a2_t e0_in;
    assign e0_in = ed_ctx[ENC_D-1];

    // ------------------------------------------------------------------ stage E0 (pipelined decode)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic signed [11:0]          cap;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic [N8-1:0][63:0]         tgt;
        logic signed [N8-1:0][63:0]  oprod, nprod;
        logic signed [N8-1:0][8:0]   oshc, nshc;
        logic signed [9:0]           osh10, nsh10, sh10;
        logic [N8-1:0]               osign, nsign;
        logic                        eclip;
    } e0p_t;
    localparam int unsigned E0PW = $bits(e0p_t);

    e0p_t e0p_ctx;
    logic e0p_v;
    always_ff @(posedge clk) begin : p_e0pre
        e0p_t c;
        logic [3:0] hv;
        logic [6:0] nnv_o, nnv_n, prodv;
        logic [2:0] code_o, code_n;
        logic [7:0] ws_o, ws_n, wsn_sel;
        logic signed [9:0] sh_o, sh_n, sh_i;
        if (clr) begin
            e0p_ctx <= '0;
            e0p_v <= 1'b0;
        end else begin
            e0p_v <= enc_out_valid;
            c = '0;
            c.ph   = e0_in.ctx.ph;
            c.sm   = e0_in.ctx.sm;
            c.ec_m = e0_in.ctx.ec_m;
            c.vm   = e0_in.ctx.vm;
            c.ve   = e0_in.ctx.ve;
            c.sqm  = e0_in.ctx.sqm;
            c.sqe  = e0_in.ctx.sqe;
            c.P    = e0_in.ctx.P;
            c.at   = e0_in.ctx.at;
            c.cap = e0_in.ctx.cap;
            c.hot_cnt = e0_in.ctx.hot_cnt;
            c.clip_cnt = e0_in.ctx.clip_cnt;
            ws_o = e0_in.ctx.ws;
            ws_n = enc_scale;
            wsn_sel = BIAS ? ws_o : ws_n;
            c.wsn = wsn_sel;
            c.eclip = BIAS ? 1'b0 : enc_clip;
            sh_o = $signed({4'b0000, ws_o[7:2]}) + 10'sd34 - $signed({2'b00, e0_in.ctx.P});
            sh_n = $signed({4'b0000, ws_n[7:2]}) + 10'sd34 - $signed({2'b00, e0_in.ctx.P});
            sh_i = $signed({4'b0000, wsn_sel[7:2]}) + 10'sd34 - $signed({2'b00, e0_in.ctx.P});
            c.osh10 = sh_o;
            c.nsh10 = sh_n;
            c.sh10  = sh_i;
            nnv_o = 7'd4 + 7'(ws_o[1:0]);
            nnv_n = 7'd4 + 7'(ws_n[1:0]);
            for (int i = 0; i < N8; i++) begin
                c.wcn[i] = BIAS ? e0_in.ctx.wc[i] : enc_p[i];
                c.tgt[i] = e0_in.tgt[i];
                // old decode: decode_ev(wc, ws, P)
                code_o = e0_in.ctx.wc[i][2:0];
                hv = mag4(code_o);
                prodv = 7'(hv) * nnv_o;
                c.oprod[i] = $signed({57'd0, prodv});
                c.osign[i] = e0_in.ctx.wc[i][3];
                // new decode: decode_ev(enc_p, enc_scale, P)
                code_n = enc_p[i][2:0];
                hv = mag4(code_n);
                prodv = 7'(hv) * nnv_n;
                c.nprod[i] = $signed({57'd0, prodv});
                c.nsign[i] = enc_p[i][3];
            end
            e0p_ctx <= c;
        end
    end

    e0p_t e0c_ctx;
    logic e0c_v;
    always_ff @(posedge clk) begin : p_e0clamp
        e0p_t c, x;
        if (clr) begin e0c_ctx <= '0; e0c_v <= 1'b0; end
        else begin
            e0c_v <= e0p_v;
            x = e0p_t'(e0p_ctx);
            c = x;
            for (int i = 0; i < N8; i++) begin
                c.oshc[i] = shc10(x.osh10);
                c.nshc[i] = shc10(x.nsh10);
            end
            e0c_ctx <= c;
        end
    end

    logic [1:0] e0s_mode [2*N8];
    logic signed [63:0] e0s_v [2*N8];
    logic signed [8:0] e0s_s [2*N8];
    logic [8*N8-1:0] e0s_tag;
    logic [E0PW-1:0] e0s_ctx;
    logic e0s_ov;
    logic signed [63:0] e0s_q [2*N8];
    logic [8*N8-1:0] e0s_otag;
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            e0s_mode[2*i] = 2'd0;
            e0s_v[2*i] = $signed(e0c_ctx.oprod[i]);
            e0s_s[2*i] = $signed(e0c_ctx.oshc[i]);
            e0s_tag[4*(2*i) +: 4] = 4'd0;
            e0s_mode[2*i+1] = 2'd0;
            e0s_v[2*i+1] = $signed(e0c_ctx.nprod[i]);
            e0s_s[2*i+1] = $signed(e0c_ctx.nshc[i]);
            e0s_tag[4*(2*i+1) +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W(E0PW), .LANES(2*N8)) u_sh_e0 (
        .clk(clk), .clr(clr),
        .in_valid(e0c_v), .in_mode(e0s_mode), .in_v(e0s_v), .in_s(e0s_s), .in_tag(e0s_tag),
        .in_ctx(e0c_ctx), .out_valid(e0s_ov), .out_q(e0s_q), .out_tag(e0s_otag), .out_ctx(e0s_ctx));

    e0p_t e0q_ctx;
    logic e0q_v;
    always_ff @(posedge clk) begin : p_e0dec
        e0p_t c, x;
        if (clr) begin
            e0q_ctx <= '0;
            e0q_v <= 1'b0;
        end else begin
            e0q_v <= e0s_ov;
            x = e0p_t'(e0s_ctx);
            c = x;
            for (int i = 0; i < N8; i++) begin
                c.oprod[i] = x.osign[i] ? -$signed(e0s_q[2*i]) : $signed(e0s_q[2*i]);
                c.nprod[i] = x.nsign[i] ? -$signed(e0s_q[2*i+1]) : $signed(e0s_q[2*i+1]);
                c.oshc[i] = 9'sd0;
                c.nshc[i] = 9'sd0;
                c.osign[i] = 1'b0;
                c.nsign[i] = 1'b0;
            end
            e0q_ctx <= c;
        end
    end

    e0_t e0_ctx;
    logic e0_v;
    always_ff @(posedge clk) begin : p_e0
        e0_t c;
        e0p_t d;
        logic signed [63:0] oldd, newd, tgt, dwv;
        if (clr) begin
            e0_ctx <= '0;
            e0_v <= 1'b0;
        end else begin
            e0_v <= e0q_v;
            d = e0p_t'(e0q_ctx);
            c = '0;
            c.ph   = d.ph;
            c.sm   = d.sm;
            c.ec_m = d.ec_m;
            c.vm   = d.vm;
            c.ve   = d.ve;
            c.sqm  = d.sqm;
            c.sqe  = d.sqe;
            c.P    = d.P;
            c.at   = d.at;
            c.cap = d.cap;
            c.hot_cnt  = d.hot_cnt;
            c.clip_cnt = d.clip_cnt;
            c.wcn  = d.wcn;
            c.wsn  = d.wsn;
            c.enc_clip = d.eclip;
            c.i0l_s = shc10(d.sh10);
            c.nsmall = 7'd4 + 7'(d.wsn[1:0]);
            for (int i = 0; i < N8; i++) begin
                oldd = $signed(d.oprod[i]);
                newd = $signed(d.nprod[i]);
                tgt  = $signed(d.tgt[i]);
                dwv  = oldd - tgt;
                c.dw[i] = dwv;
                if (!BIAS) c.err[i] = $unsigned(tgt - newd);
                else       c.err[i] = 64'd0;
            end
            e0_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ stage I0 (pipelined)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic signed [N8-1:0][63:0]  level, bnd, nbnd, ev, mag;
        logic [N8-1:0][57:0]         emag;
        logic [N8-1:0][33:0]         mago, p2w;
        logic [N8-1:0][6:0]          sn;
        logic [N8-1:0]               clp, livei, esgn;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0]               gtb, ltnb;
        logic [N8-1:0]               vm_nz, err_nz, bnd_nz;
        logic [N8-1:0]               abs_sgn, abs_cy;
        logic [N8-1:0]               nb_cy;
        logic [N8-1:0][39:0]         blp;
    } i0w_t;
    localparam int unsigned I0WW = $bits(i0w_t);
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][30:0]         sqm;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [N8-1:0][6:0]          sn;
        logic [N8-1:0]               clp, livei;
    } i0s_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic signed [11:0]          cap;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [N8-1:0][10:0]         sqe;
        logic [7:0]                  P;
        logic signed [47:0]          at;
        logic [N8-1:0][6:0]          sn;
        logic [N8-1:0]               clp, livei;
    } i0d7_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic signed [11:0]          cap;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0]               clp, livei;
    } i0d10_t;

    // I0 stage 1: level = shift_clip(nsmall, sh)
    logic [1:0] i0l_mode [N8];
    logic signed [63:0] i0l_v [N8];
    logic signed [8:0] i0l_s [N8];
    logic [4*N8-1:0] i0l_tag;
    logic [E0W-1:0] i0l_ctx;
    logic i0l_ov;
    logic signed [63:0] i0l_q [N8];
    logic [4*N8-1:0] i0l_otag;
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            i0l_mode[i] = 2'd0;
            i0l_v[i] = $signed({57'd0, e0_ctx.nsmall});
            i0l_s[i] = $signed(e0_ctx.i0l_s);
            i0l_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W(E0W), .LANES(N8), .CTX_FF(1'b1)) u_sh_i0l (
        .clk(clk), .clr(clr),
        .in_valid(e0_v), .in_mode(i0l_mode), .in_v(i0l_v), .in_s(i0l_s), .in_tag(i0l_tag),
        .in_ctx(e0_ctx), .out_valid(i0l_ov), .out_q(i0l_q), .out_tag(i0l_otag), .out_ctx(i0l_ctx));

    i0w_t i0w1;
    logic i0w1_v;
        always_ff @(posedge clk) begin : p_i0_1
        i0w_t c;
        e0_t x;
        if (clr) begin
            i0w1 <= '0;
            i0w1_v <= 1'b0;
        end else begin
            i0w1_v <= i0l_ov;
            x = e0_t'(i0l_ctx);
            c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            for (int i = 0; i < N8; i++) begin
                c.level[i] = i0l_q[i];
                c.vm_nz[i] = |x.vm[i];
            end
            i0w1 <= c;
        end
    end

    i0w_t i0w2;
    logic i0w2_v;
    always_ff @(posedge clk) begin : p_i0_2
        i0w_t c, x;
        if (clr) begin i0w2 <= '0; i0w2_v <= 1'b0; end
        else begin
            i0w2_v <= i0w1_v;
            x = i0w1; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.vm_nz = x.vm_nz;
            for (int i = 0; i < N8; i++) begin
                c.bnd[i] = $signed(x.level[i]) <<< 6;
                c.nb_cy[i] = ~(|x.level[i][25:0]);
            end
            i0w2 <= c;
        end
    end

    i0w_t i0w3;
    logic i0w3_v;
    always_ff @(posedge clk) begin : p_i0_3
        i0w_t c, x;
        if (clr) begin i0w3 <= '0; i0w3_v <= 1'b0; end
        else begin
            i0w3_v <= i0w2_v;
            x = i0w2; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.vm_nz = x.vm_nz;
            c.bnd = x.bnd;
            for (int i = 0; i < N8; i++) begin
                logic [31:0] lo, hi;
                lo = x.bnd[i][31:0];
                hi = x.bnd[i][63:32];
                c.nbnd[i][31:0] = ~lo + 32'd1;
                c.nbnd[i][63:32] = ~hi + {31'd0, x.nb_cy[i]};
            end
            i0w3 <= c;
        end
    end

    i0w_t i0w4a;
    logic i0w4a_v;
    always_ff @(posedge clk) begin : p_i0_4a
        i0w_t c, x;
        logic signed [31:0] eh, bh, nh;
        logic [31:0] el, bl, nl;
        logic hi_gt, hi_eq, lo_gt, hi_lt, hi_eqn, lo_lt;
        if (clr) begin i0w4a <= '0; i0w4a_v <= 1'b0; end
        else begin
            i0w4a_v <= i0w3_v;
            x = i0w3; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.vm_nz = x.vm_nz;
            c.bnd = x.bnd;
            c.nbnd = x.nbnd;
            for (int i = 0; i < N8; i++) begin
                eh = $signed(x.err[i][63:32]);
                bh = $signed(x.bnd[i][63:32]);
                nh = $signed(x.nbnd[i][63:32]);
                el = x.err[i][31:0];
                bl = x.bnd[i][31:0];
                nl = x.nbnd[i][31:0];
                hi_gt = (eh > bh);
                hi_eq = (eh == bh);
                lo_gt = (el > bl);
                c.gtb[i] = hi_gt | (hi_eq & lo_gt);
                hi_lt = (eh < nh);
                hi_eqn = (eh == nh);
                lo_lt = (el < nl);
                c.ltnb[i] = hi_lt | (hi_eqn & lo_lt);
                c.err_nz[i] = |x.err[i];
                c.bnd_nz[i] = |x.bnd[i];
            end
            i0w4a <= c;
        end
    end

    i0w_t i0w4;
    logic i0w4_v;
    always_ff @(posedge clk) begin : p_i0_4
        i0w_t c, x;
        logic signed [63:0] errv, b, nb, evv;
        logic clp, livei;
        if (clr) begin i0w4 <= '0; i0w4_v <= 1'b0; end
        else begin
            i0w4_v <= i0w4a_v;
            x = i0w4a; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            for (int i = 0; i < N8; i++) begin
                errv = $signed(x.err[i]);
                b = $signed(x.bnd[i]);
                nb = $signed(x.nbnd[i]);
                if (x.gtb[i]) evv = b;
                else if (x.ltnb[i]) evv = nb;
                else evv = errv;
                clp = x.gtb[i] | x.ltnb[i];
                livei = x.vm_nz[i] && (clp ? x.bnd_nz[i] : x.err_nz[i]);
                c.ev[i] = $unsigned(evv);
                c.clp[i] = clp;
                c.livei[i] = livei;
            end
            i0w4 <= c;
        end
    end

    i0w_t i0w4b;
    logic i0w4b_v;
    always_ff @(posedge clk) begin : p_i0_4b
        i0w_t c, x;
        logic [31:0] lo;
        logic sg;
        if (clr) begin i0w4b <= '0; i0w4b_v <= 1'b0; end
        else begin
            i0w4b_v <= i0w4_v;
            x = i0w4; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.ev = x.ev;
            c.clp = x.clp;
            c.livei = x.livei;
            for (int i = 0; i < N8; i++) begin
                lo = x.ev[i][31:0];
                sg = x.ev[i][63];
                c.abs_sgn[i] = sg;
                c.abs_cy[i] = sg && (lo == 32'd0);
                c.mag[i][31:0] = sg ? (~lo + 32'd1) : lo;
                c.mag[i][63:32] = x.ev[i][63:32];
            end
            i0w4b <= c;
        end
    end

    i0w_t i0w5;
    logic i0w5_v;
    always_ff @(posedge clk) begin : p_i0_5
        i0w_t c, x;
        logic [31:0] hi_raw, hi_neg, hi_abs;
        if (clr) begin i0w5 <= '0; i0w5_v <= 1'b0; end
        else begin
            i0w5_v <= i0w4b_v;
            x = i0w4b; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.ev = x.ev;
            c.clp = x.clp;
            c.livei = x.livei;
            for (int i = 0; i < N8; i++) begin
                hi_raw = x.mag[i][63:32];
                hi_neg = ~hi_raw + {31'd0, x.abs_cy[i]};
                hi_abs = x.abs_sgn[i] ? hi_neg : hi_raw;
                c.mag[i] = {hi_abs, x.mag[i][31:0]};
            end
            i0w5 <= c;
        end
    end

    i0w_t i0w6a;
    logic i0w6a_v;
    always_ff @(posedge clk) begin : p_i0_6a
        i0w_t c, x;
        if (clr) begin i0w6a <= '0; i0w6a_v <= 1'b0; end
        else begin
            i0w6a_v <= i0w5_v;
            x = i0w5; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.ev = x.ev;
            c.clp = x.clp;
            c.livei = x.livei;
            for (int i = 0; i < N8; i++)
                c.blp[i] = bl7_s1(x.mag[i]);
            i0w6a <= c;
        end
    end

    i0w_t i0w6b;
    logic i0w6b_v;
    always_ff @(posedge clk) begin : p_i0_6b
        i0w_t c, x;
        if (clr) begin i0w6b <= '0; i0w6b_v <= 1'b0; end
        else begin
            i0w6b_v <= i0w6a_v;
            x = i0w6a; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.ev = x.ev;
            c.clp = x.clp;
            c.livei = x.livei;
            for (int i = 0; i < N8; i++)
                c.sn[i] = bl7_s2(x.blp[i]);
            i0w6b <= c;
        end
    end

    i0w_t i0w6;
    logic i0w6_v;
    always_ff @(posedge clk) begin : p_i0_6
        i0w_t c, x;
        logic [6:0] ble, snv;
        if (clr) begin i0w6 <= '0; i0w6_v <= 1'b0; end
        else begin
            i0w6_v <= i0w6b_v;
            x = i0w6b; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.ev = x.ev;
            c.clp = x.clp;
            c.livei = x.livei;
            for (int i = 0; i < N8; i++) begin
                ble = x.sn[i];
                if (ble > 7'd24) snv = 7'(ble - 7'd24);
                else snv = 7'd0;
                c.sn[i] = snv;
            end
            i0w6 <= c;
        end
    end

    logic [1:0] i0s_mode [N8];
    logic signed [63:0] i0s_v [N8];
    logic signed [8:0] i0s_s [N8];
    logic [4*N8-1:0] i0s_tag;
    logic [$bits(i0s_t)-1:0] i0s_ctx;
    logic i0s_ov;
    logic signed [63:0] i0s_q [N8];
    logic [4*N8-1:0] i0s_otag;
    i0s_t i0s_din;
    always_comb begin
        i0s_din = '0;
        i0s_din.ph = i0w6.ph;
        i0s_din.sm = i0w6.sm;
        i0s_din.ec_m = i0w6.ec_m;
        i0s_din.vm = i0w6.vm;
        i0s_din.ve = i0w6.ve;
        i0s_din.sqm = i0w6.sqm;
        i0s_din.sqe = i0w6.sqe;
        i0s_din.P = i0w6.P;
        i0s_din.at = i0w6.at;
        i0s_din.wcn = i0w6.wcn;
        i0s_din.wsn = i0w6.wsn;
        i0s_din.cap = i0w6.cap;
        i0s_din.dw = i0w6.dw;
        i0s_din.err = i0w6.err;
        i0s_din.hot_cnt = i0w6.hot_cnt;
        i0s_din.clip_cnt = i0w6.clip_cnt;
        i0s_din.enc_clip = i0w6.enc_clip;
        i0s_din.sn = i0w6.sn;
        i0s_din.clp = i0w6.clp;
        i0s_din.livei = i0w6.livei;
        for (int i = 0; i < N8; i++) begin
            i0s_mode[i] = 2'd0;
            i0s_v[i] = $signed(i0w6.ev[i]);
            i0s_s[i] = -$signed({2'b00, i0w6.sn[i]});
            i0s_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W($bits(i0s_t)), .LANES(N8), .CTX_FF(1'b1)) u_sh_i0s (
        .clk(clk), .clr(clr),
        .in_valid(i0w6_v), .in_mode(i0s_mode), .in_v(i0s_v), .in_s(i0s_s), .in_tag(i0s_tag),
        .in_ctx(i0s_din), .out_valid(i0s_ov), .out_q(i0s_q), .out_tag(i0s_otag), .out_ctx(i0s_ctx));

    i0w_t i0w7;
    logic i0w7_v;
    always_ff @(posedge clk) begin : p_i0_7
        i0w_t c;
        i0s_t x;
        if (clr) begin i0w7 <= '0; i0w7_v <= 1'b0; end
        else begin
            i0w7_v <= i0s_ov;
            x = i0s_t'(i0s_ctx); c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.sqm = x.sqm; c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.sn = x.sn; c.clp = x.clp; c.livei = x.livei;
            for (int i = 0; i < N8; i++) c.mag[i] = $unsigned(i0s_q[i]);
            i0w7 <= c;
        end
    end

    // I0 multiply 1: enw * sqmw (26 x 32 -> 58)
    logic signed [57:0] i0_m1 [N8];
    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_i0m1
            opt_mul_s #(.AW(26), .BW(32), .OW(58)) u_m1 (
                .clk(clk), .clr(clr),
                .a($signed(i0w7.mag[gi][25:0])), .b($signed({1'b0, i0w7.sqm[gi]})), .q(i0_m1[gi]));
        end
    endgenerate

    i0d7_t i0w7_s, i0w7d;
    logic i0w7dv;
    always_comb begin
        i0w7_s = '0;
        i0w7_s.ph = i0w7.ph;
        i0w7_s.sm = i0w7.sm;
        i0w7_s.ec_m = i0w7.ec_m;
        i0w7_s.vm = i0w7.vm;
        i0w7_s.ve = i0w7.ve;
        i0w7_s.cap = i0w7.cap;
        i0w7_s.wcn = i0w7.wcn;
        i0w7_s.wsn = i0w7.wsn;
        i0w7_s.dw = i0w7.dw;
        i0w7_s.err = i0w7.err;
        i0w7_s.hot_cnt = i0w7.hot_cnt;
        i0w7_s.clip_cnt = i0w7.clip_cnt;
        i0w7_s.enc_clip = i0w7.enc_clip;
        i0w7_s.sqe = i0w7.sqe;
        i0w7_s.P = i0w7.P;
        i0w7_s.at = i0w7.at;
        i0w7_s.sn = i0w7.sn;
        i0w7_s.clp = i0w7.clp;
        i0w7_s.livei = i0w7.livei;
    end
    opt_dly #(.W($bits(i0d7_t)), .L(L_MUL)) u_dly_i0w7 (.clk(clk), .din(i0w7_s), .dout(i0w7d));
    opt_vld_dly #(.L(L_MUL)) u_vd_i0w7 (.clk(clk), .clr(clr), .din(i0w7_v), .dout(i0w7dv));

    i0w_t i0w8;
    logic i0w8_v;
    always_ff @(posedge clk) begin : p_i0_8
        i0w_t c;
        i0d7_t x;
        logic [57:0] uq, mg;
        logic sgn;
        if (clr) begin i0w8 <= '0; i0w8_v <= 1'b0; end
        else begin
            i0w8_v <= i0w7dv;
            x = i0d7_t'(i0w7d); c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.sqe = x.sqe; c.P = x.P; c.at = x.at;
            c.sn = x.sn; c.clp = x.clp; c.livei = x.livei;
            for (int i = 0; i < N8; i++) begin
                uq = $unsigned(i0_m1[i]);
                sgn = i0_m1[i][57];
                if (sgn) mg = ~uq + 58'd1;
                else mg = uq;
                c.emag[i] = mg;
                c.esgn[i] = sgn;
            end
            i0w8 <= c;
        end
    end

    i0w_t i0w9;
    logic i0w9_v;
    always_ff @(posedge clk) begin : p_i0_9
        i0w_t c, x;
        logic [58:0] sum;
        logic [33:0] mg34;
        logic signed [31:0] Pv, sn32, sev32, e1i;
        logic signed [10:0] sevv;
        if (clr) begin i0w9 <= '0; i0w9_v <= 1'b0; end
        else begin
            i0w9_v <= i0w8_v;
            x = i0w8; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.at = x.at;
            c.clp = x.clp; c.livei = x.livei;
            c.esgn = x.esgn;
            Pv = $signed({24'd0, x.P});
            for (int i = 0; i < N8; i++) begin
                sum = {1'b0, x.emag[i]} + 59'd8388608;
                mg34 = sum[57:24];
                c.mago[i] = mg34;
                sevv = $signed(x.sqe[i]);
                sev32 = $signed({{21{sevv[10]}}, sevv});
                sn32 = $signed({25'd0, x.sn[i]});
                e1i = Pv - 32'sd64 + sn32 + sev32;
                c.e2i[i] = 16'(e1i);
            end
            i0w9 <= c;
        end
    end

    i0w_t i0w10;
    logic i0w10_v;
    always_ff @(posedge clk) begin : p_i0_10
        i0w_t c, x;
        logic signed [33:0] mv;
        if (clr) begin i0w10 <= '0; i0w10_v <= 1'b0; end
        else begin
            i0w10_v <= i0w9_v;
            x = i0w9; c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.at = x.at;
            c.clp = x.clp; c.livei = x.livei;
            c.e2i = x.e2i;
            for (int i = 0; i < N8; i++) begin
                mv = $signed(x.mago[i]);
                if (x.esgn[i]) c.p2w[i] = $unsigned(-mv);
                else c.p2w[i] = $unsigned(mv);
            end
            i0w10 <= c;
        end
    end

    // I0 multiply 2: p2w * at (34 x 48 -> 64)
    logic signed [63:0] i0_m2 [N8];
    generate
        for (genvar gi = 0; gi < N8; gi++) begin : g_i0m2
            opt_mul_s #(.AW(34), .BW(48), .OW(64)) u_m2 (
                .clk(clk), .clr(clr),
                .a($signed(i0w10.p2w[gi])), .b($signed(i0w10.at)), .q(i0_m2[gi]));
        end
    endgenerate

    i0d10_t i0w10_s, i0w10d;
    logic i0w10dv;
    always_comb begin
        i0w10_s = '0;
        i0w10_s.ph = i0w10.ph;
        i0w10_s.sm = i0w10.sm;
        i0w10_s.ec_m = i0w10.ec_m;
        i0w10_s.vm = i0w10.vm;
        i0w10_s.ve = i0w10.ve;
        i0w10_s.cap = i0w10.cap;
        i0w10_s.wcn = i0w10.wcn;
        i0w10_s.wsn = i0w10.wsn;
        i0w10_s.dw = i0w10.dw;
        i0w10_s.err = i0w10.err;
        i0w10_s.hot_cnt = i0w10.hot_cnt;
        i0w10_s.clip_cnt = i0w10.clip_cnt;
        i0w10_s.enc_clip = i0w10.enc_clip;
        i0w10_s.e2i = i0w10.e2i;
        i0w10_s.clp = i0w10.clp;
        i0w10_s.livei = i0w10.livei;
    end
    opt_dly #(.W($bits(i0d10_t)), .L(L_MUL)) u_dly_i0w10 (.clk(clk), .din(i0w10_s), .dout(i0w10d));
    opt_vld_dly #(.L(L_MUL)) u_vd_i0w10 (.clk(clk), .clr(clr), .din(i0w10_v), .dout(i0w10dv));

    i0_t i0_ctx;
    logic i0_v;
    always_ff @(posedge clk) begin : p_i0
        i0_t c;
        i0d10_t x;
        logic signed [63:0] p2v;
        int unsigned icnt;
        if (clr) begin
            i0_ctx <= '0;
            i0_v <= 1'b0;
        end else begin
            i0_v <= i0w10dv;
            x = i0d10_t'(i0w10d);
            c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            icnt = 0;
            for (int i = 0; i < N8; i++) begin
                if (BIAS) begin
                    c.v2[i] = 64'd0;
                    c.e2i[i] = 16'd0;
                    c.inj_lane[i] = 1'b0;
                end else begin
                    p2v = $signed(i0_m2[i]);
                    if (!x.livei[i]) p2v = 64'sd0;
                    c.v2[i] = $unsigned(p2v);
                    c.e2i[i] = x.e2i[i];
                    c.inj_lane[i] = x.clp[i];
                    if (x.clp[i]) icnt++;
                end
            end
            c.inj_cnt = BIAS ? 5'd0 : 5'(icnt);
            i0_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ P3 blocks (pipelined keys)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0][31:0]         sm_lo, v2_lo;
        logic [N8-1:0][31:0]         sm_hi, v2_hi;
        logic [N8-1:0]               sm_sgn, v2_sgn;
        logic [N8-1:0]               sm_cy, v2_cy;
        logic [N8-1:0]               sm_nz, v2_nz;
        logic [N8-1:0][3:0]          sm_part, v2_part;
        logic [4:0]                  inj_cnt;
    } p3k0_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0][63:0]         sm_abs, v2_abs;
        logic [N8-1:0]               sm_nz, v2_nz;
        logic [4:0]                  inj_cnt;
    } p3k1_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0]               sm_nz, v2_nz;
        logic [N8-1:0][39:0]         smp, v2p;
        logic [4:0]                  inj_cnt;
    } p3k2a_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][15:0]         e2i;
        logic [N8-1:0]               sm_nz, v2_nz;
        logic [N8-1:0][6:0]          bls, blv;
        logic [4:0]                  inj_cnt;
    } p3k2b_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [4:0]                  inj_key;
        logic signed [N8-1:0][16:0]  t0, t1;
    } p3k3a_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [4:0]                  inj_key;
        logic signed [N8-1:0][16:0]  km;
    } p3k3b_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [4:0]                  inj_key;
        logic signed [N8-1:0][16:0]  km;
        logic                        sel;
        logic signed [16:0]          top_key;
    } p3k3_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [16:0]          top_key;
        logic [4:0]                  inj_key;
    } p3c_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [16:0]          top_key;
        logic [4:0]                  inj_key;
    } p3m_t;

    p3k0_t p3k0;
    logic p3k0_v;
    always_ff @(posedge clk) begin : p_p3k0
        p3k0_t c;
        logic sg;
        logic [31:0] lo;
        if (clr) begin p3k0 <= '0; p3k0_v <= 1'b0; end
        else begin
            p3k0_v <= i0_v;
            c = '0;
            c.ph = i0_ctx.ph;
            c.ec_m = i0_ctx.ec_m;
            c.e2i = i0_ctx.e2i;
            c.inj_cnt = i0_ctx.inj_cnt;
            for (int i = 0; i < N8; i++) begin
                c.sm_part[i][0] = |i0_ctx.sm[i][15:0];
                c.sm_part[i][1] = |i0_ctx.sm[i][31:16];
                c.sm_part[i][2] = |i0_ctx.sm[i][47:32];
                c.sm_part[i][3] = |i0_ctx.sm[i][63:48];
                c.v2_part[i][0] = |i0_ctx.v2[i][15:0];
                c.v2_part[i][1] = |i0_ctx.v2[i][31:16];
                c.v2_part[i][2] = |i0_ctx.v2[i][47:32];
                c.v2_part[i][3] = |i0_ctx.v2[i][63:48];
                sg = i0_ctx.sm[i][63];
                lo = i0_ctx.sm[i][31:0];
                c.sm_sgn[i] = sg;
                c.sm_lo[i] = sg ? (~lo + 32'd1) : lo;
                c.sm_hi[i] = i0_ctx.sm[i][63:32];
                c.sm_cy[i] = sg && (lo == 32'd0);
                sg = i0_ctx.v2[i][63];
                lo = i0_ctx.v2[i][31:0];
                c.v2_sgn[i] = sg;
                c.v2_lo[i] = sg ? (~lo + 32'd1) : lo;
                c.v2_hi[i] = i0_ctx.v2[i][63:32];
                c.v2_cy[i] = sg && (lo == 32'd0);
            end
            p3k0 <= c;
        end
    end

    p3k1_t p3k1;
    logic p3k1_v;
    always_ff @(posedge clk) begin : p_p3k1
        p3k1_t c;
        p3k0_t x;
        logic [31:0] sh, sv;
        if (clr) begin p3k1 <= '0; p3k1_v <= 1'b0; end
        else begin
            p3k1_v <= p3k0_v;
            x = p3k0_t'(p3k0);
            c = '0;
            c.ph = x.ph;
            c.ec_m = x.ec_m;
            c.e2i = x.e2i;
            c.inj_cnt = x.inj_cnt;
            for (int i = 0; i < N8; i++) begin
                c.sm_nz[i] = |x.sm_part[i];
                c.v2_nz[i] = |x.v2_part[i];
                sh = x.sm_sgn[i] ? (~x.sm_hi[i] + {31'd0, x.sm_cy[i]}) : x.sm_hi[i];
                sv = x.v2_sgn[i] ? (~x.v2_hi[i] + {31'd0, x.v2_cy[i]}) : x.v2_hi[i];
                c.sm_abs[i] = {sh, x.sm_lo[i]};
                c.v2_abs[i] = {sv, x.v2_lo[i]};
            end
            p3k1 <= c;
        end
    end

    p3k2a_t p3k2a;
    logic p3k2a_v;
    always_ff @(posedge clk) begin : p_p3k2a
        p3k2a_t c;
        p3k1_t x;
        if (clr) begin p3k2a <= '0; p3k2a_v <= 1'b0; end
        else begin
            p3k2a_v <= p3k1_v;
            x = p3k1_t'(p3k1);
            c = '0;
            c.ph = x.ph; c.ec_m = x.ec_m; c.e2i = x.e2i;
            c.sm_nz = x.sm_nz; c.v2_nz = x.v2_nz; c.inj_cnt = x.inj_cnt;
            for (int i = 0; i < N8; i++) begin
                c.smp[i] = bl7_s1(x.sm_abs[i]);
                c.v2p[i] = bl7_s1(x.v2_abs[i]);
            end
            p3k2a <= c;
        end
    end

    p3k2b_t p3k2b;
    logic p3k2b_v;
    always_ff @(posedge clk) begin : p_p3k2b
        p3k2b_t c;
        p3k2a_t x;
        if (clr) begin p3k2b <= '0; p3k2b_v <= 1'b0; end
        else begin
            p3k2b_v <= p3k2a_v;
            x = p3k2a_t'(p3k2a);
            c = '0;
            c.ph = x.ph; c.ec_m = x.ec_m; c.e2i = x.e2i;
            c.sm_nz = x.sm_nz; c.v2_nz = x.v2_nz; c.inj_cnt = x.inj_cnt;
            for (int i = 0; i < N8; i++) begin
                c.bls[i] = bl7_s2(x.smp[i]);
                c.blv[i] = bl7_s2(x.v2p[i]);
            end
            p3k2b <= c;
        end
    end

    p3k3a_t p3k3a;
    logic p3k3a_v;
    always_ff @(posedge clk) begin : p_p3k3a
        p3k3a_t c;
        p3k2b_t x;
        logic signed [16:0] ecm, e2i, bls17, blv17;
        if (clr) begin p3k3a <= '0; p3k3a_v <= 1'b0; end
        else begin
            p3k3a_v <= p3k2b_v;
            x = p3k2b_t'(p3k2b);
            c = '0;
            c.ph = x.ph; c.inj_key = x.inj_cnt;
            ecm = $signed(x.ec_m[16:0]);
            for (int i = 0; i < N8; i++) begin
                e2i = $signed({{1{x.e2i[i][15]}}, x.e2i[i]});
                bls17 = $signed({10'd0, x.bls[i]});
                blv17 = $signed({10'd0, x.blv[i]});
                c.t0[i] = x.sm_nz[i] ? (ecm + bls17) : NEG17;
                c.t1[i] = x.v2_nz[i] ? (e2i + blv17) : NEG17;
            end
            p3k3a <= c;
        end
    end

    p3k3b_t p3k3b;
    logic p3k3b_v;
    always_ff @(posedge clk) begin : p_p3k3b
        p3k3b_t c;
        p3k3a_t x;
        if (clr) begin p3k3b <= '0; p3k3b_v <= 1'b0; end
        else begin
            p3k3b_v <= p3k3a_v;
            x = p3k3a_t'(p3k3a);
            c = '0;
            c.ph = x.ph; c.inj_key = x.inj_key;
            for (int i = 0; i < N8; i++)
                c.km[i] = ($signed(x.t0[i]) >= $signed(x.t1[i])) ? $signed(x.t0[i]) : $signed(x.t1[i]);
            p3k3b <= c;
        end
    end

    p3k3_t p3k3;
    logic p3k3_v;
    always_ff @(posedge clk) begin : p_p3k3
        p3k3_t c;
        p3k3b_t x;
        logic signed [16:0] mx;
        if (clr) begin p3k3 <= '0; p3k3_v <= 1'b0; end
        else begin
            p3k3_v <= p3k3b_v;
            x = p3k3b_t'(p3k3b);
            c = '0;
            c.ph = x.ph;
            c.inj_key = x.inj_key;
            if (N8 == 2) begin
                c.km = x.km;
                c.sel = ($signed(x.km[1]) > $signed(x.km[0]));
            end else begin
                mx = NEG17;
                for (int i = 0; i < N8; i++)
                    if ($signed(x.km[i]) > mx) mx = $signed(x.km[i]);
                c.top_key = mx;
            end
            p3k3 <= c;
        end
    end

    p3m_t p3m;
    logic p3m_v;
    always_ff @(posedge clk) begin : p_p3m
        p3m_t c;
        p3k3_t x;
        if (clr) begin p3m <= '0; p3m_v <= 1'b0; end
        else begin
            p3m_v <= p3k3_v;
            x = p3k3_t'(p3k3);
            c = '0;
            c.ph = x.ph;
            c.inj_key = x.inj_key;
            c.top_key = (N8 == 2) ? (x.sel ? $signed(x.km[1]) : $signed(x.km[0])) : $signed(x.top_key);
            p3m <= c;
        end
    end

    p3c_t p3c;
    logic p3c_v;
    always_ff @(posedge clk) begin : p_p3c
        p3c_t c;
        p3m_t x;
        logic signed [16:0] mx;
        if (clr) begin p3c <= '0; p3c_v <= 1'b0; end
        else begin
            p3c_v <= p3m_v;
            x = p3m_t'(p3m);
            c = '0;
            c.ph = x.ph;
            c.inj_key = x.inj_key;
            mx = $signed(x.top_key);
            if (mx[16] && !(&mx[15:9])) mx = NEG17;
            c.top_key = mx;
            p3c <= c;
        end
    end

    logic p3t_ov, p3t_od;
    logic [PHW-1:0] p3t_oph;
    logic signed [16:0] p3_top_red;
    opt_blk_core #(.W(1), .KW(17), .NB(NB), .PHW(PHW), .OP(0)) u_p3_top_core (
        .clk(clk), .clr(clr),
        .in_valid(p3c_v), .in_ph(p3c.ph), .in_data(1'b0), .in_key(p3c.top_key),
        .out_valid(p3t_ov), .out_ph(p3t_oph), .out_data(p3t_od), .out_red(p3_top_red));

    logic p3i_ov, p3i_od;
    logic [PHW-1:0] p3i_oph;
    logic [4:0] p3_inj_red;
    opt_blk_core #(.W(1), .KW(5), .NB(NB), .PHW(PHW), .OP(2)) u_p3_inj_core (
        .clk(clk), .clr(clr),
        .in_valid(p3c_v), .in_ph(p3c.ph), .in_data(1'b0), .in_key(p3c.inj_key),
        .out_valid(p3i_ov), .out_ph(p3i_oph), .out_data(p3i_od), .out_red(p3_inj_red));

    typedef struct packed {
        logic signed [16:0] top_minus;
        logic               top_isneg;
        logic [4:0]         inj;
    } p3r_t;
    p3r_t p3r;
    always_ff @(posedge clk) begin : p_p3r
        if (clr) p3r <= '0;
        else begin
            p3r.top_minus <= $signed(p3_top_red) - 17'sd60;
            p3r.top_isneg <= ($signed(p3_top_red) == NEG17);
            p3r.inj <= p3_inj_red;
        end
    end

    i0_t i0_dly;
    logic i0_vd;
    localparam int unsigned P3_D = 10 + NB;
    opt_dly #(.W(I0W), .L(P3_D)) u_dly_i0 (.clk(clk), .din(i0_ctx), .dout(i0_dly));
    opt_vld_dly #(.L(P3_D)) u_vd_i0 (.clk(clk), .clr(clr), .din(i0_v), .dout(i0_vd));

    // ------------------------------------------------------------------ stage I2 (pipelined shifts)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [4:0]                  inj_cnt;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic signed [N8-1:0][63:0]  sm, v2;
        logic signed [N8-1:0][8:0]   shsm, shv2;
    } i2p_t;
    localparam int unsigned I2PW = $bits(i2p_t);
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [4:0]                  inj_cnt;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
    } i2s_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic signed [31:0]          ec2;
        logic [N8-1:0][15:0]         e2i;
        logic [4:0]                  inj_in;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic [N8-1:0][63:0]         sm, v2;
    } i2a_t;

    i2a_t i2a_ctx;
    logic i2a_v;
    always_ff @(posedge clk) begin : p_i2a
        i2a_t c;
        i0_t d;
        logic signed [31:0] ec2;
        if (clr) begin i2a_ctx <= '0; i2a_v <= 1'b0; end
        else begin
            i2a_v <= i0_vd;
            d = i0_t'(i0_dly);
            c = '0;
            c.ph = d.ph;
            c.ec_m = d.ec_m;
            c.e2i = d.e2i;
            c.inj_in = p3r.inj;
            c.vm = d.vm; c.ve = d.ve;
            c.wcn = d.wcn; c.wsn = d.wsn; c.cap = d.cap;
            c.dw = d.dw; c.err = d.err; c.hot_cnt = d.hot_cnt; c.clip_cnt = d.clip_cnt;
            c.enc_clip = d.enc_clip;
            c.sm = d.sm;
            c.v2 = d.v2;
            ec2 = p3r.top_isneg ? 32'sd0 : $signed({{15{p3r.top_minus[16]}}, p3r.top_minus});
            c.ec2 = ec2;
            i2a_ctx <= c;
        end
    end

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [4:0]                  inj_cnt;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic                        enc_clip;
        logic signed [N8-1:0][63:0]  sm, v2;
        logic signed [N8-1:0][17:0]  shsm_r, shv2_r;
    } i2p0_t;

    i2p0_t i2p0_ctx;
    logic i2p0_v;
    always_ff @(posedge clk) begin : p_i2p0
        i2p0_t c;
        i2a_t x;
        logic signed [17:0] ec18, ec218, e2i18;
        if (clr) begin i2p0_ctx <= '0; i2p0_v <= 1'b0; end
        else begin
            i2p0_v <= i2a_v;
            x = i2a_t'(i2a_ctx);
            c = '0;
            c.ph = x.ph;
            c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            ec18  = $signed(x.ec_m[17:0]);
            ec218 = $signed({{1{x.ec2[16]}}, x.ec2[16:0]});
            for (int i = 0; i < N8; i++) begin
                c.sm[i] = x.sm[i];
                c.v2[i] = x.v2[i];
                e2i18 = $signed({{2{x.e2i[i][15]}}, x.e2i[i]});
                if (BIAS) begin
                    c.shsm_r[i] = 18'sd0;
                    c.shv2_r[i] = 18'sd0;
                end else begin
                    c.shsm_r[i] = ec18 - ec218;
                    c.shv2_r[i] = e2i18 - ec218;
                end
            end
            if (BIAS) begin
                c.ec_m = x.ec_m;
                c.inj_cnt = 5'd0;
            end else begin
                c.ec_m = x.ec2;
                c.inj_cnt = x.inj_in;
            end
            i2p0_ctx <= c;
        end
    end

    i2p_t i2p_ctx;
    logic i2p_v;
    always_ff @(posedge clk) begin : p_i2pre
        i2p_t c;
        i2p0_t x;
        if (clr) begin i2p_ctx <= '0; i2p_v <= 1'b0; end
        else begin
            i2p_v <= i2p0_v;
            x = i2p0_t'(i2p0_ctx);
            c = '0;
            c.ph = x.ph;
            c.ec_m = x.ec_m;
            c.inj_cnt = x.inj_cnt;
            c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            for (int i = 0; i < N8; i++) begin
                c.sm[i] = x.sm[i];
                c.v2[i] = x.v2[i];
                c.shsm[i] = shc18($signed(x.shsm_r[i]));
                c.shv2[i] = shc18($signed(x.shv2_r[i]));
            end
            i2p_ctx <= c;
        end
    end

    logic [1:0] i2s_mode [2*N8];
    logic signed [63:0] i2s_v [2*N8];
    logic signed [8:0] i2s_s [2*N8];
    logic [8*N8-1:0] i2s_tag;
    logic [$bits(i2s_t)-1:0] i2s_ctx;
    logic i2s_ov;
    logic signed [63:0] i2s_q [2*N8];
    logic [8*N8-1:0] i2s_otag;
    i2s_t i2s_din;
    always_comb begin
        i2s_din = '0;
        i2s_din.ph = i2p_ctx.ph;
        i2s_din.ec_m = i2p_ctx.ec_m;
        i2s_din.inj_cnt = i2p_ctx.inj_cnt;
        i2s_din.vm = i2p_ctx.vm;
        i2s_din.ve = i2p_ctx.ve;
        i2s_din.wcn = i2p_ctx.wcn;
        i2s_din.wsn = i2p_ctx.wsn;
        i2s_din.cap = i2p_ctx.cap;
        i2s_din.dw = i2p_ctx.dw;
        i2s_din.err = i2p_ctx.err;
        i2s_din.hot_cnt = i2p_ctx.hot_cnt;
        i2s_din.clip_cnt = i2p_ctx.clip_cnt;
        i2s_din.enc_clip = i2p_ctx.enc_clip;
        for (int i = 0; i < N8; i++) begin
            i2s_mode[2*i] = 2'd0;
            i2s_v[2*i] = $signed(i2p_ctx.sm[i]);
            i2s_s[2*i] = $signed(i2p_ctx.shsm[i]);
            i2s_tag[4*(2*i) +: 4] = 4'd0;
            i2s_mode[2*i+1] = 2'd0;
            i2s_v[2*i+1] = BIAS ? 64'sd0 : $signed(i2p_ctx.v2[i]);
            i2s_s[2*i+1] = $signed(i2p_ctx.shv2[i]);
            i2s_tag[4*(2*i+1) +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W($bits(i2s_t)), .LANES(2*N8), .CTX_FF(1'b1)) u_sh_i2 (
        .clk(clk), .clr(clr),
        .in_valid(i2p_v), .in_mode(i2s_mode), .in_v(i2s_v), .in_s(i2s_s), .in_tag(i2s_tag),
        .in_ctx(i2s_din), .out_valid(i2s_ov), .out_q(i2s_q), .out_tag(i2s_otag), .out_ctx(i2s_ctx));

    i2_t i2_ctx;
    logic i2_v;
    always_ff @(posedge clk) begin : p_i2
        i2_t c;
        i2s_t x;
        logic signed [63:0] sum;
        if (clr) begin i2_ctx <= '0; i2_v <= 1'b0; end
        else begin
            i2_v <= i2s_ov;
            x = i2s_t'(i2s_ctx);
            c = '0;
            c.ph = x.ph;
            c.ec_m = x.ec_m;
            c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.enc_clip = x.enc_clip;
            c.inj_cnt = x.inj_cnt;
            for (int i = 0; i < N8; i++) begin
                sum = $signed(i2s_q[2*i]) + $signed(i2s_q[2*i+1]);
                c.sm[i] = $unsigned(sum);
            end
            i2_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ P4 blocks (pipelined keys)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm_abs;
        logic                        ec;
    } p4k1_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][39:0]         blp;
        logic                        ec;
    } p4k2_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][6:0]          bl;
        logic                        ec;
    } p4k3_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [6:0]                  bl_key;
        logic                        ec;
    } p4kf_t;

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][31:0]         lo_abs, hi_raw;
        logic [N8-1:0]               sgn, lo_cy;
        logic                        ec;
    } p4k0_t;
    p4k0_t p4k0;
    logic p4k0_v;
    always_ff @(posedge clk) begin : p_p4k0
        p4k0_t c;
        logic sg;
        logic [31:0] lo;
        if (clr) begin p4k0 <= '0; p4k0_v <= 1'b0; end
        else begin
            p4k0_v <= i2_v;
            c = '0;
            c.ph = i2_ctx.ph;
            c.ec = i2_ctx.enc_clip;
            for (int i = 0; i < N8; i++) begin
                sg = i2_ctx.sm[i][63];
                lo = i2_ctx.sm[i][31:0];
                c.sgn[i] = sg;
                c.lo_abs[i] = sg ? (~lo + 32'd1) : lo;
                c.lo_cy[i] = sg && (lo == 32'd0);
                c.hi_raw[i] = i2_ctx.sm[i][63:32];
            end
            p4k0 <= c;
        end
    end

    p4k1_t p4k1;
    logic p4k1_v;
    always_ff @(posedge clk) begin : p_p4k1
        p4k1_t c;
        p4k0_t x;
        logic [31:0] sh;
        if (clr) begin p4k1 <= '0; p4k1_v <= 1'b0; end
        else begin
            p4k1_v <= p4k0_v;
            x = p4k0_t'(p4k0);
            c = '0;
            c.ph = x.ph;
            c.ec = x.ec;
            for (int i = 0; i < N8; i++) begin
                sh = x.sgn[i] ? (~x.hi_raw[i] + {31'd0, x.lo_cy[i]}) : x.hi_raw[i];
                c.sm_abs[i] = {sh, x.lo_abs[i]};
            end
            p4k1 <= c;
        end
    end

    p4k2_t p4k2;
    logic p4k2_v;
    always_ff @(posedge clk) begin : p_p4k2
        p4k2_t c;
        p4k1_t x;
        if (clr) begin p4k2 <= '0; p4k2_v <= 1'b0; end
        else begin
            p4k2_v <= p4k1_v;
            x = p4k1_t'(p4k1);
            c = '0;
            c.ph = x.ph; c.ec = x.ec;
            for (int i = 0; i < N8; i++)
                c.blp[i] = bl7_s1(x.sm_abs[i]);
            p4k2 <= c;
        end
    end

    p4k3_t p4k3;
    logic p4k3_v;
    always_ff @(posedge clk) begin : p_p4k3
        p4k3_t c;
        p4k2_t x;
        if (clr) begin p4k3 <= '0; p4k3_v <= 1'b0; end
        else begin
            p4k3_v <= p4k2_v;
            x = p4k2_t'(p4k2);
            c = '0;
            c.ph = x.ph; c.ec = x.ec;
            for (int i = 0; i < N8; i++)
                c.bl[i] = bl7_s2(x.blp[i]);
            p4k3 <= c;
        end
    end

    p4kf_t p4kf;
    logic p4kf_v;
    always_ff @(posedge clk) begin : p_p4kf
        p4kf_t c;
        p4k3_t x;
        logic [6:0] mx;
        if (clr) begin p4kf <= '0; p4kf_v <= 1'b0; end
        else begin
            p4kf_v <= p4k3_v;
            x = p4k3_t'(p4k3);
            c = '0;
            c.ph = x.ph; c.ec = x.ec;
            mx = 7'd0;
            for (int i = 0; i < N8; i++)
                if (x.bl[i] > mx) mx = x.bl[i];
            c.bl_key = mx;
            p4kf <= c;
        end
    end

    logic p4b_ov, p4b_od;
    logic [PHW-1:0] p4b_oph;
    logic [6:0] p4_bl_red;
    opt_blk_core #(.W(1), .KW(7), .NB(NB), .PHW(PHW), .OP(4)) u_p4_bl_core (
        .clk(clk), .clr(clr),
        .in_valid(p4kf_v), .in_ph(p4kf.ph), .in_data(1'b0), .in_key(p4kf.bl_key),
        .out_valid(p4b_ov), .out_ph(p4b_oph), .out_data(p4b_od), .out_red(p4_bl_red));

    logic p4e_ov, p4e_od;
    logic [PHW-1:0] p4e_oph;
    logic p4_eclip_red;
    opt_blk_core #(.W(1), .KW(1), .NB(NB), .PHW(PHW), .OP(3)) u_p4_eclip_core (
        .clk(clk), .clr(clr),
        .in_valid(p4kf_v), .in_ph(p4kf.ph), .in_data(1'b0), .in_key(p4kf.ec),
        .out_valid(p4e_ov), .out_ph(p4e_oph), .out_data(p4e_od), .out_red(p4_eclip_red));

    i2_t i2_dly;
    logic i2_vd;
    localparam int unsigned P4_D = 5 + NB;
    opt_dly #(.W(I2W), .L(P4_D)) u_dly_i2 (.clk(clk), .din(i2_ctx), .dout(i2_dly));
    opt_vld_dly #(.L(P4_D)) u_vd_i2 (.clk(clk), .clr(clr), .din(i2_v), .dout(i2_vd));

    // ------------------------------------------------------------------ stage B0 (pipelined shift and overflow)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [4:0]                  inj_cnt;
        logic                        enc_clip;
        logic signed [7:0]           bs;
        logic                        bover;
        logic [N8-1:0][63:0]         aq;
    } b0w_t;
    localparam int unsigned B0WW = $bits(b0w_t);

    b0w_t b0a_ctx;
    logic b0a_v;
    always_ff @(posedge clk) begin : p_b0a
        b0w_t c;
        i2_t d;
        logic signed [7:0] s0;
        logic [6:0] blA;
        if (clr) begin b0a_ctx <= '0; b0a_v <= 1'b0; end
        else begin
            b0a_v <= i2_vd;
            d = i2_t'(i2_dly);
            c = '0;
            c.ph = d.ph; c.sm = d.sm; c.ec_m = d.ec_m; c.vm = d.vm; c.ve = d.ve;
            c.wcn = d.wcn; c.wsn = d.wsn; c.cap = d.cap;
            c.dw = d.dw; c.err = d.err; c.hot_cnt = d.hot_cnt; c.clip_cnt = d.clip_cnt;
            c.inj_cnt = d.inj_cnt;
            c.enc_clip = p4_eclip_red;
            blA = p4_bl_red;
            if (blA > 7'(MBITS - 1)) s0 = 8'(blA - 7'(MBITS - 1));
            else s0 = 8'sd0;
            c.bs = s0;
            c.bover = 1'b0;
            b0a_ctx <= c;
        end
    end

    logic [1:0] b0s_mode [N8];
    logic signed [63:0] b0s_v [N8];
    logic signed [8:0] b0s_s [N8];
    logic [4*N8-1:0] b0s_tag;
    logic [B0WW-1:0] b0s_ctx;
    logic b0s_ov;
    logic signed [63:0] b0s_q [N8];
    logic [4*N8-1:0] b0s_otag;
    always_comb begin
        for (int i = 0; i < N8; i++) begin
            b0s_mode[i] = 2'd1;
            b0s_v[i] = $signed(b0a_ctx.sm[i]);
            b0s_s[i] = rhes16($signed({{8{b0a_ctx.bs[7]}}, b0a_ctx.bs}));
            b0s_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W(B0WW), .LANES(N8), .CTX_FF(1'b1)) u_sh_b0 (
        .clk(clk), .clr(clr),
        .in_valid(b0a_v), .in_mode(b0s_mode), .in_v(b0s_v), .in_s(b0s_s), .in_tag(b0s_tag),
        .in_ctx(b0a_ctx), .out_valid(b0s_ov), .out_q(b0s_q), .out_tag(b0s_otag), .out_ctx(b0s_ctx));

    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [4:0]                  inj_cnt;
        logic                        enc_clip;
        logic signed [7:0]           bs;
        logic                        bover;
        logic [N8-1:0][31:0]         lo_abs, hi_raw;
        logic [N8-1:0]               sgn, cy;
    } b0c0_t;

    b0c0_t b0c0_ctx;
    logic b0c0_v;
    always_ff @(posedge clk) begin : p_b0c0
        b0c0_t c;
        b0w_t x;
        logic [31:0] lo, lsum;
        if (clr) begin b0c0_ctx <= '0; b0c0_v <= 1'b0; end
        else begin
            b0c0_v <= b0s_ov;
            x = b0w_t'(b0s_ctx);
            c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.inj_cnt = x.inj_cnt; c.enc_clip = x.enc_clip; c.bs = x.bs; c.bover = 1'b0;
            for (int i = 0; i < N8; i++) begin
                lo = b0s_q[i][31:0];
                lsum = ~lo + 32'd1;
                c.sgn[i] = b0s_q[i][63];
                c.hi_raw[i] = b0s_q[i][63:32];
                c.lo_abs[i] = b0s_q[i][63] ? lsum : lo;
                c.cy[i] = b0s_q[i][63] && !(|lo);
            end
            b0c0_ctx <= c;
        end
    end

    b0w_t b0c_ctx;
    logic b0c_v;
    always_ff @(posedge clk) begin : p_b0c
        b0w_t c;
        b0c0_t x;
        logic [31:0] hi;
        if (clr) begin b0c_ctx <= '0; b0c_v <= 1'b0; end
        else begin
            b0c_v <= b0c0_v;
            x = b0c0_t'(b0c0_ctx);
            c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.inj_cnt = x.inj_cnt; c.enc_clip = x.enc_clip; c.bs = x.bs; c.bover = x.bover;
            for (int i = 0; i < N8; i++) begin
                hi = x.sgn[i] ? (~x.hi_raw[i] + {31'd0, x.cy[i]}) : x.hi_raw[i];
                c.aq[i] = {hi, x.lo_abs[i]};
            end
            b0c_ctx <= c;
        end
    end

    b0_t b0_ctx;
    logic b0_v;
    always_ff @(posedge clk) begin : p_b0
        b0_t c;
        b0w_t x;
        logic signed [63:0] cap;
        logic over;
        if (clr) begin b0_ctx <= '0; b0_v <= 1'b0; end
        else begin
            b0_v <= b0c_v;
            x = b0w_t'(b0c_ctx);
            c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.inj_cnt = x.inj_cnt; c.enc_clip = x.enc_clip;
            c.bs = x.bs;
            cap = (64'sd1 <<< (MBITS - 1)) - 64'sd1;
            over = 1'b0;
            for (int i = 0; i < N8; i++)
                if ($signed(x.aq[i]) > cap) over = 1'b1;
            c.bover = over;
            b0_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ P5 block OR
    logic p5_ov, p5_od;
    logic [PHW-1:0] p5_oph;
    logic p5_over_red;
    opt_blk_core #(.W(1), .KW(1), .NB(NB), .PHW(PHW), .OP(3)) u_p5_over_core (
        .clk(clk), .clr(clr),
        .in_valid(b0_v), .in_ph(b0_ctx.ph), .in_data(1'b0), .in_key(b0_ctx.bover),
        .out_valid(p5_ov), .out_ph(p5_oph), .out_data(p5_od), .out_red(p5_over_red));

    b0_t b0_dly;
    logic b0_vd;
    opt_dly #(.W(B0W), .L(NB)) u_dly_b0 (.clk(clk), .din(b0_ctx), .dout(b0_dly));
    opt_vld_dly #(.L(NB)) u_vd_b0 (.clk(clk), .clr(clr), .din(b0_v), .dout(b0_vd));

    // ------------------------------------------------------------------ final stage (pipelined)
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [4:0]                  inj_cnt;
        logic                        enc_clip;
        logic signed [7:0]           bs;
        logic                        bover;
        logic signed [31:0]          s1w;
        logic [N8-1:0][63:0]         q;
        logic [N8-1:0]               nz;
        logic [N8-1:0][39:0]         blvp;
        logic [N8-1:0][6:0]          blv7;
        logic [N8-1:0][6:0]          sh7;
        logic signed [N8-1:0][15:0]  fl, L;
        logic signed [N8-1:0][10:0]  Lq;
        logic [N8-1:0][63:0]         thr;
        logic [N8-1:0]               inc;
    } fin_t;
    localparam int unsigned FINW = $bits(fin_t);
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic [N8-1:0][63:0]         sm;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic signed [11:0]          cap;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [4:0]                  inj_cnt;
        logic                        enc_clip;
        logic signed [7:0]           bs;
        logic                        bover;
        logic signed [31:0]          s1w;
        logic signed [N8-1:0][15:0]  fl;
        logic [N8-1:0]               nz;
    } f3s_t;
    typedef struct packed {
        logic [PHW-1:0]              ph;
        logic signed [31:0]          ec_m;
        logic [N8-1:0][39:0]         vm;
        logic [N8-1:0][10:0]         ve;
        logic [N8-1:0][3:0]          wcn;
        logic [7:0]                  wsn;
        logic [N8-1:0][63:0]         dw, err;
        logic [4:0]                  hot_cnt;
        logic [5:0]                  clip_cnt;
        logic [4:0]                  inj_cnt;
        logic                        enc_clip;
        logic signed [31:0]          s1w;
        logic [N8-1:0][63:0]         q;
        logic [N8-1:0]               nz;
        logic signed [N8-1:0][10:0]  Lq;
    } fqs_t;

    fin_t f1_ctx;
    logic f1_v;
    always_ff @(posedge clk) begin : p_f1
        fin_t c;
        b0_t d;
        logic signed [7:0] s1;
        logic signed [31:0] s1w;
        if (clr) begin f1_ctx <= '0; f1_v <= 1'b0; end
        else begin
            f1_v <= b0_vd;
            d = b0_t'(b0_dly);
            c = '0;
            c.ph = d.ph; c.sm = d.sm; c.ec_m = d.ec_m; c.vm = d.vm; c.ve = d.ve;
            c.wcn = d.wcn; c.wsn = d.wsn; c.cap = d.cap;
            c.dw = d.dw; c.err = d.err; c.hot_cnt = d.hot_cnt; c.clip_cnt = d.clip_cnt;
            c.inj_cnt = d.inj_cnt; c.enc_clip = d.enc_clip;
            c.bs = d.bs; c.bover = d.bover;
            s1 = d.bs + (p5_over_red ? 8'sd1 : 8'sd0);
            s1w = $signed(s1);
            c.s1w = s1w;
            f1_ctx <= c;
        end
    end

    fin_t fr1a, fr1, fr2, fr4, fr5, fr6, fq_ctx;
    logic fr1a_v, fr1_v, fr2_v, fr3_ov, fr4_v, fr5_v, fr6_v, fq_v;

    always_ff @(posedge clk) begin : p_fr1a
        fin_t c, x;
        if (clr) begin fr1a <= '0; fr1a_v <= 1'b0; end
        else begin
            fr1a_v <= f1_v;
            x = f1_ctx; c = x;
            for (int i = 0; i < N8; i++) begin
                c.nz[i] = (x.vm[i] != 40'd0);
                c.blvp[i] = bl7_s1({24'd0, x.vm[i]});
            end
            fr1a <= c;
        end
    end

    always_ff @(posedge clk) begin : p_fr1
        fin_t c, x;
        if (clr) begin fr1 <= '0; fr1_v <= 1'b0; end
        else begin
            fr1_v <= fr1a_v;
            x = fr1a; c = x;
            for (int i = 0; i < N8; i++)
                c.blv7[i] = bl7_s2(x.blvp[i]);
            fr1 <= c;
        end
    end

    always_ff @(posedge clk) begin : p_fr2
        fin_t c, x;
        logic signed [8:0] k9, thr9;
        logic signed [15:0] flv;
        logic [6:0] sh7v;
        if (clr) begin fr2 <= '0; fr2_v <= 1'b0; end
        else begin
            fr2_v <= fr1_v;
            x = fr1; c = x;
            for (int i = 0; i < N8; i++) begin
                k9 = $signed({2'b00, x.blv7[i]}) - 9'sd1;
                flv = $signed({{5{x.ve[i][10]}}, x.ve[i]}) + $signed({{7{k9[8]}}, k9});
                thr9 = 9'sd62 - k9;
                if (thr9 < 9'sd0) sh7v = 7'd0;
                else if (thr9 > 9'sd62) sh7v = 7'd62;
                else sh7v = 7'(thr9);
                c.fl[i] = flv;
                c.sh7[i] = sh7v;
            end
            fr2 <= c;
        end
    end

    logic [1:0] f3_mode [N8];
    logic signed [63:0] f3_v [N8];
    logic signed [8:0] f3_s [N8];
    logic [4*N8-1:0] f3_tag;
    logic [$bits(f3s_t)-1:0] f3_ctx;
    logic f3_ov;
    logic signed [63:0] f3_q [N8];
    logic [4*N8-1:0] f3_otag;
    f3s_t f3_din;
    always_comb begin
        f3_din = '0;
        f3_din.ph = fr2.ph;
        f3_din.sm = fr2.sm;
        f3_din.ec_m = fr2.ec_m;
        f3_din.vm = fr2.vm;
        f3_din.ve = fr2.ve;
        f3_din.wcn = fr2.wcn;
        f3_din.wsn = fr2.wsn;
        f3_din.cap = fr2.cap;
        f3_din.dw = fr2.dw;
        f3_din.err = fr2.err;
        f3_din.hot_cnt = fr2.hot_cnt;
        f3_din.clip_cnt = fr2.clip_cnt;
        f3_din.inj_cnt = fr2.inj_cnt;
        f3_din.enc_clip = fr2.enc_clip;
        f3_din.bs = fr2.bs;
        f3_din.bover = fr2.bover;
        f3_din.s1w = fr2.s1w;
        f3_din.fl = fr2.fl;
        f3_din.nz = fr2.nz;
        for (int i = 0; i < N8; i++) begin
            f3_mode[i] = 2'd2;
            f3_v[i] = $signed(SQRT2_64);
            f3_s[i] = $signed({2'b00, fr2.sh7[i]});
            f3_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W($bits(f3s_t)), .LANES(N8), .CTX_FF(1'b1)) u_sh_f3 (
        .clk(clk), .clr(clr),
        .in_valid(fr2_v), .in_mode(f3_mode), .in_v(f3_v), .in_s(f3_s), .in_tag(f3_tag),
        .in_ctx(f3_din), .out_valid(f3_ov), .out_q(f3_q), .out_tag(f3_otag), .out_ctx(f3_ctx));

    always_ff @(posedge clk) begin : p_fr4
        fin_t c;
        f3s_t x;
        logic [63:0] vmu;
        if (clr) begin fr4 <= '0; fr4_v <= 1'b0; end
        else begin
            fr4_v <= f3_ov;
            x = f3s_t'(f3_ctx); c = '0;
            c.ph = x.ph; c.sm = x.sm; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.cap = x.cap;
            c.dw = x.dw; c.err = x.err; c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt;
            c.inj_cnt = x.inj_cnt; c.enc_clip = x.enc_clip;
            c.bs = x.bs; c.bover = x.bover; c.s1w = x.s1w; c.fl = x.fl; c.nz = x.nz;
            for (int i = 0; i < N8; i++) begin
                c.thr[i] = $unsigned(f3_q[i]);
                vmu = {24'd0, x.vm[i]};
                c.inc[i] = (vmu > c.thr[i]);
            end
            fr4 <= c;
        end
    end

    always_ff @(posedge clk) begin : p_fr5
        fin_t c, x;
        if (clr) begin fr5 <= '0; fr5_v <= 1'b0; end
        else begin
            fr5_v <= fr4_v;
            x = fr4; c = x;
            for (int i = 0; i < N8; i++)
                c.L[i] = $signed(x.fl[i]) + (x.inc[i] ? 16'sd1 : 16'sd0);
            fr5 <= c;
        end
    end

    always_ff @(posedge clk) begin : p_fr6
        fin_t c, x;
        logic signed [16:0] lqv;
        if (clr) begin fr6 <= '0; fr6_v <= 1'b0; end
        else begin
            fr6_v <= fr5_v;
            x = fr5; c = x;
            for (int i = 0; i < N8; i++) begin
                lqv = $signed({{1{x.L[i][15]}}, x.L[i]});
                if (lqv > $signed(x.cap)) lqv = $signed(x.cap);
                c.Lq[i] = lqv[10:0];
            end
            fr6 <= c;
        end
    end

    logic [1:0] fq_mode [N8];
    logic signed [63:0] fq_vv [N8];
    logic signed [8:0] fq_s [N8];
    logic [4*N8-1:0] fq_tag;
    logic [$bits(fqs_t)-1:0] fq_shift_ctx;
    logic fq_ov;
    logic signed [63:0] fq_q [N8];
    logic [4*N8-1:0] fq_otag;
    fqs_t fq_din;
    always_comb begin
        fq_din = '0;
        fq_din.ph = fr6.ph;
        fq_din.ec_m = fr6.ec_m;
        fq_din.vm = fr6.vm;
        fq_din.ve = fr6.ve;
        fq_din.wcn = fr6.wcn;
        fq_din.wsn = fr6.wsn;
        fq_din.dw = fr6.dw;
        fq_din.err = fr6.err;
        fq_din.hot_cnt = fr6.hot_cnt;
        fq_din.clip_cnt = fr6.clip_cnt;
        fq_din.inj_cnt = fr6.inj_cnt;
        fq_din.enc_clip = fr6.enc_clip;
        fq_din.s1w = fr6.s1w;
        fq_din.nz = fr6.nz;
        fq_din.Lq = fr6.Lq;
        for (int i = 0; i < N8; i++) begin
            fq_mode[i] = 2'd1;
            fq_vv[i] = $signed(fr6.sm[i]);
            fq_s[i] = rhes16({{8{fr6.s1w[7]}}, fr6.s1w});
            fq_tag[4*i +: 4] = 4'd0;
        end
    end
    opt_shift_ctx #(.W($bits(fqs_t)), .LANES(N8), .CTX_FF(1'b1)) u_sh_fq (
        .clk(clk), .clr(clr),
        .in_valid(fr6_v), .in_mode(fq_mode), .in_v(fq_vv), .in_s(fq_s), .in_tag(fq_tag),
        .in_ctx(fq_din), .out_valid(fq_ov), .out_q(fq_q), .out_tag(fq_otag), .out_ctx(fq_shift_ctx));

    always_ff @(posedge clk) begin : p_fq
        fin_t c;
        fqs_t x;
        if (clr) begin fq_ctx <= '0; fq_v <= 1'b0; end
        else begin
            fq_v <= fq_ov;
            x = fqs_t'(fq_shift_ctx);
            c = '0;
            c.ph = x.ph; c.ec_m = x.ec_m; c.vm = x.vm; c.ve = x.ve;
            c.wcn = x.wcn; c.wsn = x.wsn; c.dw = x.dw; c.err = x.err;
            c.hot_cnt = x.hot_cnt; c.clip_cnt = x.clip_cnt; c.inj_cnt = x.inj_cnt;
            c.enc_clip = x.enc_clip; c.s1w = x.s1w; c.nz = x.nz; c.Lq = x.Lq;
            for (int i = 0; i < N8; i++) c.q[i] = $unsigned(fq_q[i]);
            fq_ctx <= c;
        end
    end

    // ------------------------------------------------------------------ final outputs
    always_ff @(posedge clk) begin : p_final
        fin_t x;
        logic signed [63:0] mev;
        logic signed [31:0] s1w;
        if (clr) begin
            out_valid <= 1'b0;
            out_ph    <= '0;
            me_o      <= '0;
            ws_o      <= '0;
            hot_o     <= '0;
            clip_o    <= '0;
            inj_o     <= '0;
            enc_clip_o<= 1'b0;
            for (int i = 0; i < N8; i++) begin
                mm_o[i]  <= '0;
                ve_o[i]  <= '0;
                vm_o[i]  <= '0;
                wc_o[i]  <= '0;
                dw_o[i]  <= '0;
                err_o[i] <= '0;
            end
        end else begin
            out_valid <= fq_v;
            if (fq_v) begin
                x = fq_ctx;
                s1w = $signed(x.s1w);
                mev = $signed(x.ec_m) + $signed({{32{s1w[31]}}, s1w});
                me_o <= EW'(mev);
                ws_o <= x.wsn;
                hot_o <= x.hot_cnt;
                clip_o <= x.clip_cnt;
                inj_o <= x.inj_cnt;
                enc_clip_o <= x.enc_clip;
                out_ph <= x.ph;
                for (int i = 0; i < N8; i++) begin
                    mm_o[i] <= MW'($signed(x.q[i]));
                    wc_o[i] <= x.wcn[i];
                    dw_o[i] <= $signed(x.dw[i]);
                    err_o[i] <= $signed(x.err[i]);
                    if (BIAS || !R6) begin
                        vm_o[i] <= VW'(x.vm[i]);
                        ve_o[i] <= EW'($signed(x.ve[i]));
                    end else begin
                        vm_o[i] <= x.nz[i] ? (VW'(40'd1 << 39)) : VW'(40'd0);
                        ve_o[i] <= x.nz[i] ? EW'(x.Lq[i] - 11'sd39) : EW'(11'sd0);
                    end
                end
            end
        end
    end

endmodule
