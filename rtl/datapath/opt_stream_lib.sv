`timescale 1ns/1ps

// Fixed-length data delay. No reset, so Vivado can map long delays to SRLs.
module opt_dly #(
    parameter int unsigned W = 1,
    parameter int unsigned L = 1
)(
    input  logic         clk,
    input  logic [W-1:0] din,
    output logic [W-1:0] dout
);
    (* shreg_extract = "yes" *) logic [W-1:0] q [0:L-1];
    always_ff @(posedge clk) begin
        q[0] <= din;
        for (int i = 1; i < L; i++) q[i] <= q[i-1];
    end
    assign dout = q[L-1];
endmodule

// Fixed-length valid delay with clear.
module opt_vld_dly #(
    parameter int unsigned L = 1
)(
    input  logic clk,
    input  logic clr,
    input  logic din,
    output logic dout
);
    logic [L-1:0] q;
    always_ff @(posedge clk) begin
        if (clr) q <= '0;
        else begin
            q[0] <= din;
            for (int i = 1; i < L; i++) q[i] <= q[i-1];
        end
    end
    assign dout = q[L-1];
endmodule

// Block alignment with a running block reduction.
// Input beats arrive in order with phase 0 .. NB-1. Data and valid leave NB clocks later.
// The reduction of the current block is broadcast on out_red with every beat of that block.
// OP: 0 max signed, 1 min signed, 2 sum unsigned, 3 or, 4 max unsigned.
module opt_blk_core #(
    parameter int unsigned W   = 1,
    parameter int unsigned KW  = 1,
    parameter int unsigned NB  = 8,
    parameter int unsigned PHW = 3,
    parameter int unsigned OP  = 0
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              in_valid,
    input  logic [PHW-1:0]    in_ph,
    input  logic [W-1:0]      in_data,
    input  logic [KW-1:0]     in_key,
    output logic              out_valid,
    output logic [PHW-1:0]    out_ph,
    output logic [W-1:0]      out_data,
    output logic [KW-1:0]     out_red
);
    (* shreg_extract = "yes" *) logic [W-1:0] dv [0:NB-1];
    logic [NB-1:0] vv;
    logic [PHW-1:0] pv [0:NB-1];
    logic [KW-1:0] acc_q, red_q, nxt_c;

    always_comb begin
        if (in_ph == '0) nxt_c = in_key;
        else begin
            unique case (OP)
                0: nxt_c = ($signed(in_key) > $signed(acc_q)) ? in_key : acc_q;
                1: nxt_c = ($signed(in_key) < $signed(acc_q)) ? in_key : acc_q;
                2: nxt_c = acc_q + in_key;
                3: nxt_c = acc_q | in_key;
                default: nxt_c = (in_key > acc_q) ? in_key : acc_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        dv[0] <= in_data;
        pv[0] <= in_ph;
        for (int i = 1; i < NB; i++) begin
            dv[i] <= dv[i-1];
            pv[i] <= pv[i-1];
        end
        if (clr) begin
            vv     <= '0;
            acc_q  <= '0;
            red_q  <= '0;
        end else begin
            vv[0] <= in_valid;
            for (int i = 1; i < NB; i++) vv[i] <= vv[i-1];
            if (in_valid) begin
                acc_q <= nxt_c;
                if (in_ph == PHW'(NB-1)) red_q <= nxt_c;
            end
        end
    end

    assign out_data  = dv[NB-1];
    assign out_valid = vv[NB-1];
    assign out_ph    = pv[NB-1];
    assign out_red   = red_q;
endmodule

// Pipelined unsigned nibble-limb multiplier. Low OW bits of the product.
// 4x4 partial products feed a pipelined column-reduction tree and a pipelined
// aligned-column adder tree. Latency is ten clocks from the input register to
// the output register (LAT = 10).
module opt_umul #(
    parameter int unsigned AW = 8,
    parameter int unsigned BW = 8,
    parameter int unsigned OW = 16
)(
    input  logic          clk,
    input  logic          clr,
    input  logic [AW-1:0] a,
    input  logic [BW-1:0] b,
    output logic [OW-1:0] q
);
    localparam int unsigned NLA = (AW + 3) / 4;
    localparam int unsigned NLB = (BW + 3) / 4;
    localparam int unsigned NCOL0 = NLA + NLB - 1;
    localparam int unsigned OWCOL = (OW + 3) / 4;
    localparam int unsigned NCOL = (NCOL0 < OWCOL) ? NCOL0 : OWCOL;

    logic [4*NLA-1:0] ae;
    logic [4*NLB-1:0] be;
    assign ae = a;
    assign be = b;

    (* DONT_TOUCH = "TRUE" *) logic [3:0]  apr [0:NLA-1][0:NLB-1];
    (* DONT_TOUCH = "TRUE" *) logic [3:0]  bpr [0:NLA-1][0:NLB-1];
    (* DONT_TOUCH = "TRUE" *) logic [7:0]  pp  [0:NLA-1][0:NLB-1];
    logic [8:0]  r1  [0:15][0:7];
    logic [9:0]  r2  [0:15][0:3];
    logic [10:0] r3  [0:15][0:1];
    logic [11:0] r4  [0:15];
    logic [15:0] n1  [0:7];
    logic [23:0] n2  [0:3];
    logic [39:0] n3  [0:1];

    genvar gi, gj, gt, gk, gn;

    // stages 0 and 1: per-product operand copy registers and 4x4 products
    generate
        for (gi = 0; gi < NLA; gi++) begin : g_la
            for (gj = 0; gj < NLB; gj++) begin : g_lb
                if (4*(gi + gj) < OW) begin : g_on
                    always_ff @(posedge clk) begin
                        if (clr) begin
                            apr[gi][gj] <= 4'd0;
                            bpr[gi][gj] <= 4'd0;
                            pp[gi][gj]  <= 8'd0;
                        end else begin
                            apr[gi][gj] <= ae[4*gi +: 4];
                            bpr[gi][gj] <= be[4*gj +: 4];
                            pp[gi][gj]  <= apr[gi][gj] * bpr[gi][gj];
                        end
                    end
                end
            end
        end
    endgenerate

    // stage 2: first pairwise column reduction (constant indices only)
    generate
        for (gt = 0; gt < 16; gt++) begin : g_t1
            localparam int ILO = (gt > int'(NLB)-1) ? (gt - (int'(NLB)-1)) : 0;
            localparam int IHI = (gt < int'(NLA)) ? gt : (int'(NLA)-1);
            localparam int CNT = (gt < int'(NCOL)) ? (IHI - ILO + 1) : 0;
            for (gk = 0; gk < 8; gk++) begin : g_k1
                localparam int SLOT = 2*gk;
                if (SLOT < CNT) begin : g_on
                    localparam int I0 = ILO + SLOT;
                    localparam int J0 = gt - I0;
                    if (SLOT + 1 < CNT) begin : g_two
                        localparam int I1 = ILO + SLOT + 1;
                        localparam int J1 = gt - I1;
                        always_ff @(posedge clk) begin
                            if (clr) r1[gt][gk] <= 9'd0;
                            else r1[gt][gk] <= 9'(pp[I0][J0]) + 9'(pp[I1][J1]);
                        end
                    end else begin : g_one
                        always_ff @(posedge clk) begin
                            if (clr) r1[gt][gk] <= 9'd0;
                            else r1[gt][gk] <= 9'(pp[I0][J0]);
                        end
                    end
                end else begin : g_zero
                    always_ff @(posedge clk) begin
                        r1[gt][gk] <= 9'd0;
                    end
                end
            end
        end
    endgenerate

    // stage 3: r2 = pairwise r1
    generate
        for (gt = 0; gt < 16; gt++) begin : g_t2
            for (gk = 0; gk < 4; gk++) begin : g_k2
                always_ff @(posedge clk) begin
                    if (clr) r2[gt][gk] <= 10'd0;
                    else r2[gt][gk] <= 10'(r1[gt][2*gk]) + 10'(r1[gt][2*gk+1]);
                end
            end
        end
    endgenerate

    // stage 4: r3 = pairwise r2
    generate
        for (gt = 0; gt < 16; gt++) begin : g_t3
            for (gk = 0; gk < 2; gk++) begin : g_k3
                always_ff @(posedge clk) begin
                    if (clr) r3[gt][gk] <= 11'd0;
                    else r3[gt][gk] <= 11'(r2[gt][2*gk]) + 11'(r2[gt][2*gk+1]);
                end
            end
        end
    endgenerate

    // stage 5: r4 = sum of r3 pair
    generate
        for (gt = 0; gt < 16; gt++) begin : g_t4
            always_ff @(posedge clk) begin
                if (clr) r4[gt] <= 12'd0;
                else r4[gt] <= 12'(r3[gt][0]) + 12'(r3[gt][1]);
            end
        end
    endgenerate

    // stage 6: pair adjacent columns
    generate
        for (gn = 0; gn < 8; gn++) begin : g_n1
            always_ff @(posedge clk) begin
                if (clr) n1[gn] <= 16'd0;
                else n1[gn] <= 16'(r4[2*gn]) + (16'(r4[2*gn+1]) << 4);
            end
        end
    endgenerate

    // stage 7: pair the column pairs (4-column groups)
    generate
        for (gn = 0; gn < 4; gn++) begin : g_n2
            always_ff @(posedge clk) begin
                if (clr) n2[gn] <= 24'd0;
                else n2[gn] <= 24'(n1[2*gn]) + (24'(n1[2*gn+1]) << 8);
            end
        end
    endgenerate

    // stage 8: pair the quads (8-column groups)
    generate
        for (gn = 0; gn < 2; gn++) begin : g_n3
            always_ff @(posedge clk) begin
                if (clr) n3[gn] <= 40'd0;
                else n3[gn] <= 40'(n2[2*gn]) + (40'(n2[2*gn+1]) << 16);
            end
        end
    endgenerate

    // stage 9: final aligned add
    always_ff @(posedge clk) begin
        if (clr) q <= '0;
        else q <= OW'({(n3[1][31:0] + {24'd0, n3[0][39:32]}), n3[0][31:0]});
    end
endmodule

// Signed multiplier, low OW bits, magnitude-plus-sign form. Latency 12.
module opt_mul_s #(
    parameter int unsigned AW = 8,
    parameter int unsigned BW = 8,
    parameter int unsigned OW = 16
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic signed [AW-1:0]  a,
    input  logic signed [BW-1:0]  b,
    output logic signed [OW-1:0]  q
);
    logic [AW-1:0] ua_q;
    logic [BW-1:0] ub_q;
    logic          sg_q;
    logic [9:0]    sg_d;
    logic [OW-1:0] mag;
    logic [OW-1:0] nq;

    always_ff @(posedge clk) begin
        if (clr) begin
            ua_q <= '0;
            ub_q <= '0;
            sg_q <= 1'b0;
            sg_d <= 10'd0;
        end else begin
            ua_q <= a[AW-1] ? (~$unsigned(a) + {{(AW-1){1'b0}}, 1'b1}) : $unsigned(a);
            ub_q <= b[BW-1] ? (~$unsigned(b) + {{(BW-1){1'b0}}, 1'b1}) : $unsigned(b);
            sg_q <= a[AW-1] ^ b[BW-1];
            sg_d[0] <= sg_q;
            for (int i = 1; i < 10; i++) sg_d[i] <= sg_d[i-1];
        end
    end

    opt_umul #(.AW(AW), .BW(BW), .OW(OW)) u_m (
        .clk(clk), .clr(clr), .a(ua_q), .b(ub_q), .q(mag));

    always_ff @(posedge clk) begin
        if (clr) nq <= '0;
        else if (sg_d[9]) nq <= ~mag + {{(OW-1){1'b0}}, 1'b1};
        else nq <= mag;
    end
    assign q = $signed(nq);
endmodule

// Shift bank with aligned context and valid. Latency 7.
module opt_shift_ctx #(
    parameter int unsigned W      = 1,
    parameter int unsigned LANES  = 2,
    parameter bit          CTX_FF = 1'b0
)(
    input  logic                  clk,
    input  logic                  clr,
    input  logic                  in_valid,
    input  logic [1:0]            in_mode [LANES],
    input  logic signed [63:0]    in_v    [LANES],
    input  logic signed [8:0]     in_s    [LANES],
    input  logic [4*LANES-1:0]    in_tag,
    input  logic [W-1:0]          in_ctx,
    output logic                  out_valid,
    output logic signed [63:0]    out_q   [LANES],
    output logic [4*LANES-1:0]    out_tag,
    output logic [W-1:0]          out_ctx
);
    logic [3:0] bank_in_tag  [LANES];
    logic [3:0] bank_out_tag [LANES];
    always_comb begin
        for (int i = 0; i < LANES; i++) bank_in_tag[i] = in_tag[4*i +: 4];
    end
    always_comb begin
        for (int i = 0; i < LANES; i++) out_tag[4*i +: 4] = bank_out_tag[i];
    end
    opt_shift_bank #(.LANES(LANES)) u_bank (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_mode(in_mode), .in_v(in_v), .in_s(in_s), .in_tag(bank_in_tag),
        .out_valid(out_valid), .out_q(out_q), .out_tag(bank_out_tag));
    generate
        if (CTX_FF) begin : g_ctx_ff
            (* shreg_extract = "no" *) logic [W-1:0] q [0:6];
            always_ff @(posedge clk) begin
                q[0] <= in_ctx;
                for (int d = 1; d < 7; d++) q[d] <= q[d-1];
            end
            assign out_ctx = q[6];
        end else begin : g_ctx_srl
            opt_dly #(.W(W), .L(7)) u_ctx (.clk(clk), .din(in_ctx), .dout(out_ctx));
        end
    endgenerate
endmodule
