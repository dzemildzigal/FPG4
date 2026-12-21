// lane_array.sv
//
// One building block: four lanes side by side. Four output elements of the same GEMM tile, each with its own
// accumulator, share one clock, one clear and one valid.
//
// WHERE IT SITS. The lane is the reduction axis: it sums one block of sixteen multiplies into one output element.
// A GEMM tile is more than one output element, so the fabric carries several lanes and the sequencer feeds them
// the same block of A against four different blocks of B. Four is the number chosen in the datapath plan because
// four lanes times one block per clock is sixty four multiplies per clock, which is what the multiplier budget
// of an xc7z020 carries with the DSP count at zero.
//
// WHAT IT COSTS AND WHAT IT IS NOT. This file is four instantiations plus one shared pipeline register for the
// point. The register breaks the path from the descriptor register through the high-fanout p27 net into every
// lane's align stage. It adds no arithmetic and every number it produces is the number the lane produces. The
// gate therefore proves it on the same vector files as a single lane, four lanes at a time, so a misconnected
// port cannot hide.
`timescale 1ns/1ps

module lane_array
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,   // the scale format of the layer
    parameter int unsigned       LANES = 4              // how many output elements at once
    // the point arrives on a port, so the descriptor register reaches every lane
)(
    input  logic                            clk,
    input  logic                            clr,        // start a new set of output elements
    input  logic                            in_valid,   // one block along the reduction axis is present
    input  logic                            in_last,    // this block is the last of its output element
    input  payload_t                        ia[LANES][BLOCK],  // the block of A for each lane
    input  payload_t                        iw[LANES][BLOCK],  // the block of B for each lane
    input  scale_t                          sc_a[LANES],
    input  scale_t                          sc_w[LANES],
    input  logic signed [8:0]               p_exp,      // the layer's lowest raw exponent sum, reached every lane
    output logic signed [ACC_W-1:0]         acc[LANES],
    output logic                            ovf[LANES],
    output logic                            nan[LANES],
    output logic                            acc_valid,
    output logic                            acc_last     // the array's lanes took the final block of the tile
);

    // Every lane sees the same clock, the same clear and the same valid. Everything else is its own. The valid
    // out of each lane lands on its own bit of a vector, because connecting four outputs to one net is four
    // drivers and the tool refuses it; lane zero's bit is the array's answer, and the four must agree.
    logic [LANES-1:0] lane_valid;
    logic [LANES-1:0] lane_last;

    // One shared p_exp + 27 for every lane. The valid p_exp range is the raw exponent
    // sum, 0 to 126, so the 11-bit signed sum has no wrap.
    logic signed [10:0] p27_c;
    assign p27_c = $signed({{2{p_exp[8]}}, p_exp}) + 11'sd27;

    // Every lane receives the same activation scale code sc_a. Decode its mantissa, NaN and exponent once
    // here instead of sixty-four times inside the lanes. p27_ea is p_exp + 27 minus that exponent; each lane
    // subtracts its own B exponent.
    logic [3:0]        na_s;
    logic              sa_nan_s;
    logic [5:0]        ea_s;
    logic signed [10:0] p27_ea;
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: begin
                na_s = 4'd4 + {2'b00, sc_a[0][1:0]};
                ea_s = sc_a[0][7:2];
            end
            SCALE_UE5M3: begin
                na_s = 4'd8 + {1'b0, sc_a[0][2:0]};
                ea_s = {1'b0, sc_a[0][7:3]};
            end
        endcase
        sa_nan_s = (sc_a[0] == SCALE_NAN);
        p27_ea   = p27_c - $signed({5'b0, ea_s});
    end

    // The activation block is the same for every lane. Above sixteen lanes, thirty-two lanes, one register
    // copy per four lanes keeps the fanout local and removes three quarters of the per-lane activation registers.
    localparam bit SHARE_IA = (LANES >= 32);
    localparam int unsigned IA_COPIES = SHARE_IA ? (LANES / 4) : 1;
    payload_t ia_s[IA_COPIES][BLOCK];
    logic [3:0] ea_q[IA_COPIES][BLOCK];
    logic [3:0] na_sq[IA_COPIES];
    logic [3:0] na_p1[IA_COPIES], na_p1b[IA_COPIES];
    (* shreg_extract = "no" *) logic [3:0] na_p2[IA_COPIES];
    logic sa_nan_sq[IA_COPIES];
    logic signed [10:0] p27_ea_sq[IA_COPIES];
    generate
        if (SHARE_IA) begin : g_ia_share
            logic [3:0] ea_g[BLOCK];
            always_comb begin
                for (int i = 0; i < BLOCK; i++)
                    ea_g[i] = payload_enc(ia[0][i][PAYLOAD_MAG_W-1:0]);
            end
            always_ff @(posedge clk) begin
                for (int g = 0; g < IA_COPIES; g++) begin
                    for (int i = 0; i < BLOCK; i++) begin
                        ia_s[g][i] <= ia[4*g][i];
                        ea_q[g][i] <= ea_g[i];
                    end
                    na_sq[g]      <= na_s;
                    na_p1[g]      <= na_sq[g];
                    na_p1b[g]     <= na_p1[g];
                    na_p2[g]      <= na_p1b[g];
                    sa_nan_sq[g]  <= sa_nan_s;
                    p27_ea_sq[g]  <= p27_ea;
                end
            end
        end else begin : g_ia_none
            always_comb begin
                for (int i = 0; i < BLOCK; i++) begin
                    ia_s[0][i] = '0;
                    ea_q[0][i] = '0;
                end
                na_sq[0] = na_s;
                na_p1[0] = 4'd0; na_p1b[0] = 4'd0; na_p2[0] = 4'd0;
                sa_nan_sq[0] = sa_nan_s;
                p27_ea_sq[0] = p27_ea;
            end
        end
    endgenerate

    // ONE SHARED VALID/LAST/STATUS PIPELINE. Every lane receives the same in_valid and in_last, so all
    // lanes' r0..r4 valid and last chains carry the same bits. Above sixteen lanes one shared chain drives
    // every lane's accumulator enable and clear, and the per-lane chains disappear.
    localparam bit SHARE_CTL = (LANES >= 32);
    logic cv0=1'b0, cl0=1'b0, cv1=1'b0, cl1=1'b0, cv1b=1'b0, cl1b=1'b0;
    (* shreg_extract = "no" *) logic cv4=1'b0;
    logic cv2=1'b0, cl2=1'b0, cv3=1'b0, cl3=1'b0, cl4=1'b0;
    (* shreg_extract = "no" *) logic clast=1'b0;
    logic cvalid=1'b0;
    generate
        if (SHARE_CTL) begin : g_ctl_share
            always_ff @(posedge clk) begin
                cv0  <= in_valid;
                cl0  <= in_valid & in_last;
                cv1  <= cv0;   cl1  <= cl0;
                cv1b <= cv1;   cl1b <= cl1;
                cv2  <= cv1b;  cl2  <= cl1b;
                cv3  <= cv2;   cl3  <= cl2;
                cv4  <= cv3;   cl4  <= cl3;
                clast <= cl4;
                if (clr || clast) cvalid <= 1'b0;
                else              cvalid <= cv4;
            end
        end else begin : g_ctl_none
            always_comb begin
                cv0 = 1'b0; cl0 = 1'b0; cv1 = 1'b0; cl1 = 1'b0; cv1b = 1'b0; cl1b = 1'b0;
                cv2 = 1'b0; cl2 = 1'b0; cv3 = 1'b0; cl3 = 1'b0; cv4 = 1'b0; cl4 = 1'b0;
                clast = 1'b0; cvalid = 1'b0;
            end
        end
    endgenerate

    genvar k;
    generate
        for (k = 0; k < LANES; k++) begin : g_lane
            payload_t ia_k[BLOCK];
            logic [3:0] ea_k[BLOCK];
            if (SHARE_IA) begin : g_ia_shared
                always_comb for (int i = 0; i < BLOCK; i++) begin
                    ia_k[i] = ia_s[k/4][i];
                    ea_k[i] = ea_q[k/4][i];
                end
            end else begin : g_ia_own
                always_comb for (int i = 0; i < BLOCK; i++) begin
                    ia_k[i] = ia[k][i];
                    ea_k[i] = payload_enc(ia[k][i][PAYLOAD_MAG_W-1:0]);
                end
            end
            lane #(.FMT(FMT), .REG_IA(!SHARE_IA), .SHARE_CTL(SHARE_CTL)) u_lane (
                .clk       (clk),
                .clr       (clr),
                .in_valid  (in_valid),
                .in_last   (in_last),
                .ia        (ia_k),
                .ea        (ea_k),
                .iw        (iw[k]),
                .sc_w      (sc_w[k]),
                .na_i      (SHARE_IA ? na_sq[k/4] : na_s),
                .ctl_na2   (SHARE_IA ? na_p2[k/4] : 4'd0),
                .sa_nan_i  (SHARE_IA ? sa_nan_sq[k/4] : sa_nan_s),
                .p27_ea    (SHARE_IA ? p27_ea_sq[k/4] : p27_ea),
                .ctl_v4    (cv4),
                .ctl_last  (clast),
                .ctl_valid (cvalid),
                .acc       (acc[k]),
                .ovf       (ovf[k]),
                .nan       (nan[k]),
                .acc_valid (lane_valid[k]),
                .acc_last  (lane_last[k])
            );
        end
    endgenerate

    generate
        if (SHARE_CTL) begin : g_out_shared
            assign acc_valid = cvalid;
            assign acc_last  = clast;
        end else begin : g_out_lane0
            assign acc_valid = lane_valid[0];
            assign acc_last  = lane_last[0];
        end
    endgenerate

endmodule
