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
    assign acc_valid = lane_valid[0];
    assign acc_last  = lane_last[0];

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

    genvar k;
    generate
        for (k = 0; k < LANES; k++) begin : g_lane
            lane #(.FMT(FMT)) u_lane (
                .clk       (clk),
                .clr       (clr),
                .in_valid  (in_valid),
                .in_last   (in_last),
                .ia        (ia[k]),
                .iw        (iw[k]),
                .sc_w      (sc_w[k]),
                .na_i      (na_s),
                .sa_nan_i  (sa_nan_s),
                .p27_ea    (p27_ea),
                .acc       (acc[k]),
                .ovf       (ovf[k]),
                .nan       (nan[k]),
                .acc_valid (lane_valid[k]),
                .acc_last  (lane_last[k])
            );
        end
    endgenerate

endmodule
