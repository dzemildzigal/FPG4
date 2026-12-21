// lane.sv
//
// THE LANE, six stages. One output element of a GEMM: it takes one block of A, one block of B and their two
// scale codes, and it adds that block's contribution into a 48 bit accumulator. It repeats over every block
// along the reduction axis.
//
// IT WAS FIVE STAGES UNTIL 2026-11-29. The block sum now has a register inside its adder tree, because the tree
// was the second widest path of the lane. Latency 6, throughput 1 block per clock. Measured: 647 LUT6, 363
// flip flops, 6.888 ns, against 744 LUT6, 310 flip flops and 6.598 ns for the five stage form. The gate is the
// same vector file in both cases, so the two forms are bit for bit the same answer.
//
// One building block: a full dot-product lane. It takes one block along the reduction axis and adds that
// block's contribution into a 48-bit fixed-point accumulator. It is the six measured parts joined, with a
// register between every pair that does not fit the cycle on its own.
//
// WHY THERE ARE FOUR REGISTERS AND NOT ONE. The parts were measured alone, so the sum of the measured paths
// says where the registers must go. The target period is 8 ns:
//
//   payload_mul16  2.070 ns  +  block_sum16  7.223 ns  =  9.293 ns   does NOT fit, so R1 goes between them
//   block_sum16    7.223 ns  alone                     =  7.223 ns   fits, and scale_prod runs in parallel
//   term_mul       7.908 ns  alone                     =  7.908 ns   fits, so R2 goes before it
//   align_shift    5.399 ns  +  acc48        4.344 ns  =  9.743 ns   does NOT fit, so R3 goes between them
//   acc48          4.344 ns  alone, and it owns the last register
//
// THE LATENCY IS FIVE CYCLES and the throughput is one block per cycle. A 49-block reduction of layer 1 takes
// 49 cycles of input and the answer is ready 5 cycles after the last block.
//
// THE POINT `P_EXP` IS THE LAYER'S OWN, AND THE FORMAT OFFSET DOES NOT APPEAR IN IT. One register has one
// binary point for all the terms, and that point is a field of the layer descriptor (spec section 5.6). The
// term's exponent is y = Y - OFFSET and the point is p = P_EXP - OFFSET, so OFFSET cancels in
// E = y - p = Y - P_EXP. The lane subtracts raw exponent sums, and the offset costs no logic at all.
// The integer `acc` stands for the real number acc * 2^(P_EXP - OFFSET).
//
// E CAN BE NEGATIVE, AND align_shift HANDLES THAT ON PURPOSE. The descriptor writes P_EXP before the data
// exist. A term whose exponent sum sits below P_EXP has E < 0. It loses its low bits for -21 < E < 0 and it
// adds zero for E <= -21 (spec section 5.4). E is never negative only when P_EXP sits at or below the
// smallest exponent sum of the layer, and nothing in the lane knows that in advance. Whether the right shift
// can be deleted is therefore a question for data: count the terms with E < 0 in a training run.
//
// THE NaN FLAG, ADDED 2026-11-29. Spec D1 says a NaN scale makes the output element NaN. A fixed point
// register cannot hold a NaN, so the flag is the only carrier: it is sticky for the whole element and `clr`
// clears it. A NaN block adds NOTHING to the accumulator, so `acc` stays a defined number on every cycle and
// the caller decides what to do with the element. That is cheaper than forcing the sum to zero (one gate on
// the clock enable instead of forty-eight gates on the data) and it is what the reference model does.
`timescale 1ns/1ps

(* shreg_extract = "no" *)
module lane
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e       FMT   = SCALE_UE6M2,   // UE6M2 by default, UE5M3 also built
    // When SHARE_IA is active in lane_array, four lanes share one registered copy of the activation block.
    parameter bit               REG_IA = 1'b1,
    // When SHARE_CTL is active, lane_array holds the common valid/last/status pipeline once for all lanes.
    parameter bit               SHARE_CTL = 1'b0
    // THE POINT IS A PORT NOW, NOT A PARAMETER. The descriptor register at 0x20 has to reach every lane, and a generic
    // cannot change at run time. It costs one subtraction that replaces a constant, so the area is unchanged.
)(
    input  logic                    clk,
    input  logic                    clr,        // start a new output element
    input  logic                    in_valid,   // one block along the reduction axis is present this cycle
    // THE LAST BLOCK OF THIS OUTPUT ELEMENT. It travels with the block through every pipeline stage, exactly like the
    // payloads and the exponent, so the accumulator learns "this was the last one" at the clock the sum is final and at
    // no other clock. It replaces the old detector, which looked for a bubble in the pipeline and therefore needed the
    // sequencer to stop firing for six clocks after every output element.
    input  logic                    in_last,
    input  payload_t                ia[BLOCK],  // the sixteen payloads of the block of A
    input  logic [3:0]              ea[BLOCK],  // shared activation encode for the product pairs
    input  payload_t                iw[BLOCK],  // the sixteen payloads of the block of B
    input  scale_t                  sc_w,       // the block scale code of B
    // Shared activation-scale fields, decoded once in lane_array because every lane sees the same sc_a.
    input  logic [3:0]              na_i,       // significand of A's scale: 4+m (UE6M2) or 8+m (UE5M3)
    input  logic [3:0]              ctl_na2,    // shared scale significand at stage R2 (SHARE_CTL)
    input  logic                    sa_nan_i,   // A's scale code is the NaN code
    input  logic signed [10:0]      p27_ea,     // p_exp + 27 - exponent field of A's scale
    output logic signed [ACC_W-1:0] acc,        // the running sum of every term so far
    output logic                    ovf,        // sticky for this output element: a term or an add was clamped
    output logic                    nan,        // sticky for this output element: a scale code was NaN
    input  logic                    ctl_v4,     // shared r4 valid (SHARE_CTL)
    input  logic                    ctl_last,   // shared last_q clear (SHARE_CTL)
    input  logic                    ctl_valid,  // shared acc_valid (SHARE_CTL)
    output logic                    acc_valid,  // high for one cycle when acc has just taken a block
    // HIGH ON THE CLOCK THE ACCUMULATOR TAKES THE LAST BLOCK OF THE TILE, and on no other clock. `acc_valid` is one
    // clock wide per fire, so while the sequencer fires every clock it is high every clock and it cannot say which of
    // those pulses carries the finished sum. This output can: it is the one valid with nothing behind it, which is what
    // "the pipeline is empty" means, and it is the pulse the accumulator store must write on.
    output logic                    acc_last
);

    // ---------------------------------------------------------------- R0: register the lane inputs
    // Every lane sees the same activation block, so one activation bit from the tile store drove 512 LUT
    // inputs (64 lanes times 8 product-table bits). That net measured 10.1 ns of route and made timing
    // fail by 2.6 ns in build build_l64aux3. Registering the inputs inside each lane gives the tile store
    // one load per lane and keeps the table lookup local. The extra stage adds one clock of latency and
    // the valid and the last marker cross it with the data.
    payload_t                 r0_ia[BLOCK];
    logic [3:0]               r0_ea[BLOCK];
    payload_t                 r0_iw[BLOCK];
    scale_t                   r0_sc_w;
    logic [3:0]               r0_na;
    logic                     r0_sa_nan;
    logic signed [10:0]       r0_p27_ea;
    logic                     r0_v = 1'b0;
    logic                     r0_l = 1'b0;
    generate
        if (REG_IA) begin : g_ia_reg
            always_ff @(posedge clk) begin : reg0
                r0_v <= in_valid;
                r0_l <= in_valid & in_last;
                for (int i = 0; i < BLOCK; i++) begin
                    r0_ia[i] <= ia[i];
                    r0_ea[i] <= ea[i];
                    r0_iw[i] <= iw[i];
                end
                r0_sc_w   <= sc_w;
                r0_na     <= na_i;
                r0_sa_nan <= sa_nan_i;
                r0_p27_ea <= p27_ea;
            end
        end else begin : g_ia_wire
            always_ff @(posedge clk) begin : reg0
                r0_v <= in_valid;
                r0_l <= in_valid & in_last;
                for (int i = 0; i < BLOCK; i++) r0_iw[i] <= iw[i];
                r0_sc_w   <= sc_w;
            end
            // lane_array registers the activation block and its shared scale fields once per four lanes.
            always_comb begin
                for (int i = 0; i < BLOCK; i++) begin
                    r0_ia[i] = ia[i];
                    r0_ea[i] = ea[i];
                end
                r0_na     = na_i;
                r0_sa_nan = sa_nan_i;
                r0_p27_ea = p27_ea;
            end
        end
    endgenerate

    // ---------------------------------------------------------------- stage 0: products and scale product
    // The carry trick of sum_path_c: the sixteen magnitudes are inverted where the product is negative, and the
    // count of the negatives is added once at the bottom of the tree instead of sixteen times as a carry.
    logic [7:0]        m0[BLOCK];
    logic [BLOCK-1:0]  rep0;
    payload_carry16 u_mul (.a(r0_ia), .b(r0_iw), .ea(r0_ea), .m(m0), .rep_o(rep0), .negcnt());

    // A's scale is shared by every lane and already decoded in lane_array. B's exponent, significand and
    // NaN flag stay local because every lane has its own B scale.
    logic [5:0] eb;
    logic [3:0] nw;
    logic       sp_nan;
    always_comb begin
        unique case (FMT)
            SCALE_UE6M2: begin
                eb = r0_sc_w[7:2];
                nw = 4'd4 + {2'b00, r0_sc_w[1:0]};
            end
            SCALE_UE5M3: begin
                eb = {1'b0, r0_sc_w[7:3]};
                nw = 4'd8 + {1'b0, r0_sc_w[2:0]};
            end
        endcase
    end
    assign sp_nan = r0_sa_nan || (r0_sc_w == SCALE_NAN);
    logic signed [10:0] s_full_c;
    assign s_full_c = r0_p27_ea - $signed({5'b0, eb});

    // ---------------------------------------------------------------- R1: after the products
    logic [7:0]        r1_m[BLOCK];
    logic [BLOCK-1:0]  r1_rep;
    (* shreg_extract = "no" *) logic signed [10:0] r1_sf;
    logic [3:0] r1_na;
    (* shreg_extract = "no" *) logic [3:0] r1_nw;
    (* shreg_extract = "no" *) logic r1_nan;
    logic       r1_v = 1'b0;     // a flip flop powers up at zero on the FPGA, a simulation needs it written
    logic       r1_l = 1'b0;     // the marker of the last block of the element, travelling with the data

    always_ff @(posedge clk) begin : reg1
        r1_v   <= r0_v;
        r1_l   <= r0_l;
        r1_sf  <= s_full_c;
        if (!SHARE_CTL) r1_na <= r0_na;
        r1_nw  <= nw;
        r1_nan <= sp_nan;
        r1_rep   <= rep0;
        for (int i = 0; i < BLOCK; i++) r1_m[i] <= m0[i];
    end

    // ---------------------------------------------------------------- stage 1a: the first half of the sum
    // The complement of a negative product enters the adder as an inverted magnitude and the count of
    // negatives carries the +1. Writing the inversion here, on the adder inputs, lets the LUT that builds
    // the sum absorb the sign XOR instead of paying a second LUT per product bit.
    function automatic logic signed [9:0] q_ext(input logic [7:0] m, input logic rep);
        logic signed [8:0] q;
        q = rep ? $signed({1'b1, ~m}) : $signed({1'b0, m});
        q_ext = {{1{q[8]}}, q};
    endfunction
    logic signed [9:0] s1a[8];
    for (genvar i = 0; i < 8; i++) begin : g_l1
        assign s1a[i] = q_ext(r1_m[2*i],   r1_rep[2*i])
                      + q_ext(r1_m[2*i+1], r1_rep[2*i+1]);
    end
    // The +1 of every negated product is collected once here instead of inside each pair adder.
    // Adding two correction bits in every level-one cell cost extra LUTs in the pair adders.
    logic [4:0] negc1;
    assign negc1 = 5'($countones(r1_rep));

    // ---------------------------------------------------------------- R1b: the middle of the tree
    // The tree is now two stages, so the lane gains one clock of latency and its block-sum path is halved.
    // EVERYTHING that describes this block crosses this register, not only the four sums: the exponent, the two
    // significands, the NaN flag and the valid bit. My first version crossed the sums alone and left the
    // exponent one cycle early, so the align used the wrong E. The vector gate showed it at the first block
    // whose answer is not zero.
    logic signed [9:0] r1b_s[8] = '{default: '0};
    logic [4:0]     r1b_cnt = '0;
    (* shreg_extract = "no" *) logic signed [10:0] r1b_sf = '0;
    logic [3:0]     r1b_na = '0;
    (* shreg_extract = "no" *) logic [3:0] r1b_nw = '0;
    (* shreg_extract = "no" *) logic r1b_nan = 1'b0;
    logic           r1b_v = 1'b0;
    logic           r1b_l = 1'b0;

    always_ff @(posedge clk) begin : reg1b
        for (int i = 0; i < 8; i++) r1b_s[i] <= s1a[i];
        r1b_cnt <= negc1;
        r1b_l <= r1_l;
        r1b_sf  <= r1_sf;
        if (!SHARE_CTL) r1b_na <= r1_na;
        r1b_nw  <= r1_nw;
        r1b_nan <= r1_nan;
        r1b_v   <= r1_v;
    end

    // ---------------------------------------------------------------- stage 1b: the second half
    s_t s1;
    logic signed [12:0] sx[8];
    for (genvar i = 0; i < 8; i++) begin : g_sx
        assign sx[i] = {{3{r1b_s[i][9]}}, r1b_s[i]};
    end
    assign s1 = sx[0] + sx[1] + sx[2] + sx[3] + sx[4] + sx[5] + sx[6] + sx[7]
              + $signed({8'd0, r1b_cnt});

    // ---------------------------------------------------------------- R2: after the block sum
    s_t         r2_s;
    (* shreg_extract = "no" *) logic signed [10:0] r2_sf;
    logic [3:0] r2_na;
    (* shreg_extract = "no" *) logic [3:0] r2_nw;
    (* shreg_extract = "no" *) logic r2_nan;
    logic       r2_v = 1'b0;
    logic       r2_l = 1'b0;

    always_ff @(posedge clk) begin : reg2
        r2_s   <= s1;
        r2_l   <= r1b_l;
        r2_sf  <= r1b_sf;
        if (!SHARE_CTL) r2_na <= r1b_na;
        r2_nw  <= r1b_nw;
        r2_nan <= r1b_nan;
        r2_v   <= r1b_v;
    end

    // ---------------------------------------------------------------- stage 2: the term
    // UE6M2 significands are 4..7, so stage 1 reaches 8*S = 18,432 (16 signed bits)
    // and stage 2 reaches 8*u = 129,024 (18 signed bits). UE5M3 keeps the package
    // widths because its significands reach 15.
    localparam int unsigned T1W = (FMT == SCALE_UE6M2) ? 16 : U_W;
    localparam int unsigned T2W = (FMT == SCALE_UE6M2) ? 18 : TERM_W;
    logic signed [T1W-1:0]    t2_u;
    logic signed [T2W-1:0]    t2;
    logic [3:0] tm_nx;
    assign tm_nx = SHARE_CTL ? ctl_na2 : r2_na;
    term_mul #(.FMT(FMT), .XW(T1W), .YW(T2W)) u_tm (.s(r2_s), .n_w(r2_nw), .n_x(tm_nx), .u(t2_u), .t(t2));

    // ---------------------------------------------------------------- R3: after the term
    logic signed [T2W-1:0] r3_t;
    logic signed [TERM_W-1:0] r3_t_ext;
    assign r3_t_ext = r3_t;
    (* shreg_extract = "no" *) logic signed [10:0] r3_sf;
    (* shreg_extract = "no" *) logic r3_nan;
    logic                     r3_v = 1'b0;
    logic                     r3_l = 1'b0;

    always_ff @(posedge clk) begin : reg3
        r3_t   <= t2;
        r3_l   <= r2_l;
        r3_sf  <= r2_sf;
        r3_nan <= r2_nan;
        r3_v   <= r2_v;
    end

    // ---------------------------------------------------------------- stage 3: the alignment
    logic signed [ACC_W-1:0]  a3;
    logic                     a3_ovf;

    align_shift u_as (.t(r3_t_ext), .s_full(r3_sf), .a(a3), .ovf(a3_ovf));

    // ---------------------------------------------------------------- R4: after the alignment
    logic signed [ACC_W-1:0] r4_a;
    logic                    r4_ovf;
    (* shreg_extract = "no" *) logic r4_nan;
    logic                    r4_v = 1'b0;
    logic                    r4_l = 1'b0;

    always_ff @(posedge clk) begin : reg4
        r4_a   <= a3;
        r4_l   <= r3_l;
        r4_ovf <= a3_ovf;
        r4_nan <= r3_nan;
        r4_v   <= r3_v;
    end

    // ---------------------------------------------------------------- stage 4: the accumulator
    logic acc_ovf;

    // THE CLEAR NOW COMES FROM THE DATA, NOT FROM THE WALK. `last_q` is the last block's marker one clock after the
    // accumulator took it, which is the clock the register holds the finished sum. Clearing here is safe because the
    // next output element's first block is still in the pipeline: it is read on the first step of the next element and
    // fired on the step after that, so it reaches the accumulator two clocks later. Measured in the sequencer, the gap
    // is one clock. `clr` still clears, for the run's own reset and for a testbench that drives it.
    logic last_q = 1'b0;
    logic valid_q = 1'b0;
    logic acc_clr;
    logic r4_v_use, last_use, valid_use;

    generate
        if (SHARE_CTL) begin : g_ctl_shared
            assign r4_v_use = ctl_v4;
            assign last_use = ctl_last;
            assign valid_use = ctl_valid;
        end else begin : g_ctl_local
            assign r4_v_use = r4_v;
            assign last_use = last_q;
            assign valid_use = valid_q;
        end
    endgenerate

    assign acc_clr = clr | last_use;

    // A NaN block does not reach the register at all: one gate on the clock enable, instead of forty-eight
    // gates that would force the data to zero. The flag says the element is poisoned.
    acc48 u_acc (.clk(clk), .clr(acc_clr), .en(r4_v_use & ~r4_nan), .a(r4_a), .acc(acc), .ovf(acc_ovf));

    always_ff @(posedge clk) last_q <= r4_l;

    // The flags start at zero for the same reason as the valid bits above.
    logic ovf_q     = 1'b0;
    logic nan_q     = 1'b0;

    always_ff @(posedge clk) begin : flags
        if (acc_clr) begin
            ovf_q   <= 1'b0;
            nan_q   <= 1'b0;
            valid_q <= 1'b0;
        end else begin
            // A block that added nothing cannot overflow the register, so its clamp flag says nothing either.
            ovf_q   <= ovf_q | (r4_v_use & ~r4_nan & (r4_ovf | acc_ovf));
            nan_q   <= nan_q | (r4_v_use & r4_nan);
            valid_q <= r4_v_use;
        end
    end

    assign ovf       = ovf_q;
    assign nan       = nan_q;
    assign acc_valid = valid_use;

    // THE LAST BLOCK OF THE ELEMENT IS MARKED, NOT DETECTED. This used to be `valid_q & ~(r1_v | r1b_v | r2_v | r3_v |
    // r4_v)`, which is true only when nothing is behind the accumulator, so it needed the sequencer to stop firing for
    // six clocks after every output element and those six clocks were dead. The marker makes the pulse independent of
    // whether the pipeline is full, which is what lets the next element start on the very next clock.
    // MEASURED: 224 clocks per image before, 201 after, with the same 196 fires and the same answers.
    assign acc_last = last_use;

endmodule
