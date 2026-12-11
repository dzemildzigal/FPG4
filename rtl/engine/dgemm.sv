// dgemm.sv
//
// One building block: the sequencer of a backward pass GEMM. It feeds `lane_array` the blocks of every output element
// in a fixed order and names the element it is working on, so the caller only has to place the right two blocks and
// two scale codes on the ports.
//
// WHY ONE SEQUENCER FOR BOTH FAMILIES. `dW = A^T dZ` sums over the batch and `dA = dZ W^T` sums over the classes. The
// lane cannot tell the two apart: it takes one block of sixteen values of each operand and its two scale codes, and it
// adds the block's contribution into its own accumulator. So the two families differ only in how many blocks the
// reduction has and which store answers the address. That is a counter, and this file is that counter.
//
// WHAT IT OWNS AND WHAT IT DOES NOT. It owns the order, the per element clear, the `in_last` on the final block, the
// reading of the accumulator and the four lane coordinates. It does NOT own the addresses of the operands: the caller
// puts the two blocks on the ports. That boundary is deliberate. The address patterns differ between the families in a
// way that belongs to the stores, and `tb_dgemm` proves this sequencer against the reference's own arrays first.
//
// THE ORDER, exactly. For every output row m, for every group of LANES output columns, for every block along the
// reduction axis. The accumulator of an element is read once, on the clock after the lane says it is final, and the
// next element set clears the lanes.
//
// LANES OUTPUT ELEMENTS PER PASS. Four lanes take four different output columns against the same reduction blocks, so
// a caller that broadcasts the first operand across the lanes and gives each lane its own second block computes four
// elements in the time a single lane computes one.

`timescale 1ns/1ps

module dgemm
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4
)(
    input  logic                            clk,
    input  logic                            clr,

    // ONE RUN. The three counts and the point are latched when `start` arrives, so a run acts on its own values only.
    input  logic                            start,
    input  logic [15:0]                     n_m,       // output rows
    input  logic [15:0]                     n_n,       // output columns, a multiple of LANES
    input  logic [7:0]                      n_b,       // blocks along the reduction axis
    input  logic signed [8:0]               p_exp,
    output logic                            busy,
    output logic                            done,

    // THE OPERANDS, one block per lane per clock, placed by the caller
    input  payload_t                        ia[LANES][BLOCK],
    input  payload_t                        iw[LANES][BLOCK],
    input  scale_t                          sc_a[LANES],
    input  scale_t                          sc_w[LANES],

    // WHERE THE SEQUENCER IS
    output logic [15:0]                     o_m,
    output logic [15:0]                     o_n0,
    output logic                            feed,      // the caller must drive the block for (o_m, o_n0) this clock

    // THE ANSWER, one clock with `take`
    output logic [15:0]                     r_m,
    output logic [15:0]                     r_n0,
    output logic signed [ACC_W-1:0]         acc[LANES],
    output logic                            take
);

    typedef enum logic [2:0] {S_IDLE, S_CLR, S_FEED, S_WAIT, S_TAKE, S_DONE} state_e;
    state_e st;

    logic [15:0] m_q, n_q, b_q;
    logic [15:0] nm_q, nn_q, nb_q;
    logic signed [8:0] pe_q;

    logic signed [ACC_W-1:0] acc_h[LANES];
    logic [15:0] rm_q, rn_q;

    // the lane array's own ports. THE THREE STROBES ARE COMBINATIONAL ON THE STATE, because a strobe that is true in a
    // state must be true with the data OF THAT STATE. My first version registered them, so the lane took its block one
    // clock after `feed` said the block was on the ports, which made every element the sum of the blocks shifted by
    // one. `enc_block.sv` carries the same fault and the same rule: registering a strobe is an off by one.
    logic                lane_clr, lane_in_valid, lane_in_last;
    logic signed [ACC_W-1:0] lane_acc[LANES];
    logic                lane_ovf[LANES], lane_nan[LANES], lane_acc_valid, lane_acc_last;
    payload_t            la[LANES][BLOCK], lw[LANES][BLOCK];
    scale_t              lsa[LANES], lsw[LANES];

    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            la[l]  = ia[l];
            lw[l]  = iw[l];
            lsa[l] = sc_a[l];
            lsw[l] = sc_w[l];
        end
    end

    lane_array #(.LANES(LANES)) u_lanes (
        .clk(clk), .clr(lane_clr), .in_valid(lane_in_valid), .in_last(lane_in_last),
        .ia(la), .iw(lw), .sc_a(lsa), .sc_w(lsw), .p_exp(pe_q),
        .acc(lane_acc), .ovf(lane_ovf), .nan(lane_nan),
        .acc_valid(lane_acc_valid), .acc_last(lane_acc_last));

    assign feed          = (st == S_FEED);
    assign lane_clr      = (st == S_CLR);
    assign lane_in_valid = (st == S_FEED);
    assign lane_in_last  = (st == S_FEED) && (b_q == nb_q - 16'd1);
    assign o_m   = m_q;
    assign o_n0  = n_q;
    assign take  = (st == S_TAKE);
    assign r_m   = rm_q;
    assign r_n0  = rn_q;
    assign busy  = (st != S_IDLE) && (st != S_DONE);
    assign done  = (st == S_DONE);

    always_comb begin
        for (int l = 0; l < LANES; l++) acc[l] = acc_h[l];
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st       <= S_IDLE;
            m_q      <= '0;
            n_q      <= '0;
            b_q      <= '0;
            nm_q     <= '0;
            nn_q     <= '0;
            nb_q     <= '0;
            pe_q     <= '0;
            rm_q     <= '0;
            rn_q     <= '0;
            for (int l = 0; l < LANES; l++) acc_h[l] <= '0;
        end else begin
            case (st)
                S_IDLE: if (start) begin
                    nm_q <= n_m;
                    nn_q <= n_n;
                    nb_q <= 16'(n_b);
                    pe_q <= p_exp;
                    m_q  <= '0;
                    n_q  <= '0;
                    b_q  <= '0;
                    st   <= (n_m == 0 || n_n == 0 || n_b == 0) ? S_DONE : S_CLR;
                end
                S_CLR: begin
                    // ONE CLOCK OF CLEAR, then the first block. The lane clears its accumulator on `clr` and takes a
                    // block on the next clock, which is the contract `tb_lane` drives.
                    b_q <= '0;
                    st  <= S_FEED;
                end
                S_FEED: begin
                    if (b_q == nb_q - 16'd1) st <= S_WAIT;
                    else                     b_q <= b_q + 16'd1;
                end
                S_WAIT: begin
                    // THE WAIT IS FOR `acc_last`, NOT FOR `acc_valid`. `acc_valid` is high for one cycle per block,
                    // five clocks behind the block, so it is high again and again while an element is being fed. My
                    // first version waited for `acc_valid` alone and therefore latched the accumulator after the
                    // FIRST block whose valid happened to land in this state. Measured in `tb_dgemm`: element [0][0]
                    // came back 20544 against 42720, and 20544 is exactly what the block by block model shows after
                    // block 2, which is the third block to arrive here.
                    //
                    // THE ANSWER IS ALSO LATCHED ONE STATE EARLY ON PURPOSE. Latching and asserting `take` in the
                    // same state would put the OLD accumulator on the ports while `take` was high.
                    if (lane_acc_valid && lane_acc_last) begin
                        for (int l = 0; l < LANES; l++) acc_h[l] <= lane_acc[l];
                        rm_q <= m_q;
                        rn_q <= n_q;
                        st   <= S_TAKE;
                    end
                end
                S_TAKE: begin
                    if (n_q + 16'(LANES) >= nn_q) begin
                        n_q <= '0;
                        if (m_q + 16'd1 >= nm_q) st <= S_DONE;
                        else begin
                            m_q <= m_q + 16'd1;
                            st  <= S_CLR;
                        end
                    end else begin
                        n_q <= n_q + 16'(LANES);
                        st  <= S_CLR;
                    end
                end
                S_DONE: st <= S_DONE;
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
