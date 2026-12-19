// tile_encode.sv
//
// One building block: the backward pass's encoder. It reads a window of integers SIXTEEN IMAGES AT A TIME and writes
// 16 by 16 tiles of payload codes into the tile store, with ONE scale code for each tile.
//
// WHY THIS EXISTS AT ALL. The lane's operand is sixteen payload codes and one scale code. The window holds integers at
// forty bits. Something has to sit between them, and it has to give a whole tile ONE scale, because that is the shape
// the backward pass was measured with (`fixp_train.encode_tiles`, ADR-024 and ADR-033): a 16 by 16 tile of 256 values
// under a single scale.
//
// THE THREE PARTS ARE ALL GATED ALREADY.
//
//   `amax16p`    the maximum of 256 values, sixteen at a time. Its own bench runs 39 tiles of 256 values.
//   `enc_block`  the payload codes and the scale of sixteen values, and it takes the maximum ON A PORT, which is
//                exactly what a tile needs: the maximum of the TILE and not of the sixteen values it is coding.
//   the window   sixteen images of one feature, one column per read, answered the next clock.
//
// So this file owns no arithmetic. It owns the ORDER: two passes over the window, one to find the tile's maximum and
// one to code and write each of its sixteen records.
//
// A COLUMN COSTS TWO CLOCKS: one to ask the window, one to use the answer. `phi` is that phase, and it keeps the
// address and the data one clock apart without a second counter. Thirty two clocks per pass, so a tile is about eighty
// clocks and a whole layer of thirty two tiles is about two and a half thousand.
//
// THE AXIS ASSIGNMENT, AND WHY IT IS THE CHEAP ONE. Bank = feature within the tile, nibble position = image within the
// block. The window's column read is sixteen images of ONE feature, which is exactly one record, so filling a tile costs
// one record per column read: no transpose and no scatter. Put the banks on the images instead and one record needs
// sixteen nibbles scattered into sixteen banks.
//
// THE TILE INDEX is `base + block * n_groups + group`. The reader computes the same expression from the same register.

`timescale 1ns/1ps

module tile_encode
  import fpg4_pkg::*;
#(
    parameter int unsigned DW  = 40,      // bits per integer in the window
    parameter int unsigned AW  = 6,       // log2 of the window's position count
    parameter int unsigned BAW = 3,       // log2 of the window's block count
    parameter int unsigned GAW = 2,       // log2 of the number of tiles along the positions
    parameter int unsigned TAW = 8        // the tile store's address width
)(
    input  logic                     clk,
    input  logic                     clr,

    // ONE RUN. Everything a run acts on arrives with `start` and is latched, so a run cannot pick up a later value.
    input  logic                     start,
    input  logic signed [8:0]        p_exp,       // the point of the operand
    input  logic                     up,          // the scale rule: 0 nearest, 1 at or above (ADR-032)
    // A COUNT NEEDS ONE MORE BIT THAN THE INDEX IT COUNTS TO. `n_blocks` is how many groups there are, so eight is a
    // legal count and does not fit in the three bits an index of eight does. The first version passed both at the index
    // width, so eight became nought and the run stopped after one group.
    input  logic [GAW:0]             n_groups,    // tiles along the positions
    input  logic [BAW:0]             n_blocks,    // groups of sixteen images
    input  logic [TAW-1:0]           base,        // the first tile index of this operand
    output logic                     busy,
    output logic                     done,

    // THE WINDOW'S READ PORT. One column per clock, answered on the next clock.
    output logic                     win_en,
    output logic [BAW-1:0]           win_blk,
    output logic [AW-1:0]            win_pos,
    input  logic signed [DW-1:0]     win_vec[16],      // column: sixteen images of one position
    input  logic signed [DW-1:0]     win_row_vec[16],  // row: sixteen positions of one image
    input  logic                     win_row_mode,
    input  logic                     win_valid,

    // THE TILE STORE'S WRITE PORT. One record of sixteen payload codes, and the tile's scale once per tile.
    output logic                     tw_en,
    output logic [TAW-1:0]           tw_tile,
    output logic [3:0]               tw_bank,
    output payload_t                 tw_block[BLOCK],
    output logic                     tw_sc_en,
    output scale_t                   tw_sc_code,
    // THE RECTIFIER'S MASK (docs/rtl-plan.md 5.130, 5.131). `z > 0` is positive AND not zero, which a sign bit alone is
    // not: 602 of 7,897 positive pre-activations in one batch encode to a zero payload. So the encoder, which holds the
    // integer, emits one bit per value with the record it belongs to.
    output logic                     tw_msk_en,
    output logic [BLOCK-1:0]         tw_msk,
    output logic [31:0]              tiles,
    output logic [31:0]              clips,


    // THE SHARED ENCODER AND MAXIMUM UNIT (`encoder/enc_share.sv`). ONE `enc_block` AND ONE `amax16p` SERVE THIS BLOCK
    // AND THE STREAMING READ-OUT PATH, because the one engine runs one of the two paths at a time.
    output logic                     enc_start_o,
    output logic signed [8:0]        enc_p_exp_o,
    output logic                     enc_up_o,
    output logic signed [ACC_W-1:0]  enc_v_o[BLOCK],
    output logic                     enc_vs_o[BLOCK],
    output logic signed [ACC_W-1:0]  enc_amax_o,
    output logic                     enc_amax_ok_o,
    input  payload_t                 enc_p_i[BLOCK],
    input  scale_t                   enc_scale_i,
    input  logic                     enc_clip_i,
    input  logic                     enc_done_i,
    output logic                     amax_start_o,
    output logic                     amax_valid_o,
    output logic                     amax_last_o,
    output logic signed [ACC_W-1:0]  amax_v_o[4],
    input  logic signed [ACC_W-1:0]  amax_mag_i,
    input  logic                     amax_done_i,
    input  logic signed [ACC_W-1:0]  amax_mag_now_i[4]
);

    typedef enum logic [3:0] {S_IDLE, S_AMAX, S_AWAIT, S_COL, S_MAG, S_CODE, S_WRITE, S_NEXT, S_DONE} state_e;
    state_e st;
    logic [15:0] tiles_q, clips_q;
    assign tiles = {16'd0, tiles_q};
    assign clips = {16'd0, clips_q};

    // the run's own values, latched when it starts
    logic signed [8:0]       pe_q;
    logic                    up_q;
    logic [GAW:0]            ng_q;
    logic [BAW:0]            nb_q;
    logic [TAW-1:0]          base_q;

    logic [BAW-1:0]          blk_q;        // the batch group
    logic [GAW-1:0]          fg_q;         // the tile along the positions
    logic [TAW-1:0]          tile_q;       // the tile index base + blk*ng + fg, stepped by one: no multiply
    logic [3:0]              k_q;          // the column inside the tile
    logic [2:0]              amc;          // max pass: 0 ask, 1 wait for the column, 2..5 the four 4-value groups
    logic                    phi;          // 0 the address clock, 1 the data clock
    // A RESPONSE IS ONLY ACCEPTED FOR A REQUEST THIS STATE ISSUED. In row mode the window HOLDS its last row result on
    // `win_valid`; entering S_COL on the phi=1 clock (after S_WRITE) accepted the held row of the previous bank before
    // any request for this bank was made. `reqed` is set on the phi=0 request clock and cleared on the accept.
    logic                    reqed;
    scale_t                  sc_q;         // the tile's scale code, latched when the first record is coded

    // THE WINDOW ADDRESS. In the payload pass `phi` low asks, `phi` high uses the answer; in the max pass the ask is
    // one clock at amc 0 and the column is used on amc 2..5 (four groups of four values).
    assign win_en  = ((st == S_COL) || ((st == S_AMAX) && (amc == 3'd0))) && !phi;
    assign win_blk = blk_q;
    assign win_pos = AW'({fg_q, k_q});

    // ------------------------------------------------------------------ the tile's maximum
    // FOUR VALUES A CLOCK, NOT SIXTEEN. `amax16p` folds its unit maxima with one comparator per fold stage; with
    // UNITS=16 the fold is three 48-bit comparators deep in one clock and the routed build measured it at 11.1 ns
    // (WNS -1.33 ns on bitstream 2, the worst path in the chip). UNITS=4 is one comparator deep, costs a third of
    // the LUTs and half the registers, and the max pass takes four clocks per column instead of one.
    // THE FOUR-VALUE GROUP IS SHARED BY THE MAX PASS AND THE MAGNITUDE PASS. Both passes walk groups of four
    // values from the window, so one selector serves both ports and the row/column choice is made once per group.
    // THE WINDOW ANSWER IS REGISTERED BEFORE THE MAGNITUDE UNIT. The block-RAM clock-to-output plus the row/column
    // mux plus mag48 could not fit in one 10 ns clock (the routed build failed by 0.202 ns). `grp_q` takes the mux
    // output on the edge before the group is used, so the BRAM path ends at a register and the magnitude unit starts
    // from that register. The next group fills `grp_q` while the current group is consumed, so each pass keeps its
    // original clock count.
    logic [1:0]               mag_step_q;
    logic [1:0]               grp_sel;
    logic [3:0]               grp_base;
    logic signed [DW-1:0]     grp_vec[4];
    logic signed [DW-1:0]     grp_q[4];

    always_comb begin
        if (st == S_MAG) begin
            grp_sel = (mag_step_q == 2'd3) ? 2'd0 : (mag_step_q + 2'd1);
        end else if (st == S_AMAX) begin
            grp_sel = amc[1:0] - 2'd1;           // amc 1..4 -> group 0..3; other values are not captured
        end else begin
            grp_sel = 2'd0;
        end
        grp_base = {grp_sel, 2'b00};
        for (int i = 0; i < 4; i++) begin
            grp_vec[i] = win_row_mode ? win_row_vec[grp_base + 4'(i)] : win_vec[grp_base + 4'(i)];
        end
        for (int i = 0; i < 4; i++) amax_v_o[i] = ACC_W'(grp_q[i]);
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int i = 0; i < 4; i++) grp_q[i] <= '0;
        end else begin
            if (st == S_AMAX && ((amc == 3'd1 && win_valid) || (amc >= 3'd2 && amc < 3'd5))) begin
                for (int i = 0; i < 4; i++) grp_q[i] <= grp_vec[i];
            end
            if (st == S_COL && phi && win_valid && reqed) begin
                for (int i = 0; i < 4; i++) grp_q[i] <= grp_vec[i];
            end
            if (st == S_MAG && (mag_step_q != 2'd3)) begin
                for (int i = 0; i < 4; i++) grp_q[i] <= grp_vec[i];
            end
        end
    end

    assign amax_valid_o = (st == S_AMAX) && (amc >= 3'd2);
    assign amax_last_o  = amax_valid_o && (amc == 3'd5) && (k_q == 4'd15);
    assign amax_start_o = amax_valid_o && (amc == 3'd2) && (k_q == 4'd0);

    // ------------------------------------------------------------------ the block coder
    logic                     enc_start;

    // `enc_block` WANTS THE MAGNITUDE AND THE SIGN SEPARATELY, not a signed value. Its port comment says "the sixteen
    // magnitudes at the layer point, from the collector", and the collector runs `mag48` on each value first. This file
    // fed the signed value into the magnitude port, so every negative integer arrived as a forty eight bit two's
    // complement number, which is a magnitude of about 2^48: every code clipped to the top of the grid.
    // FOUR MAGNITUDE UNITS SHARED OVER FOUR CLOCKS. Sixteen mag48 instances per encoder cost 1,152 LUT; the
    // magnitude pass is not on a throughput edge that needs all sixteen in one clock. Four units read the held
    // window column four values per clock and fill the same sixteen-slot magnitude/sign registers.
    logic signed [DW-1:0]     mag_src[4];
    logic [ACC_W-1:0]         mag_w[4];
    logic [ACC_W-1:0]         enc_mag_q[BLOCK];
    logic [BLOCK-1:0]         enc_sgn_q;
    logic                     enc_started_q;

    always_comb begin
        for (int i = 0; i < 4; i++) mag_src[i] = grp_q[i];
    end
    always_comb begin
        for (int gm = 0; gm < 4; gm++) mag_w[gm] = ACC_W'(amax_mag_now_i[gm]);
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin
            enc_v_o[i]  = signed'(enc_mag_q[i]);
            enc_vs_o[i] = enc_sgn_q[i];
        end
    end

    // THE MASK IS MADE WHILE THE MAGNITUDES ARE MADE. Both need the same sixteen selected values, four per
    // clock, so four comparators replace sixteen and the row/column selection is already done in `grp_vec`.
    logic [BLOCK-1:0] msk_q;
    logic [3:0]       msk_step;
    always_comb begin
        for (int i = 0; i < 4; i++) msk_step[i] = (mag_src[i] > 0);
    end
    // Shift the mask four bits at a time instead of writing at a dynamic index. After the four magnitude
    // groups, group nought sits in bits 3:0 and group three in bits 15:12, the same order the old indexed
    // write produced, and the register no longer needs a decode on mag_step_q.
    always_ff @(posedge clk) begin
        if (clr) begin
            msk_q <= '0;
        end else if (st == S_MAG) begin
            msk_q <= {msk_step, msk_q[15:4]};
        end
    end

    assign enc_start     = (st == S_CODE) && !enc_started_q;
    assign enc_start_o   = enc_start;
    assign enc_p_exp_o   = pe_q;
    assign enc_up_o      = up_q;
    assign enc_amax_o    = amax_mag_i;
    assign enc_amax_ok_o = 1'b1;                 // the maximum is already held: the first pass found it

    // ------------------------------------------------------------------ the write port
    assign tw_en      = (st == S_WRITE);
    // THE INDEX THE READER WILL ALSO COMPUTE: base + block * groups + group. Both sides read `n_groups` from the same
    // register, so the two cannot disagree about a tile's address.
    // THE TILE INDEX IS A RUNNING BASE: base + block * groups + group steps by one at every S_NEXT (the group is the
    // minor axis). A multiply here was one of the last two DSP48E1s in the bitstream.
    assign tw_tile    = tile_q;
    assign tw_bank    = k_q;
    assign tw_sc_en   = (st == S_WRITE) && (k_q == 4'd0);
    assign tw_sc_code = sc_q;
    assign tw_msk_en  = (st == S_WRITE);
    assign tw_msk     = msk_q;

    always_comb begin
        for (int i = 0; i < BLOCK; i++) tw_block[i] = enc_p_i[i];
    end

    assign busy = (st != S_IDLE) && (st != S_DONE);
    assign done = (st == S_DONE);

    always_ff @(posedge clk) begin
        if (clr) begin
            st     <= S_IDLE;
            pe_q   <= '0;
            up_q   <= 1'b0;
            ng_q   <= '0;
            nb_q   <= '0;
            base_q <= '0;
            blk_q  <= '0;
            fg_q   <= '0;
            tile_q <= '0;
            k_q    <= '0;
            amc    <= 3'd0;
            phi    <= 1'b0;
            reqed  <= 1'b0;
            sc_q   <= '0;
            mag_step_q <= 2'd0;
            enc_started_q <= 1'b0;
            enc_sgn_q <= '0;
            for (int i = 0; i < BLOCK; i++) enc_mag_q[i] <= '0;
            tiles_q <= 16'd0;
            clips_q <= 16'd0;
        end else begin
            phi <= ~phi;
            case (st)
                S_IDLE: if (start) begin
                    pe_q   <= p_exp;
                    up_q   <= up;
                    ng_q   <= n_groups;
                    nb_q   <= n_blocks;
                    base_q <= base;
                    blk_q  <= '0;
                    fg_q   <= '0;
                    tile_q <= base;
                    k_q    <= '0;
                    amc    <= 3'd0;
                    phi    <= 1'b0;
                    st     <= S_AMAX;
                end
                S_AMAX: begin
                    if (amc == 3'd0) begin
                        if (!phi) amc <= 3'd1;                 // the ask went out on this clock
                    end else if (amc == 3'd1) begin
                        if (win_valid) amc <= 3'd2;            // the column is on win_vec for amc 2..5
                    end else if (amc == 3'd5) begin
                        amc <= 3'd0;
                        if (k_q == 4'd15) begin
                            // THE MAXIMUM IS NOT READY YET. The fold takes three clocks after the last group, so
                            // the payload pass waits for `amax_done`.
                            k_q <= '0;
                            st  <= S_AWAIT;
                        end else begin
                            k_q <= k_q + 4'd1;
                        end
                    end else begin
                        amc <= amc + 3'd1;
                    end
                end
                S_AWAIT: if (amax_done_i) st <= S_COL;
                S_COL: if (!phi) reqed <= 1'b1;
                       else if (win_valid && reqed) begin
                           reqed <= 1'b0;
                           mag_step_q <= 2'd0;
                           st <= S_MAG;
                       end
                S_MAG: begin
                    // Constant shift: each new group enters the top four slots. After four groups the
                    // order is the same as the old mag_step_q*4+i indexed write, with no dynamic write.
                    for (int i = 0; i < BLOCK - 4; i++) enc_mag_q[i] <= enc_mag_q[i + 4];
                    for (int i = 0; i < 4; i++) enc_mag_q[BLOCK - 4 + i] <= mag_w[i];
                    for (int i = 0; i < BLOCK - 4; i++) enc_sgn_q[i] <= enc_sgn_q[i + 4];
                    for (int i = 0; i < 4; i++) enc_sgn_q[BLOCK - 4 + i] <= mag_src[i][DW-1];
                    if (mag_step_q == 2'd3) begin
                        enc_started_q <= 1'b0;
                        st <= S_CODE;
                    end else begin
                        mag_step_q <= mag_step_q + 2'd1;
                    end
                end
                S_CODE: begin
                    if (enc_start) enc_started_q <= 1'b1;
                    if (enc_done_i) begin
                        if (enc_clip_i) clips_q <= clips_q + 16'd1;
                        // THE TILE'S SCALE IS LATCHED HERE, one clock BEFORE the write that carries it.
                        sc_q <= enc_scale_i;
                        st   <= S_WRITE;
                    end
                end
                S_WRITE: begin
                    // THE COUNTER COUNTS TILES, NOT RECORDS. It is called `tiles` and the caller compares it with the
                    // number of tiles it asked for; incrementing per record made sixteen of them.
                    if (k_q == 4'd15) tiles_q <= tiles_q + 16'd1;
                    if (k_q == 4'd15) begin
                        k_q <= '0;
                        st  <= S_NEXT;                           // one clock with no write, then the next tile
                    end else begin
                        k_q <= k_q + 4'd1;
                        st  <= S_COL;
                    end
                end
                S_NEXT: begin
                    // THE COMPARISON IS DONE AT THE COUNT WIDTH. `fg_q + 1` at the INDEX width wraps at the top, so the
                    // last group compared as nought against a count of four and the machine looped for ever.
                    tile_q <= tile_q + TAW'(1);
                    if ((GAW+1)'(fg_q) + (GAW+1)'(1) >= ng_q) begin
                        fg_q <= '0;
                        if ((BAW+1)'(blk_q) + (BAW+1)'(1) >= nb_q) st <= S_DONE;
                        else begin
                            blk_q <= blk_q + BAW'(1);
                            st    <= S_AMAX;
                        end
                    end else begin
                        fg_q <= fg_q + GAW'(1);
                        st   <= S_AMAX;
                    end
                end
                // THE BLOCK MUST COME BACK. Holding `done` high leaves a caller that waits for `done` no run at all:
                // the second operand was never started and the bench read an untouched region.
                S_DONE: st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
