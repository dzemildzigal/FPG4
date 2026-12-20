`timescale 1ns/1ps

// collector: four groups of four answers become one block of sixteen, and the block's largest magnitude is taken while
// the groups arrive.
//
// WHY THIS BLOCK EXISTS. One store address answers four values, because the store holds one bank per lane. The encoder
// needs sixteen values at once, because one scale code covers a block of sixteen. So the four values of one address are
// only a quarter of a block. Something must hold them until the other three arrive.
//
// IT ALSO FINDS THE MAXIMUM, AND THAT IS NOT EXTRA WORK. This block sits idle for most of a block: the read out offers
// one group every six clocks, so between groups there are five clocks in which nothing happens. The maximum needs one
// comparator per lane per group. Measured at build 63, the maximum was the worst path in the whole design because it
// had to do a multiplexer, a magnitude unit, a comparator and the clock enable in one clock, on values that were all
// present at once. Here the values arrive in the order the units want them, so there is no multiplexer at all, and the
// work is spread over the clocks the block spends waiting anyway.
//
// The encoder no longer measures anything. It receives sixteen values AND the answer for the block's scale.
//
// THE SHELF IS RELEASED ON THE HANDOVER AND NOT ON `done`. `enc_block` copies all sixteen values into its own `val` at
// `start`, so it reads the shelf exactly once, on one clock, and never again. Measured at build 62, holding the shelf
// until `done` made the read out wait 2,413 clocks in one pass, 24.1 microseconds, which is 18.9 clocks per block.
//
// THE CLOCKS, IN FULL:
//   T      the sixteenth value is written, the shelf seals
//   T+2    `start` rises, the encoder latches all sixteen into `val`
//   T+4    the maximum answers
//   T+4    `busy` clears, the shelf accepts arrivals again
// The read out waits two clocks per block, and the maximum is already done by then.
//
// `amax_take` IS THE HANDSHAKE FOR THE MAXIMUM, AND IT REMOVES A RACE. Clearing `amax_ok` when the next block starts
// lets a fast read out clear it one clock before the encoder looks, which would hang the encoder waiting for a maximum
// that had already been overwritten. So the flag clears when the encoder TAKES it, one take per block.
//
// A REFUSED GROUP IS COUNTED IN VALUES, because a dropped group loses four values and a counter of groups would
// understate the loss by that factor. A silent drop is a lie.

module collector
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,             // values per arriving group, one per store lane
    parameter int unsigned BLOCK = 16             // values per encoded block, sixteen
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    rot,          // forward rotation enable (narrow path does not rotate)
    input  logic                    v_valid,      // one group arrived, v_data is good on this clock
    input  logic signed [ACC_W-1:0] v_data[LANES],
    output logic signed [ACC_W-1:0] q[BLOCK],     // the sixteen gathered magnitudes, unsigned bits in a signed carrier
    output logic                    qs[BLOCK],    // the sign of each of the sixteen, bit 47 of the arriving value
    output logic [BLOCK-1:0]        qpos,
    input  logic signed [ACC_W-1:0] amax,         // the largest magnitude of the sealed block, from the shared maximum unit
    output logic                    amax_ok,      // `amax` is final and has not been taken yet
    input  logic                    amax_take,    // one clock: the encoder copied `amax`
    input  logic                    amax_done,    // one clock: `amax` is the answer for this block
    output logic                    max_start,    // the shared maximum unit: first group of a block
    output logic                    max_valid,    // a group arrived
    output logic                    max_last,     // this group is the last of the block
    output logic signed [ACC_W-1:0] max_v[4], // the group, raw (UNITS=4)
    input  logic signed [ACC_W-1:0] mag_now[4],
    output logic                    full,         // a complete block is waiting for the encoder to copy it
    output logic                    start,        // one clock, the encoder may copy the block now
    input  logic                    done,         // the encoder has finished with the block
    output logic                    send,         // one clock, hand the encoded block on
    output logic [1:0]              groups,       // how many groups are held, for a debug read
    output logic [31:0]             drops         // values refused because the shelf still held a block
);

    localparam int unsigned GROUPS = BLOCK / LANES;

    logic [BLOCK-1:0][ACC_W-1:0] shelf;
    // THE SHELF HOLDS MAGNITUDES AND THE SIGNS RIDE BESIDE THEM, AND THAT IS LEVER SIX.
    //
    // The quantiser used to take the signed value and compute |v| itself, with `mag48`: `v[47] ? ~v + 1 : v`. That is a
    // forty eight bit carry chain, and on the routed build 67 checkpoint it was eleven CARRY4 cells in one column with a
    // LUT and a 0.686 ns net in front of it, about 2.1 ns of the worst path in the whole design. The magnitude cannot be
    // made cheaper; it can only be moved to a clock where it is free. This is that clock: the group arrives here one
    // register before the encoder selects from it, so computing |v| on arrival costs nothing and no stage is added.
    //
    // THE MAXIMUM UNIT STILL TAKES THE RAW VALUE. `amax16p` computes its own magnitude per lane, and leaving it alone
    // keeps a block that is proven on silicon out of this change.
    logic [BLOCK-1:0]            shelf_s;         // the sign of each shelf entry
    logic [BLOCK-1:0]            shelf_p;         // pre-activation positive mask
    logic                        sealed;          // the shelf holds a complete block
    logic                        busy;            // the encoder has been told, and has not yet copied it
    logic                        start_q;
    logic                        free_q;          // one clock after `start`, when the copy has certainly happened
    logic [1:0]                  g;                // groups gathered
    logic                        accept;
    logic                        amax_ok_q;

    assign accept  = v_valid && !sealed;
    assign full    = sealed;
    assign groups  = g;
    assign amax_ok = amax_ok_q;

    // THE MAXIMUM UNIT IS SHARED AND LIVES IN `enc_share`. These are the group strobes it needs, exactly the ones the
    // unit took when it sat inside this file.
    assign max_start = accept && (g == 2'd0);
    assign max_valid = accept;
    assign max_last  = accept && (g == 2'(GROUPS - 1));
    always_comb begin
        for (int k = 0; k < 4; k++) max_v[k] = (k < LANES) ? v_data[k] : '0;
    end

    always_comb for (int i = 0; i < BLOCK; i++) q[i] = shelf[i];
    always_comb for (int i = 0; i < BLOCK; i++) qs[i] = shelf_s[i];
    assign qpos = shelf_p;

    // THE SHARED MAXIMUM UNIT ALREADY COMPUTES THE MAGNITUDES of the same group.
    logic [ACC_W-1:0] vmag[LANES];
    logic             vsgn[LANES];

    always_comb begin
        for (int k = 0; k < LANES; k++) vmag[k] = ACC_W'(mag_now[k]);
        for (int k = 0; k < LANES; k++) vsgn[k] = v_data[k][ACC_W-1];
    end

    // THE MAXIMUM UNIT: `max_start`, `max_valid`, `max_last` and `max_v` above drive it; `amax` and `amax_done`
    // come back from it.

    always_ff @(posedge clk) begin
        if (clr) begin
            sealed    <= 1'b0;
            busy      <= 1'b0;
            start_q   <= 1'b0;
            free_q    <= 1'b0;
            g         <= 2'd0;
            send      <= 1'b0;
            drops     <= 32'd0;
            shelf_p   <= '0;
            // `amax_ok_q` MUST BE RESET HERE. It was not, so it started as X, and X made the bench's wait loop fall
            // through on the first block and read a maximum that had not happened yet. The bench said `got x want 1`,
            // which is the one failure that names the cause instead of the symptom.
            amax_ok_q <= 1'b0;
        end else begin
            send   <= 1'b0;
            free_q <= start_q;

            // THE ARRIVAL. Slot `group * LANES + lane`.
            if (accept) begin
                for (int k = 0; k < LANES; k++) shelf[(g * LANES) + k] <= vmag[k];
                for (int k = 0; k < LANES; k++) shelf_s[(g * LANES) + k] <= vsgn[k];
                for (int k = 0; k < LANES; k++) shelf_p[(g * LANES) + k] <= (v_data[k] != '0) && !v_data[k][ACC_W-1];
                if (g == 2'(GROUPS - 1)) begin
                    g      <= 2'd0;
                    sealed <= 1'b1;
                end else begin
                    g <= g + 2'd1;
                end
            end

            // THE MAXIMUM IS READY FOUR CLOCKS AFTER THE LAST GROUP, AND THE FLAG HOLDS IT UNTIL IT IS TAKEN.
            if (amax_done) amax_ok_q <= 1'b1;
            if (amax_take) amax_ok_q <= 1'b0;

            // `start` IS REGISTERED. As a combinational pulse it rose on the clock the sixteenth value was still being
            // written, so the encoder sampled slots 12 to 15 on that edge and got X.
            // `!start_q` KEEPS IT TO ONE CLOCK. Without it `busy` is still zero on the clock the pulse is already high,
            // so the condition holds a second time and the encoder is told twice. Measured: two starts per block.
            start_q <= sealed && !busy && !start_q;

            // THE SEAL AND THE INTERLOCK MOVE TOGETHER, ONE CLOCK AFTER THE COPY. Clearing the seal before `busy` rose
            // left a window where the shelf was neither sealed nor owned, and an arrival in that window overwrote the
            // block the encoder was reading.
            if (start_q) busy <= 1'b1;
            if (free_q) begin
                busy   <= 1'b0;
                sealed <= 1'b0;
            end

            // `send` MARKS THE HANDOVER TO THE WRITER, and it is the encoder's `done` rather than the copy, because the
            // block is not written anywhere until the encoder says so.
            if (done) send <= 1'b1;

            if (v_valid && sealed) drops <= drops + 32'(LANES);
        end
    end

    assign start = start_q;

endmodule
