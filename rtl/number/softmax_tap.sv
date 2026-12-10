`timescale 1ns/1ps

// softmax_tap: the last layer's read out stream in, one row handed to `softmax_row` out.
//
// WHY IT EXISTS. `softmax_row` takes a row already in Q16 nats at a `frac` of sixteen. The engine hands out the last
// layer's answers as SIXTEEN bit... no: as FORTY EIGHT bit accumulator values, four per read, and the number is an
// integer at the layer's point P, not a nat. The two ends do not meet, and something has to sit at the join. That is
// this block: it collects four values per beat for one row, applies the published shift, and starts the row unit.
//
// THE SHIFT IS PUBLISHED, NOT CHOSEN HERE. `export_store.py` measures the widest row span on ten thousand training
// images, takes the guard that `fixp_softmax` enforces, and writes ONE number into the store header:
//
//     shift = (P - OFFSET + 16) - ceil(log2(widest span / (guard / 2)))
//
// For the MNIST model that is +8. This block applies whatever it is given, so a model whose logits already sit in Q16
// nats gets a shift of nought, and a model trained on fractions gets whatever its own span needs. The rule knows
// nothing about the width, the dataset or the model.
//
// THE ROUNDING IS THE REFERENCE'S. `fixp_train.shr_rn` rounds the MAGNITUDE to the nearest integer, a half AWAY from
// zero, and re-applies the sign, so a negative value rounds away from zero and not down. A plain arithmetic shift
// rounds toward minus infinity and biases every row down by half a unit. A left shift cannot lose a bit; it can only
// overflow, so it saturates and counts the saturation, because a wrapped logit would produce a plausible row and a
// silent wrong answer.
//
// WHY THE SHIFT IS ONE VALUE PER CLOCK AND NOT TEN IN PARALLEL. Ten forty eight bit shifts in one clock is a barrel
// shifter each, and the whole point of the plan's timing work was to stop stacking wide muxes in one path. One shared
// shifter costs nine extra clocks against the row unit's hundred and three, in a block that has to hide behind two
// hundred clocks of engine time per image. It also keeps the block inside the same 8 ns budget without a pipe stage.
//
// ORDER OF THE STREAM. The engine reads four accumulators per address, so value `i` of a row arrives in lane `i mod 4`
// of beat `i / 4`. This block does not assume the row is a whole number of beats: it takes lanes in order and stops at
// N, so the last beat's spare lanes are ignored rather than written into the next row.
//
// ONE ROW AT A TIME, AND A ROW IS ONE IMAGE. `start` is accepted only while `busy` is low, the same contract
// `softmax_row` has, so a caller can offer row i+1 on the clock it reads row i.

module softmax_tap
  import fpg4_pkg::*;
#(
    parameter int N     = 10,      // classes in a row
    parameter int LANES = 4,       // accumulators per read out beat
    parameter int ZW    = 48,      // accumulator width, signed
    parameter int Q     = 30       // fraction bits of p and dz, the row unit's `Q`
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,        // one clock: `shift`, `frac`, `target`, `batch_shift` are valid
    input  logic signed [7:0]    shift,        // the published shift, positive is a left shift
    input  logic [7:0]           frac,         // fraction bits the shifted row carries, 0 to 16
    input  logic [7:0]           target,       // the true class, below N
    input  logic [7:0]           batch_shift,  // dz is divided by 2^batch_shift
    input  logic                 v_valid,      // one clock per read out beat
    input  logic signed [ZW-1:0] v_data[LANES],

    output logic signed [ZW-1:0] z[N],         // the row in the row unit's form, for the bench and the probe
    output logic [31:0]          saturations,  // left shifts that had to clamp, a counter for the board
    output logic                 row_start,    // one clock, the row is offered to the row unit
    output logic [Q:0]           p[N],
    output logic signed [Q+1:0]  dz[N],
    output logic                 busy,         // this block is collecting, shifting or waiting on the row unit
    output logic                 done,         // one clock, `p` and `dz` are this row's answers
    output logic                 dead,
    output logic                 tiny_true,
    output logic [31:0]          loss_q24,
    output logic [63:0]          loss_sum,
    output logic [31:0]          rows,
    output logic [31:0]          dead_rows,
    output logic [31:0]          tiny_rows
);

    // ---------------------------------------------------------------- the shift, with the reference's rounding
    localparam logic signed [ZW-1:0] ZMAX = {1'b0, {(ZW-1){1'b1}}};
    localparam logic signed [ZW-1:0] ZMIN = {1'b1, {(ZW-1){1'b0}}};

    // `v` times two to the `s`, for either sign of `s`. A left shift saturates and counts; a right shift rounds the
    // magnitude to the nearest integer with a half away from zero, which is `fixp_train.shr_rn` exactly.
    function automatic logic signed [ZW-1:0] shift_one(input logic signed [ZW-1:0] v,
                                                       input logic signed [7:0]    s,
                                                       output logic                clamped);
        logic signed [95:0] w;
        logic        [ZW-1:0] mag, half;
        int unsigned n;
        clamped = 1'b0;
        if (s >= 0) begin
            w = 96'(v) <<< 7'(s);
            if (w > 96'(ZMAX)) begin
                w = 96'(ZMAX);
                clamped = 1'b1;
            end else if (w < 96'(ZMIN)) begin
                w = 96'(ZMIN);
                clamped = 1'b1;
            end
            return ZW'(w);
        end
        n = (s == -128) ? 7'd62 : int'(8'(-s));            // the reference clips at 62 bits
        if (n > 62) n = 62;
        mag  = (v[ZW-1]) ? ZW'(-v) : ZW'(v);                // |v|, exact for ZMIN because the width is ZW
        half = (n == 0) ? '0 : (ZW'(1) << (n - 1));
        mag  = (mag + half) >> n;
        return (v[ZW-1]) ? ZW'(-mag) : mag;
    endfunction

    // ---------------------------------------------------------------- the state
    typedef enum logic [2:0] {S_IDLE, S_CAP, S_SHIFT, S_GO, S_RUN, S_DONE} state_t;
    state_t st_q;

    logic signed [ZW-1:0] raw[N];
    logic signed [7:0]    shift_q;
    logic [7:0]           frac_q, target_q, batch_shift_q;
    logic [7:0]           idx;          // values captured so far, saturating at N
    logic [7:0]           k;            // which value the shared shifter is working on
    logic                 clamp_w;
    logic                 row_start_q, busy_q, done_q;

    logic row_done;

    softmax_row #(.N(N), .ZW(ZW), .Q(Q)) u_row (
        .clk(clk), .clr(clr), .start(row_start_q), .z(z),
        .target(target_q), .frac(frac_q), .batch_shift(batch_shift_q),
        .p(p), .dz(dz), .busy(), .done(row_done), .dead(dead), .tiny_true(tiny_true),
        .loss_q24(loss_q24), .loss_sum(loss_sum),
        .rows(rows), .dead_rows(dead_rows), .tiny_rows(tiny_rows));


    always_ff @(posedge clk) begin
        if (clr) begin
            st_q         <= S_IDLE;
            idx          <= 8'd0;
            k            <= 8'd0;
            shift_q      <= 8'sd0;
            frac_q       <= 8'd16;
            target_q     <= 8'd0;
            batch_shift_q <= 8'd0;
            row_start_q  <= 1'b0;
            busy_q       <= 1'b0;
            done_q       <= 1'b0;
            saturations  <= 32'd0;
            for (int i = 0; i < N; i++) begin
                raw[i] <= '0;
                z[i]   <= '0;
            end
        end else begin
            row_start_q <= 1'b0;
            done_q       <= 1'b0;
            case (st_q)
                S_IDLE: begin
                    busy_q <= 1'b0;
                    if (start) begin
                        shift_q       <= shift;
                        frac_q        <= frac;
                        target_q      <= target;
                        batch_shift_q <= batch_shift;
                        idx           <= 8'd0;
                        busy_q        <= 1'b1;
                        st_q          <= S_CAP;
                    end
                end
                S_CAP: begin
                    if (v_valid) begin
                        for (int l = 0; l < LANES; l++) begin
                            if (int'(idx) + l < N) raw[idx + 8'(l)] <= v_data[l];
                        end
                        if (int'(idx) + LANES >= N) begin
                            idx  <= 8'(N);
                            k    <= 8'd0;
                            st_q <= S_SHIFT;
                        end else begin
                            idx <= idx + 8'(LANES);
                        end
                    end
                end
                S_SHIFT: begin
                    z[k] <= shift_one(raw[k], shift_q, clamp_w);
                    if (clamp_w) saturations <= saturations + 32'd1;
                    if (int'(k) + 1 >= N) st_q <= S_GO;
                    else                  k    <= k + 8'd1;
                end
                S_GO: begin
                    row_start_q <= 1'b1;
                    st_q        <= S_RUN;
                end
                S_RUN: begin
                    if (row_done) begin
                        done_q <= 1'b1;
                        st_q   <= S_IDLE;
                    end
                end
                default: st_q <= S_IDLE;
            endcase
        end
    end

    assign busy      = busy_q;
    assign done      = done_q;
    assign row_start = row_start_q;

endmodule
