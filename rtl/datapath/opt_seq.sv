`timescale 1ns/1ps

// opt_seq: one tensor of records from memory, through the optimizer, back to memory.
//
// This is where the three pieces meet. `rec_buf` brings the record and prefetches the next one. `opt_engine` runs the
// optimizer on it. A write sequencer puts the moved record back at the same address and releases `rec_buf` for the one
// that is already loaded, which is the whole reason for the prefetch: the walk never waits for memory.
//
// THE WRITE IS THE SAME LAYOUT AS THE READ, because it is the same record. Thirty-two words at `base + k*stride`, in
// order, from `rec_o`'s own low word upwards.
//
// ONE RECORD AT A TIME AND NO OVERLAP OF WRITE WITH COMPUTE. A write of thirty-two words is thirty-two clocks against the
// optimizer's sixty-three, so overlapping them would save a third of the pass. It is not done here because the write port
// is one port and the first version of a block that shares one with two machines is the version that drops a word. The
// ADR-049 schedule needs it; this block does not do it yet, and says so instead of looking faster than it is.

module opt_seq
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
    parameter int unsigned GRADW = 12,      // words of the gradient field, written by the gradient half and not by us
    parameter int unsigned OFFGW = 20,      // which word the gradient field starts at, in this layout
    parameter int unsigned QUNITS = 2,
    parameter bit          STOCH = 1'b0,
    parameter bit          R6    = 1'b1,
    parameter bit          BIAS  = 1'b0,
    parameter int unsigned NWORDS = ((N*MW + 63)/64) + 1 + ((N*VW + 63)/64) + ((N*EW + 63)/64) + 1 + 1 + ((N*GW + 63)/64)
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [31:0]          nrec,
    input  logic [AW-1:0]        base,
    input  logic [AW-1:0]        stride,
    input  logic [PW-1:0]        P,
    input  logic [PW-1:0]        pg,
    input  logic signed [AW-1:0] ct,
    input  logic signed [AW-1:0] at_in,
    input  logic [63:0]          seed_bus,

    output logic                 rd_en,
    output logic [AW-1:0]        rd_addr,
    input  logic [63:0]          rd_data,
    input  logic                 rd_valid,

    output logic                 wr_en,
    output logic [AW-1:0]        wr_addr,
    output logic [63:0]          wr_data,

    output logic [31:0]          nwalk,
    output logic [15:0]          hot_o,
    output logic [15:0]          clip_o,
    output logic [15:0]          inj_o,
    output logic [AW-1:0]        dbg_base,
    output logic [AW-1:0]        dbg_stride,
    output logic [31:0]          dbg_rec_q,
    output logic [31:0]          dbg_wcnt,
    output logic                 busy,
    output logic                 done
  );

    logic [NWORDS*64-1:0] rec;
    logic                 rec_valid, take;
    logic [31:0]          nfetched;

    logic [NWORDS*64-1:0] rec_o;
    logic [N*64-1:0]      dw_o, err_o;
    logic [4:0]           hot_e, inj_e;
    logic [5:0]           clip_e;
    logic                 eclip_e, eng_start, eng_done, eng_busy;

    rec_buf #(.NW(NWORDS), .AW(AW)) u_buf (
        .clk(clk), .clr(clr), .start(start), .nrec(nrec), .base(base), .stride(stride),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid),
        .rec(rec), .rec_valid(rec_valid), .take(take),
        .dbg_wr(), .dbg_wcnt(), .dbg_wptr(), .dbg_count(),
        .nfetched(nfetched), .busy(), .done());

    opt_engine #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QUNITS),
                 .STOCH(STOCH), .R6(R6), .BIAS(BIAS)) u_eng (
        .clk(clk), .clr(clr), .start(eng_start), .P(P), .pg(pg), .ct(ct), .at_in(at_in), .seed_bus(seed_bus),
        .rec_i(rec), .rec_o(rec_o), .dw_o(dw_o), .err_o(err_o), .hot_o(hot_e), .inj_o(inj_e), .clip_o(clip_e),
        .enc_clip_o(eclip_e), .busy(eng_busy), .done(eng_done));

    typedef enum logic [2:0] {S_IDLE, S_ARM, S_RUN, S_WRITE, S_DONE} state_t;
    state_t st;

    logic [31:0] rec_q;      // the record being written back
    logic [31:0] idx_q;      // which record the buffer presented
    // EVERY VALUE A RUN ACTS ON IS LATCHED WHEN THE RUN STARTS (5.77)
    logic [AW-1:0] base_q, stride_q;
    // NO MULTIPLY IN THE WRITE ADDRESS: the record's write base steps by `stride` once per record.
    logic [AW-1:0] wbase_q;
    logic [31:0]   nrec_q;
    logic [31:0] wcnt;
    logic        w_done;

    always_ff @(posedge clk) begin
        if (clr) begin
            st        <= S_IDLE;
            eng_start <= 1'b0;
            take      <= 1'b0;
            wr_en     <= 1'b0;
            wr_addr   <= '0;
            wr_data   <= '0;
            rec_q     <= '0;
            idx_q     <= '0;
            base_q    <= '0;
            stride_q  <= '0;
            nrec_q    <= '0;
            wcnt      <= '0;
            nwalk     <= '0;
            hot_o     <= '0;
            clip_o    <= '0;
            inj_o     <= '0;
            done      <= 1'b0;
            wbase_q <= '0;
        end else begin
            eng_start <= 1'b0;
            take      <= 1'b0;
            wr_en     <= 1'b0;
            done      <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        rec_q   <= '0;
                        idx_q   <= '0;
                        wcnt    <= '0;
                        nwalk   <= '0;
                        base_q  <= base;
                        stride_q <= stride;
                        nrec_q  <= nrec;
                        wbase_q <= base;
                        st    <= S_ARM;
                    end
                end
                S_ARM: begin
                    if (rec_valid) begin
                        eng_start <= 1'b1;
                        rec_q     <= idx_q;
                        idx_q     <= idx_q + 32'd1;
                        st        <= S_RUN;
                    end
                end
                S_RUN: begin
                    if (eng_done) begin
                        hot_o  <= hot_o + 16'(hot_e);
                        clip_o <= clip_o + 16'(clip_e);
                        inj_o  <= inj_o + 16'(inj_e);
                        nwalk  <= nwalk + 32'd1;
                        take   <= 1'b1;
                        wcnt   <= '0;
                        st     <= S_WRITE;
                    end
                end
                S_WRITE: begin
                    wr_en   <= 1'b1;
                    // THE OPTIMIZER WRITES THE FIELDS IT OWNS AND NOTHING ELSE. `g` is the gradient, and the gradient is
                    // produced by the machine that reduced over the batch; the optimizer reads it and never holds it. A
                    // write-back that covers the whole record returns a record with the gradient zeroed, and a bench
                    // that never placed an expected gradient calls that a pass - which is how this was found.
                    wr_addr <= wbase_q + AW'(wcnt) + ((wcnt >= OFFGW) ? AW'(GRADW) : AW'(0));
                    wr_data <= rec_o[wcnt*64 +: 64];
                    if (wcnt + 32'd1 >= 32'(NWORDS - GRADW)) begin
                        wcnt   <= '0;
                        rec_q  <= rec_q + 32'd1;
                        wbase_q <= wbase_q + stride_q;
                        if (rec_q + 32'd1 >= nrec_q) st <= S_DONE;
                        else st <= S_ARM;
                    end else begin
                        wcnt <= wcnt + 32'd1;
                    end
                end
                S_DONE: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign dbg_base   = base_q;
    assign dbg_stride = stride_q;
    assign dbg_rec_q = rec_q;
    assign dbg_wcnt  = wcnt;
    assign busy = (st != S_IDLE);

endmodule
