`timescale 1ns/1ps

// tb_train_state: ONE TRAINING STEP'S WHOLE OPTIMIZER, all six tensors, memory to memory.
//
// The fixture is every record `train_step` touched in the last of two steps: three weight tensors and three bias columns,
// 3,449 records, each carrying what the optimizer reads and what it answers. The bench packs each record into the
// ADR-049 layout, runs the sequence, and compares the memory afterwards against Python's tensor.
//
// THE ADDRESS IS ZERO FOR EVERY TENSOR AND THAT IS ENOUGH. A tensor is run on its own, from address zero, so one pair of
// memories serves all six: what the bench proves is the sequence and the layout, and the base offset is the host's
// business (ADR-049 fixes it as `base + k*stride`).
//
// THE PLACEMENT IS BY FIELD, NOT BY BIT. A per-bit loop over 3,449 records would take minutes and prove nothing that a
// field copy does not; each field is built as one vector and then moved into the record a word at a time, which is the
// same arithmetic the hardware does and thirty times faster to simulate.

module tb_train_state
  import fpg4_pkg::*;
  ();

    localparam int N  = 16;
    localparam int VW = 40;
    localparam int EW = 11;
    localparam int GW = 48;
    localparam int PW = 7;
    localparam int WW = 8;
    localparam int AW = 48;
    localparam int QU = 2;
    localparam int NWW = 4 + 1 + 10 + 3 + 1 + 1 + 12;      // 32 words
    localparam int NWB = 10 + 1 + 10 + 3 + 1 + 1 + 12;     // 38 words
    localparam int MAXW = 3136;                            // the largest weight tensor
    localparam int MAXB = 4;
    localparam int NWORDS_MAX = MAXW * NWW;
    // ADR-049's offsets for both layouts. A field is placed with a CONSTANT width and a variable base, which is the only
    // form a part-select allows.
    localparam int WOFF_ME = 4*64,  WOFF_VM = WOFF_ME + 64, WOFF_VE = WOFF_VM + 640;
    localparam int WOFF_WC = WOFF_VE + 192, WOFF_WS = WOFF_WC + 64, WOFF_G = WOFF_WS + 64;
    localparam int BOFF_ME = 10*64, BOFF_VM = BOFF_ME + 64, BOFF_VE = BOFF_VM + 640;
    localparam int BOFF_WC = BOFF_VE + 192, BOFF_WS = BOFF_WC + 64, BOFF_G = BOFF_WS + 64;

    logic [63:0] wmem[NWORDS_MAX], wexp[NWORDS_MAX];
    logic        wfilled[NWORDS_MAX];
    logic [63:0] bmem[MAXB*NWB], bexp[MAXB*NWB];
    logic        bfilled[MAXB*NWB];

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ---- the weight sequence
    logic w_start = 1'b0, w_done, w_busy, w_rd_en, w_rd_valid, w_wr_en;
    logic [AW-1:0] w_rd_addr, w_wr_addr;
    logic [63:0] w_rd_data, w_wr_data;
    logic [PW-1:0] w_P = '0, w_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic [31:0] w_nrec, w_rec_q, w_wcnt;
    logic [15:0] w_hot, w_clip, w_inj;
    logic [AW-1:0] w_base, w_stride;

    logic w_rd_en_q;
    always_ff @(posedge clk) begin
        w_rd_en_q <= w_rd_en;
        if (w_rd_en) w_rd_data <= (w_rd_addr < 32'(NWORDS_MAX)) ? wmem[w_rd_addr] : 64'hdead_beef_dead_beef;
        w_rd_valid <= w_rd_en_q;
        if (w_wr_en && w_wr_addr < 32'(NWORDS_MAX)) wmem[w_wr_addr] <= w_wr_data;
    end

    opt_seq #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr), .start(w_start), .nrec(w_nrec), .base(48'd0), .stride(48'd32),
        .P(w_P), .pg(w_pg), .ct(w_ct), .at_in(w_at), .seed_bus('0),
        .rd_en(w_rd_en), .rd_addr(w_rd_addr), .rd_data(w_rd_data), .rd_valid(w_rd_valid),
        .wr_en(w_wr_en), .wr_addr(w_wr_addr), .wr_data(w_wr_data),
        .nwalk(), .hot_o(w_hot), .clip_o(w_clip), .inj_o(w_inj),
        .dbg_base(w_base), .dbg_stride(w_stride), .dbg_rec_q(w_rec_q), .dbg_wcnt(w_wcnt),
        .busy(w_busy), .done(w_done));

    // ---- the bias sequence
    logic b_start = 1'b0, b_done, b_busy, b_rd_en, b_rd_valid, b_wr_en;
    logic [AW-1:0] b_rd_addr, b_wr_addr;
    logic [63:0] b_rd_data, b_wr_data;
    logic [PW-1:0] b_P = '0, b_pg = '0;
    logic signed [AW-1:0] b_ct = '0, b_at = '0;
    logic [31:0] b_nrec, b_rec_q, b_wcnt;
    logic [15:0] b_hot, b_clip, b_inj;
    logic [AW-1:0] b_base, b_stride;

    logic b_rd_en_q;
    always_ff @(posedge clk) begin
        b_rd_en_q <= b_rd_en;
        if (b_rd_en) b_rd_data <= (b_rd_addr < 32'(MAXB*NWB)) ? bmem[b_rd_addr] : 64'hdead_beef_dead_beef;
        b_rd_valid <= b_rd_en_q;
        if (b_wr_en && b_wr_addr < 32'(MAXB*NWB)) bmem[b_wr_addr] <= b_wr_data;
    end

    opt_seq #(.N(N), .MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1), .GRADW(12), .OFFGW(26)) u_b (
        .clk(clk), .clr(clr), .start(b_start), .nrec(b_nrec), .base(48'd0), .stride(48'd38),
        .P(b_P), .pg(b_pg), .ct(b_ct), .at_in(b_at), .seed_bus('0),
        .rd_en(b_rd_en), .rd_addr(b_rd_addr), .rd_data(b_rd_data), .rd_valid(b_rd_valid),
        .wr_en(b_wr_en), .wr_addr(b_wr_addr), .wr_data(b_wr_data),
        .nwalk(), .hot_o(b_hot), .clip_o(b_clip), .inj_o(b_inj),
        .dbg_base(b_base), .dbg_stride(b_stride), .dbg_rec_q(b_rec_q), .dbg_wcnt(b_wcnt),
        .busy(b_busy), .done(b_done));

    longint t16[N];
    int checks = 0, fails = 0;
    int BSZ[4] = '{16, 32, 64, 128};

    // the record under construction, wide enough for the bias record
    logic [NWB*64-1:0] wtmp, btmp;
    logic [NWB*64-1:0] wexp_t, bexp_t;

    initial begin
        int fd, k, nrec, isb, Pv, pgv, ctv, atv, nlines;
        int tensors = 0, records = 0;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // FOUR BATCH SIZES. The record count is the tensor's shape and does not move with the batch; the gradient does.
        // So the same 3,449 records are run at B = 16, 32, 64 and 128, and every one of them has to match Python.
        for (int bi = 0; bi < 4; bi++) begin : batches
            int bsz, t0, r0;
            string fname;
            bsz = BSZ[bi];
            t0 = tensors;
            r0 = records;
            $sformat(fname, "tb/vec_ts_%0d.txt", bsz);
            fd = $fopen(fname, "r");
            if (fd == 0) begin $display("FAIL: cannot open %s", fname); fails++; end
            else begin

        // the file is a run of tensors; each is read, placed, run and compared before the next is read
        while (!$feof(fd)) begin
            int got;
            got = $fscanf(fd, "%d %d %d %d %d %d", isb, nrec, Pv, pgv, ctv, atv);
            if (got != 6 || nrec == 0) break;
            tensors++;

            for (int i = 0; i < NWORDS_MAX; i++) begin wmem[i] = '0; wexp[i] = '0; wfilled[i] = 1'b0; end
            for (int i = 0; i < MAXB*NWB;   i++) begin bmem[i] = '0; bexp[i] = '0; bfilled[i] = 1'b0; end

            for (int r = 0; r < nrec; r++) begin
                int wsv, nws, mei, meo, bw;
                bw = r * ((isb == 1) ? NWB : NWW);
                wtmp = '0;
                btmp = '0;
                wexp_t = '0;
                bexp_t = '0;
                k = $fscanf(fd, "%d %d", wsv, nws);
                // the input fields, in the fixture's order: mm, vm, ve, g, wc, then me and ws
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) btmp[i*40 +: 40] = t16[i][39:0];
                    else          wtmp[i*16 +: 16] = t16[i][15:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) btmp[BOFF_VM + i*VW +: VW] = t16[i][VW-1:0];
                    else          wtmp[WOFF_VM + i*VW +: VW] = t16[i][VW-1:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) btmp[BOFF_VE + i*EW +: EW] = t16[i][EW-1:0];
                    else          wtmp[WOFF_VE + i*EW +: EW] = t16[i][EW-1:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) btmp[BOFF_G + i*GW +: GW] = t16[i][GW-1:0];
                    else          wtmp[WOFF_G + i*GW +: GW] = t16[i][GW-1:0];
                    // THE GRADIENT COMES BACK UNCHANGED, so the expected record carries it: without this line the expected
                    // gradient is nought and a write-back that zeroed the field would read as a pass.
                    if (isb == 1) bexp_t[BOFF_G + i*GW +: GW] = t16[i][GW-1:0];
                    else          wexp_t[WOFF_G + i*GW +: GW] = t16[i][GW-1:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) btmp[BOFF_WC + i*4 +: 4] = t16[i][3:0];
                    else          wtmp[WOFF_WC + i*4 +: 4] = t16[i][3:0];
                end
                k = $fscanf(fd, "%d %d", mei, meo);
                if (isb == 1) btmp[BOFF_ME +: EW] = EW'(mei); else wtmp[WOFF_ME +: EW] = EW'(mei);
                if (isb == 1) btmp[BOFF_WS +: WW] = WW'(wsv); else wtmp[WOFF_WS +: WW] = WW'(wsv);

                // the expected answers, the same way
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) bexp_t[i*40 +: 40] = t16[i][39:0];
                    else          wexp_t[i*16 +: 16] = t16[i][15:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) bexp_t[BOFF_VM + i*VW +: VW] = t16[i][VW-1:0];
                    else          wexp_t[WOFF_VM + i*VW +: VW] = t16[i][VW-1:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) bexp_t[BOFF_VE + i*EW +: EW] = t16[i][EW-1:0];
                    else          wexp_t[WOFF_VE + i*EW +: EW] = t16[i][EW-1:0];
                end
                for (int i = 0; i < N; i++) begin
                    k = $fscanf(fd, "%h", t16[i]);
                    if (isb == 1) bexp_t[BOFF_WC + i*4 +: 4] = t16[i][3:0];
                    else          wexp_t[WOFF_WC + i*4 +: 4] = t16[i][3:0];
                end
                // THE STORE'S NEW SCALE IS AN ANSWER LIKE ANY OTHER, and the fixture carries it on the same line as the
                // old one. Everything else matched while this was missing: thirty-one words exact and one field nought.
                if (isb == 1) bexp_t[BOFF_WS +: WW] = WW'(nws);
                else          wexp_t[WOFF_WS +: WW] = WW'(nws);
                // AND THE NEW BLOCK EXPONENT. The fixture carries `me_i me_o` on one line; the first version placed the
                // input and dropped the answer, the same way it dropped the scale.
                if (isb == 1) bexp_t[BOFF_ME +: EW] = EW'(meo);
                else          wexp_t[WOFF_ME +: EW] = EW'(meo);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);   // dw
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);   // err

                if (isb == 1) begin
                    for (int wd = 0; wd < NWB; wd++) begin
                        bmem[bw + wd] = btmp[wd*64 +: 64];
                        bexp[bw + wd] = bexp_t[wd*64 +: 64];
                        bfilled[bw + wd] = 1'b1;
                    end
                end else begin
                    for (int wd = 0; wd < NWW; wd++) begin
                        wmem[bw + wd] = wtmp[wd*64 +: 64];
                        wexp[bw + wd] = wexp_t[wd*64 +: 64];
                        wfilled[bw + wd] = 1'b1;
                    end
                end
            end
            records += nrec;

            // ---- run it
            if (isb == 1) begin
                b_nrec = 32'(nrec);
                b_P = PW'(Pv); b_pg = PW'(pgv); b_ct = AW'(ctv); b_at = AW'(atv);
                b_start = 1'b1;
                @(negedge clk);
                b_start = 1'b0;
                begin
                    int c;
                    c = 0;
                    while (b_done !== 1'b1 && c < 200000) begin @(negedge clk); c++; end
                    $display("NOTE tensor %0d bias: %0d records, %0d clocks", tensors, nrec, c);
                end
                checks += 2;
                if (b_done !== 1'b1) begin fails++; $display("FAIL: tensor %0d bias never finished", tensors); end
                for (int i = 0; i < nrec*NWB; i++) begin
                    if (!bfilled[i]) continue;
                    checks++;
                    if (bmem[i] !== bexp[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: tensor %0d bias record %0d word %0d is %h, python %h", tensors, i/NWB, i%NWB, bmem[i], bexp[i]);
                    end
                end
            end else begin
                w_nrec = 32'(nrec);
                w_P = PW'(Pv); w_pg = PW'(pgv); w_ct = AW'(ctv); w_at = AW'(atv);
                w_start = 1'b1;
                @(negedge clk);
                w_start = 1'b0;
                begin
                    int c;
                    c = 0;
                    while (w_done !== 1'b1 && c < 2000000) begin @(negedge clk); c++; end
                    $display("NOTE tensor %0d weight: %0d records, %0d clocks", tensors, nrec, c);
                end
                checks += 2;
                if (w_done !== 1'b1) begin fails++; $display("FAIL: tensor %0d weight never finished", tensors); end
                for (int i = 0; i < nrec*NWW; i++) begin
                    if (!wfilled[i]) continue;
                    checks++;
                    if (wmem[i] !== wexp[i]) begin
                        fails++;
                        if (fails <= 10) $display("FAIL: tensor %0d weight record %0d word %0d is %h, python %h", tensors, i/NWW, i%NWW, wmem[i], wexp[i]);
                    end
                end
            end
            @(negedge clk);
        end
            $fclose(fd);
            checks += 2;
            if (tensors - t0 != 6) begin fails++; $display("FAIL: batch %0d has %0d tensors, the step has 6", bsz, tensors - t0); end
            if (records - r0 != 3449) begin fails++; $display("FAIL: batch %0d has %0d records, the step has 3449", bsz, records - r0); end
            $display("NOTE batch %0d: %0d tensors, %0d records, checked", bsz, tensors - t0, records - r0);
            end
        end

        if (fails == 0)
            $display(" PASS: train_state 4 batch sizes, %0d tensors, %0d records, %0d checks, 0 failures", tensors, records, checks);
        else
            $display("FAIL: train_state 4 batch sizes, %0d tensors, %0d records, %0d checks, %0d failures", tensors, records, checks, fails);
        $finish;
    end

endmodule
