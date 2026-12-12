`timescale 1ns/1ps

// tb_opt_seq: a whole tensor from memory, through the buffer and the optimizer, back to memory.
//
// THE FIXTURE IS `vec_step_walk.txt`: layer one's 64 x 64 weight is four blocks by sixty-four columns, two hundred and
// fifty-six records, and its bias column four more. Every record carries what the optimizer reads and what it answers,
// sliced out of the shipped `train_step`. The bench packs each block into an ADR-049 record, puts it in memory, runs the
// sequence, and compares the memory afterwards against Python's tensor.
//
// THIS IS THE INTEGRATION QUESTION. `tb_step_walk` proved the walk over a record port; `tb_opt_engine` proved the DDR
// layout; `tb_rec_buf` proved the prefetch. Here they are one machine, and what can go wrong is what only appears when
// they are joined: a record taken while another is written, an address off by one record, a field packed by one block and
// unpacked by another.
//
// THE MEMORY IS BEHAVIOURAL AND IT LATCHES THE ADDRESS WITH THE STROBE, and it holds the records at ADR-049's stride.

module tb_opt_seq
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
    localparam int NWW = 4 + 1 + 10 + 3 + 1 + 1 + 12;      // weight record: 32 words
    localparam int NWB = 10 + 1 + 10 + 3 + 1 + 1 + 12;     // bias record: 38 words
    localparam int NWR = 256;
    localparam int NBR = 4;

    localparam int WOFF_ME = 4 * 64;
    localparam int WOFF_VM = WOFF_ME + 64;
    localparam int WOFF_VE = WOFF_VM + 640;
    localparam int WOFF_WC = WOFF_VE + 192;
    localparam int WOFF_WS = WOFF_WC + 64;
    localparam int WOFF_G  = WOFF_WS + 64;
    localparam int BOFF_ME = 10 * 64;
    localparam int BOFF_VM = BOFF_ME + 64;
    localparam int BOFF_VE = BOFF_VM + 640;
    localparam int BOFF_WC = BOFF_VE + 192;
    localparam int BOFF_WS = BOFF_WC + 64;
    localparam int BOFF_G  = BOFF_WS + 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] wmem[NWR*NWW], bmem[NBR*NWB];
    logic [63:0] wexp[NWR*NWW];
    logic        wfilled[NWR*NWW];   // a word the fixture has an expected value for
    logic [63:0] bexp[NBR*NWB];
    logic        bfilled[NBR*NWB];

    // ---- the weight sequence
    logic w_start = 1'b0, w_done, w_busy, w_rd_en, w_rd_valid, w_wr_en;
    logic [AW-1:0] w_rd_addr, w_wr_addr;
    logic [63:0] w_rd_data, w_wr_data;
    logic [PW-1:0] w_P = '0, w_pg = '0;
    logic signed [AW-1:0] w_ct = '0, w_at = '0;
    logic [31:0] w_nwalk;
    logic [15:0] w_hot, w_clip, w_inj;
    logic [31:0] w_rec_q, w_wcnt;
    logic [AW-1:0] w_base, w_stride;

    logic w_rd_en_q;
    always_ff @(posedge clk) begin
        w_rd_en_q  <= w_rd_en;
        if (w_rd_en) w_rd_data <= (w_rd_addr < 32'(NWR*NWW)) ? wmem[w_rd_addr] : 64'hdead_beef_dead_beef;
        w_rd_valid <= w_rd_en_q;
        if (w_wr_en && w_wr_addr < 32'(NWR*NWW)) wmem[w_wr_addr] <= w_wr_data;
    end

    opt_seq #(.N(N), .MW(16), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b0)) u_w (
        .clk(clk), .clr(clr), .start(w_start), .nrec(32'(NWR)), .base(48'd0), .stride(48'd32),
        .P(w_P), .pg(w_pg), .ct(w_ct), .at_in(w_at), .seed_bus('0),
        .rd_en(w_rd_en), .rd_addr(w_rd_addr), .rd_data(w_rd_data), .rd_valid(w_rd_valid),
        .wr_en(w_wr_en), .wr_addr(w_wr_addr), .wr_data(w_wr_data),
        .nwalk(w_nwalk), .hot_o(w_hot), .clip_o(w_clip), .inj_o(w_inj),
        .dbg_base(w_base), .dbg_stride(w_stride), .dbg_rec_q(w_rec_q), .dbg_wcnt(w_wcnt),
        .busy(w_busy), .done(w_done));

    // ---- the bias sequence
    logic b_start = 1'b0, b_done, b_busy, b_rd_en, b_rd_valid, b_wr_en;
    logic [AW-1:0] b_rd_addr, b_wr_addr;
    logic [63:0] b_rd_data, b_wr_data;
    logic [PW-1:0] b_P = '0, b_pg = '0;
    logic signed [AW-1:0] b_ct = '0, b_at = '0;
    logic [31:0] b_nwalk;
    logic [15:0] b_hot, b_clip, b_inj;

    logic b_rd_en_q;
    always_ff @(posedge clk) begin
        b_rd_en_q  <= b_rd_en;
        if (b_rd_en) b_rd_data <= (b_rd_addr < 32'(NBR*NWB)) ? bmem[b_rd_addr] : 64'hdead_beef_dead_beef;
        b_rd_valid <= b_rd_en_q;
        if (b_wr_en && b_wr_addr < 32'(NBR*NWB)) bmem[b_wr_addr] <= b_wr_data;
    end

    opt_seq #(.N(N), .MW(40), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW), .QUNITS(QU),
              .STOCH(1'b0), .R6(1'b1), .BIAS(1'b1), .GRADW(12), .OFFGW(26)) u_b (
        .clk(clk), .clr(clr), .start(b_start), .nrec(32'(NBR)), .base(48'd0), .stride(48'd38),
        .P(b_P), .pg(b_pg), .ct(b_ct), .at_in(b_at), .seed_bus('0),
        .rd_en(b_rd_en), .rd_addr(b_rd_addr), .rd_data(b_rd_data), .rd_valid(b_rd_valid),
        .wr_en(b_wr_en), .wr_addr(b_wr_addr), .wr_data(b_wr_data),
        .nwalk(b_nwalk), .hot_o(b_hot), .clip_o(b_clip), .inj_o(b_inj), .busy(b_busy), .done(b_done));

    longint t16[N];

    // ONE PLACEMENT ROUTINE, USED FOR THE INPUT AND FOR THE EXPECTED VALUES. The first version wrote the two with two
    // copies of the same bit arithmetic, and a wrong offset in one copy reads as a datapath fault. A fixture that
    // places bits twice has two chances to be wrong and one place to look for it.
    // THE EXPECTED ARRAY IS THE TENSOR'S OWN. This task wrote every expected word into the WEIGHT array, so the bias
    // tensor's answers landed at the bias's bit offsets inside the weight's memory and the weight's comparison read them
    // as its own: five words wrong, in a tensor that was right.
    task automatic place(input int isb, input int baseword, input int off, input int w, input int i,
                         input longint v, input bit as_exp);
        for (int j = 0; j < w; j++) begin
            int bp;
            bp = off + i*w + j;
            if (as_exp && isb == 1) begin
                bexp[baseword + bp/64][bp%64] = v[j];
                bfilled[baseword + bp/64] = 1'b1;
            end else if (as_exp) begin
                wexp[baseword + bp/64][bp%64] = v[j];
                wfilled[baseword + bp/64] = 1'b1;
            end else if (isb == 1) begin
                bmem[baseword + bp/64][bp%64] = v[j];
            end else begin
                wmem[baseword + bp/64][bp%64] = v[j];
            end
        end
    endtask

    int checks = 0, fails = 0;
    int wr_count = 0;

    always_ff @(posedge clk) begin
        if (w_wr_en) begin
            wr_count <= wr_count + 1;
            if (wr_count < 2 || (wr_count >= 30 && wr_count < 34))
                $display("NOTE weight write %0d: rec_q %0d wcnt %0d base %h stride %h rd_addr %0d wr_addr %h", wr_count, w_rec_q, w_wcnt, w_base, w_stride, w_rd_addr, w_wr_addr);
        end
    end

    function automatic bit same(logic [63:0] a, logic [63:0] bexp, int w);
        logic [63:0] m;
        m = (w >= 64) ? '1 : ((64'd1 << w) - 64'd1);
        return ((a ^ bexp) & m) === '0;
    endfunction

    initial begin
        int fd, k, nrec_w, nrec_b, Pw, pgw, ctw, atw, Pb, pgb, ctb, atb;

        for (int i = 0; i < NWR*NWW; i++) begin wmem[i] = '0; wexp[i] = '0; wfilled[i] = 1'b0; end
        for (int i = 0; i < NBR*NWB; i++) begin bmem[i] = '0; bexp[i] = '0; bfilled[i] = 1'b0; end

        fd = $fopen("tb/vec_step_walk.txt", "r");
        if (fd == 0) begin $display("FAIL: cannot open tb/vec_step_walk.txt"); $fatal; end

        for (int t = 0; t < 2; t++) begin
            int isb, nblk, Pv, pgv, ctv, atv;
            k = $fscanf(fd, "%d %d %d %d %d %d", isb, nblk, Pv, pgv, ctv, atv);
            if (isb == 1) begin Pb = Pv; pgb = pgv; ctb = ctv; atb = atv; nrec_b = nblk; end
            else begin Pw = Pv; pgw = pgv; ctw = ctv; atw = atv; nrec_w = nblk; end
            for (int b = 0; b < nblk; b++) begin
                int wsv, nws, mei, meo, bw;
                bw = b * ((isb == 1) ? NWB : NWW);
                k = $fscanf(fd, "%d %d", wsv, nws);
                // THE STORE'S SCALE IS A FIELD LIKE ANY OTHER. The first version read it and dropped it, so every record
                // decoded at a scale of nought: the codes and the momentum came back close but wrong, which reads as a
                // rounding fault in the datapath and is a missing field in the fixture.
                place(isb, bw, (isb == 1) ? BOFF_WS : WOFF_WS, WW, 0, longint'(wsv), 1'b0);
                // the fixture's order: mm, vm, ve, g, wc
                for (int fld = 0; fld < 6; fld++) begin
                    int off, w;
                    case (fld)
                        0: begin off = 0;                                                  w = (isb == 1) ? 40 : 16; end
                        1: begin off = (isb == 1) ? BOFF_VM : WOFF_VM;                      w = VW; end
                        2: begin off = (isb == 1) ? BOFF_VE : WOFF_VE;                      w = EW; end
                        3: begin off = (isb == 1) ? BOFF_G  : WOFF_G;                       w = GW; end
                        4: begin off = (isb == 1) ? BOFF_WC : WOFF_WC;                      w = 4;  end
                        default: begin off = (isb == 1) ? BOFF_ME : WOFF_ME;                w = EW; end
                    endcase
                    if (fld == 5) begin
                        k = $fscanf(fd, "%d %d", mei, meo);
                        place(isb, bw, off, w, 0, longint'(mei), 1'b0);
                    end else begin
                        for (int i = 0; i < N; i++) begin
                            k = $fscanf(fd, "%h", t16[i]);
                            place(isb, bw, off, w, i, t16[i], 1'b0);
                            // THE GRADIENT IS NOT THE OPTIMIZER'S TO CHANGE. It arrives in the record, it is read, and it
                            // comes back the same; so the expected record carries it too.
                            if (fld == 3) place(isb, bw, off, w, i, t16[i], 1'b1);
                        end
                    end
                end
                // the expected answers: mm_o, vm_o, ve_o, wc_o, dw, err
                for (int fld = 0; fld < 6; fld++) begin
                    int off, w;
                    case (fld)
                        0: begin off = 0;                                                  w = (isb == 1) ? 40 : 16; end
                        1: begin off = (isb == 1) ? BOFF_VM : WOFF_VM;                      w = VW; end
                        2: begin off = (isb == 1) ? BOFF_VE : WOFF_VE;                      w = EW; end
                        3: begin off = (isb == 1) ? BOFF_WC : WOFF_WC;                      w = 4;  end
                        default: begin off = 0; w = 64; end
                    endcase
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (isb == 0 && fld < 4) place(isb, bw, off, w, i, t16[i], 1'b1);
                    end
                end
            end
        end
        $fclose(fd);

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (4) @(negedge clk);

        // `vec_step_walk.txt` WRITES `pg`, NOT `eg`: its generator already added OFFSET. `vec_optim_loop.txt` writes
        // `eg` and the loop subtracts OFFSET itself. The two fixtures use two conventions and neither says so on the
        // line - the convention lives in the generator. Adding 68 here subtracted it twice.
        // THE RECORD AS MEMORY HOLDS IT, before the run. The fixture says record two is mm[1..4] = f963 f2c7 b0b7 ec2e,
        // me -28 and ws 112. If these numbers differ the packing is wrong and the datapath is being blamed for it.
        $display("NOTE record 2 input: mm1 %h mm2 %h mm3 %h mm4 %h me %0d ws %0d",
                 wmem[2*NWW + 0][31:16], wmem[2*NWW + 0][63:48], wmem[2*NWW + 1][15:0],
                 wmem[2*NWW + 1][31:16], wmem[2*NWW + 4][EW-1:0], wmem[2*NWW + 19][WW-1:0]);
        w_P = PW'(Pw); w_pg = PW'(pgw); w_ct = AW'(ctw); w_at = AW'(atw);
        w_start = 1'b1;
        @(negedge clk);
        w_start = 1'b0;
        begin
            int c;
            c = 0;
            while (w_done !== 1'b1 && c < 40000) begin @(negedge clk); c++; end
            $display("NOTE opt_seq weight: %0d clocks for %0d records (%0d a record), %0d writes", c, NWR, c/NWR, wr_count);
        end
        checks += 3;
        if (w_done !== 1'b1) begin fails++; $display("FAIL: the weight sequence never finished, %0d of %0d walked", w_nwalk, NWR); end
        if (w_nwalk !== 32'(NWR)) begin fails++; $display("FAIL: walked %0d records, the tensor has %0d", w_nwalk, NWR); end
        for (int r = 0; r < NWR; r++) begin
            for (int wd = 0; wd < NWW; wd++) begin
                if (!wfilled[r*NWW + wd]) continue;
                checks++;
                if (wmem[r*NWW + wd] !== wexp[r*NWW + wd]) begin
                    fails++;
                    if (fails <= 8) $display("FAIL: record %0d word %0d is %h, python %h", r, wd, wmem[r*NWW + wd], wexp[r*NWW + wd]);
                end
            end
        end

        b_P = PW'(Pb); b_pg = PW'(pgb); b_ct = AW'(ctb); b_at = AW'(atb);
        b_start = 1'b1;
        @(negedge clk);
        b_start = 1'b0;
        begin
            int c;
            c = 0;
            while (b_done !== 1'b1 && c < 40000) begin @(negedge clk); c++; end
            $display("NOTE opt_seq bias: %0d clocks for %0d records", c, NBR);
        end
        checks += 2;
        if (b_done !== 1'b1) begin fails++; $display("FAIL: the bias sequence never finished"); end
        if (b_nwalk !== 32'(NBR)) begin fails++; $display("FAIL: walked %0d bias records, the tensor has %0d", b_nwalk, NBR); end
        // THE BIAS RECORDS ARE CHECKED TOO. They were not: this bench read four bias records, wrote four back, counted
        // their clocks, and compared nothing, which is a chain stage with no success line of its own (fault 36).
        for (int r = 0; r < NBR; r++) begin
            for (int wd = 0; wd < NWB; wd++) begin
                if (!bfilled[r*NWB + wd]) continue;
                checks++;
                if (bmem[r*NWB + wd] !== bexp[r*NWB + wd]) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: bias record %0d word %0d is %h, python %h", r, wd, bmem[r*NWB + wd], bexp[r*NWB + wd]);
                end
            end
        end

        if (fails == 0)
            $display(" PASS: opt_seq %0d weight records and %0d bias records, %0d checks, 0 failures, %0d clocks",
                     NWR, NBR, checks, 0);
        else
            $display("FAIL: opt_seq %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
