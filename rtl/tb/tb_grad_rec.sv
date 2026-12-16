`timescale 1ns/1ps

// tb_grad_rec: the gradient half's last act, checked for every record of a step.
//
// The fixture is the same file the optimizer's bench reads. This bench takes each record's gradient — the sixteen
// forty-eight-bit values `dgemm` answers for one block — and puts them through `grad_rec`, four lanes over four clocks,
// then reads the twelve words back out of memory at ADR-049's `g` offset.
//
// WHAT IT PROVES AND WHAT IT DOES NOT. It proves the writer: sixteen values of forty-eight bits into twelve words of
// sixty-four, at the right address, for 3,449 records of six tensors of two layouts, with the word count separated from
// the record stride. It does not prove the reduction that produced the values; `tb_dgemm` does that, and the two meet at
// this block's input port.
//
// THE FIXTURE'S RECORD IS READ IN FULL AND ONLY THE GRADIENT IS KEPT. A reader that skipped the fields it does not want
// would read the file at the wrong place; the fields are consumed, seven of them, and discarded by name.

module tb_grad_rec
  import fpg4_pkg::*;
  ();

    localparam int N   = 16;
    localparam int GW  = 48;
    localparam int AW  = 32;
    localparam int NWW = 32;
    localparam int NWB = 38;
    localparam int MAXR = 3136;

    localparam int WOFFGW = 20;      // the gradient's first word, weight layout
    localparam int BOFFGW = 26;      // and the bias layout

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] mem[MAXR*NWB];
    logic [N*GW-1:0] g_exp[MAXR];

    logic start = 1'b0, vld = 1'b0;
    logic [AW-1:0] base = '0, stride = '0;
    logic [15:0] nrec = '0, goff = '0;
    logic [4*GW-1:0] lane_g = '0;
    logic wr_en, ready, busy, done;
    logic [AW-1:0] wr_addr;
    logic [63:0] wr_data;
    logic [15:0] dbg_rec;
    logic [3:0] dbg_beat;

    int wr_count = 0;
    always_ff @(posedge clk) if (wr_en) begin mem[wr_addr] <= wr_data; wr_count <= wr_count + 1; end

    grad_rec #(.N(N), .GW(GW), .AW(AW), .LANES(4)) u_w (
        .clk(clk), .clr(clr), .start(start), .stall(1'b0), .base(base), .stride(stride), .nrec(nrec), .goff(goff),
        .vld(vld), .lane_g(lane_g), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .dbg_rec(dbg_rec), .dbg_beat(dbg_beat), .ready(ready), .busy(busy), .done(done));

    longint t16[N];
    int checks = 0, fails = 0;

    initial begin
        int fd, k, nrec_t, isb, Pv, pgv, ctv, atv, nrecs, tensors;
        int offg, stride_t, nwords;
        string fname;

        fname = "tb/vec_ts_128.txt";
        fd = $fopen(fname, "r");
        if (fd == 0) begin $display("FAIL: cannot open %s", fname); $fatal; end

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        tensors = 0;
        nrecs = 0;
        while (!$feof(fd)) begin
            k = $fscanf(fd, "%d %d %d %d %d %d", isb, nrec_t, Pv, pgv, ctv, atv);
            if (k != 6 || nrec_t == 0) break;
            tensors++;
            offg     = (isb == 1) ? BOFFGW : WOFFGW;
            stride_t = (isb == 1) ? NWB : NWW;
            nwords   = 12;

            for (int i = 0; i < MAXR*NWB; i++) mem[i] = '0;
            for (int r = 0; r < nrec_t; r++) begin
                int wsv, nws, mei, meo;
                k = $fscanf(fd, "%d %d", wsv, nws);
                // mm, vm, ve, g, wc: the gradient is the fourth
                for (int fld = 0; fld < 5; fld++) begin
                    for (int i = 0; i < N; i++) begin
                        k = $fscanf(fd, "%h", t16[i]);
                        if (fld == 3) g_exp[r][i*GW +: GW] = t16[i][GW-1:0];
                    end
                end
                k = $fscanf(fd, "%d %d", mei, meo);
                // the expected block: mm_o, vm_o, ve_o, wc_o, then dw and err, all consumed and discarded
                for (int fld = 0; fld < 4; fld++)
                    for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);
                for (int i = 0; i < N; i++) k = $fscanf(fd, "%h", t16[i]);
            end

            // ---- write it through grad_rec
            base   = '0;
            stride = AW'(stride_t);
            nrec   = 16'(nrec_t);
            goff   = 16'(offg);
            start  = 1'b1;
            @(negedge clk);
            start = 1'b0;
            for (int r = 0; r < nrec_t; r++) begin
                for (int b = 0; b < 4; b++) begin
                    // A BEAT IS PRESENTED WHEN THE BLOCK IS AT A BEAT, not before: the twelve words of the previous
                    // record are written in between and a beat offered then is dropped in silence.
                    while (ready !== 1'b1) @(negedge clk);
                    lane_g = g_exp[r][b*4*GW +: 4*GW];
                    vld    = 1'b1;
                    checks++;
                    if (dbg_rec !== 16'(r)) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: tensor %0d record %0d beat %0d: the block is %0d", tensors, r, b, dbg_rec);
                    end
                    if (dbg_beat !== 4'(b)) begin
                        fails++;
                        if (fails <= 8) $display("FAIL: tensor %0d record %0d: beat %0d, the block says %0d", tensors, r, b, dbg_beat);
                    end
                    @(negedge clk);
                end
                vld = 1'b0;
            end
            vld = 1'b0;
            begin
                int c;
                c = 0;
                while (done !== 1'b1 && c < 200000) begin @(negedge clk); c++; end
                $display("NOTE grad_rec tensor %0d: %0d records, %0d clocks", tensors, nrec_t, c);
            end
            checks += 2;
            if (done !== 1'b1) begin fails++; $display("FAIL: tensor %0d never finished", tensors); end
            $display("NOTE grad_rec tensor %0d: %0d writes for %0d records (12 each is %0d)",
                     tensors, wr_count, nrec_t, 12*nrec_t);
            wr_count = 0;
            // WHAT THE MEMORY HOLDS WHERE THE FIRST MISMATCH IS, printed once: the transport, not the verdict (fault 159)
            $display("NOTE tensor %0d record 385: mem %h %h | python %h %h",
                     tensors, mem[385*stride_t + offg], mem[385*stride_t + offg + 1],
                     g_exp[385][0 +: 64], g_exp[385][64 +: 64]);

            // ---- twelve words a record, at the layout's offset
            for (int r = 0; r < nrec_t; r++) begin
                for (int wd = 0; wd < nwords; wd++) begin
                    checks++;
                    if (mem[r*stride_t + offg + wd] !== g_exp[r][wd*64 +: 64]) begin
                        fails++;
                        if (fails <= 10)
                            $display("FAIL: tensor %0d record %0d word %0d of the gradient: %h, python %h",
                                     tensors, r, wd, mem[r*stride_t + offg + wd], g_exp[r][wd*64 +: 64]);
                    end
                end
            end
            nrecs += nrec_t;
            @(negedge clk);
        end
        $fclose(fd);

        checks += 2;
        if (tensors != 6) begin fails++; $display("FAIL: %0d tensors, the step has 6", tensors); end
        if (nrecs != 3449) begin fails++; $display("FAIL: %0d records, the step has 3449", nrecs); end

        if (fails == 0)
            $display(" PASS: grad_rec %0d tensors, %0d records, %0d checks, 0 failures", tensors, nrecs, checks);
        else
            $display("FAIL: grad_rec %0d tensors, %0d records, %0d checks, %0d failures", tensors, nrecs, checks, fails);
        $finish;
    end

endmodule
