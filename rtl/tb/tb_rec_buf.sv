`timescale 1ns/1ps

// tb_rec_buf: a tensor's records in address order, each held 63 clocks, with the transport printed.
//
// The last attempt at this transport ended with every word present and none of them a word the memory holds, and two
// experiments came back identical to the bit - so one of them never ran and the numbers never said which. This bench
// PRINTS the transport: every address the block issues, every word the memory answers, and the position the block
// stores it at. A wrong word is then a wrong word at a named address, not a mismatch in a sum.
//
// THE MEMORY LATCHES THE ADDRESS WITH THE STROBE, as a block RAM does, and `rd_valid` is the strobe one clock on, so the
// word and its address travel together and cannot be paired wrongly by the model.

module tb_rec_buf
  import fpg4_pkg::*;
  ();

    localparam int NW = 32;
    localparam int AW = 32;
    localparam int NR = 40;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [63:0] mem[NR*NW];

    logic          start = 1'b0, done, busy, rd_en, rd_valid, rec_valid, take = 1'b0, dbg_wr, dbg_wptr;
    logic [31:0]   nrec = 32'(NR), nfetched, dbg_wcnt;
    logic [1:0]    dbg_count;
    logic [AW-1:0] base = 32'd0, stride = 32'(NW), rd_addr;
    logic [63:0]   rd_data;
    logic [NW*64-1:0] rec;

    logic rd_en_q;
    always_ff @(posedge clk) begin
        rd_en_q <= rd_en;
        if (rd_en) rd_data <= (rd_addr < 32'(NR*NW)) ? mem[rd_addr] : 64'hdead_beef_dead_beef;
        rd_valid <= rd_en_q;
    end

    rec_buf #(.NW(NW), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start), .nrec(nrec), .base(base), .stride(stride),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid),
        .rec(rec), .rec_valid(rec_valid), .take(take),
        .dbg_wr(dbg_wr), .dbg_wcnt(dbg_wcnt), .dbg_wptr(dbg_wptr), .dbg_count(dbg_count),
        .nfetched(nfetched), .busy(busy), .done(done));

    int checks = 0, fails = 0, printed = 0;

    // the transport, on screen: address out, word back, position stored
    always_ff @(posedge clk) begin
        if (rd_en) begin
            if (printed < 6) $display("NOTE issue  addr %0d  mem holds %h", rd_addr, mem[rd_addr]);
        end
        if (rd_valid) begin
            if (printed < 6) $display("NOTE answer word %h", rd_data);
        end
        if (dbg_wr) begin
            printed <= printed + 1;
            if (printed < 6) $display("NOTE store  position %0d", dbg_wcnt);
        end
    end

    initial begin
        for (int i = 0; i < NR * NW; i++) mem[i] = 64'(i) * 64'h9e3779b97f4a7c15 + 64'h0123456789abcdef;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        for (int k = 0; k < NR; k++) begin
            int c;
            c = 0;
            while (rec_valid !== 1'b1 && c < 400) begin @(negedge clk); c++; end
            checks++;
            if (rec_valid !== 1'b1) begin
                fails++;
                $display("FAIL: record %0d never arrived, occupancy %0d, fetched %0d", k, int'(dbg_count), nfetched);
                $finish;
            end
            for (int j = 0; j < NW; j++) begin
                checks++;
                if (rec[j*64 +: 64] !== mem[32'(k) * 32'(NW) + 32'(j)]) begin
                    fails++;
                    if (fails <= 8)
                        $display("FAIL: record %0d word %0d is %h, the memory holds %h", k, j, rec[j*64 +: 64],
                                 mem[32'(k) * 32'(NW) + 32'(j)]);
                end
            end
            repeat (63) @(negedge clk);
            take = 1'b1;
            @(negedge clk);
            take = 1'b0;
        end

        begin
            int c;
            c = 0;
            while (done !== 1'b1 && c < 400) begin @(negedge clk); c++; end
            checks++;
            if (done !== 1'b1) begin fails++; $display("FAIL: never finished, %0d of %0d fetched, occupancy %0d", nfetched, NR, int'(dbg_count)); end
        end
        checks++;
        if (nfetched !== 32'(NR)) begin fails++; $display("FAIL: %0d records fetched, the tensor has %0d", nfetched, NR); end

        if (fails == 0) $display(" PASS: rec_buf %0d records of %0d words, %0d checks, 0 failures, %0d fetched", NR, NW, checks, nfetched);
        else            $display("FAIL: rec_fetch %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
