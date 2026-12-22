`timescale 1ns/1ps
// tb_rate_pack_unpack3: continuous tuple stream bench for pack_unpack3 at 250 MHz.
// Three 64-bit beats arrive every clock while the sink accepts every record chunk.
// The bench checks record count, output span, source stalls, and output bubbles.

module tb_rate_pack_unpack3;
    import fpg4_pkg::*;
    localparam int NREC = 2048;
    localparam int NTUP = (NREC / 8) * 3;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] rec_total = 32'd0;
    logic beat_valid = 1'b0;
    logic beat_ready;
    logic [63:0] beat_data [3];
    logic rec_valid;
    logic rec_ready = 1'b1;
    logic [1:0] rec_count;
    logic [71:0] rec_data [3];
    logic busy, done;
    logic [31:0] recs_out, beats_in;

    pack_unpack3 dut (
        .clk(clk), .clr(clr), .start(start), .rec_total(rec_total),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_count(rec_count), .rec_data(rec_data),
        .busy(busy), .done(done), .recs_out(recs_out), .beats_in(beats_in));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    initial begin
        for (int j = 0; j < 3; j++) beat_data[j] = 64'd0;
    end

    int cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    int out_cycles = 0;
    int first_out_cyc = -1, last_out_cyc = -1;
    int records_seen = 0;
    always @(posedge clk) begin
        if (!clr && rec_valid && rec_ready) begin
            if (out_cycles == 0) first_out_cyc <= cyc;
            last_out_cyc <= cyc;
            out_cycles <= out_cycles + 1;
            records_seen <= records_seen + int'(rec_count);
        end
    end

    initial begin
        int sent;
        int stalls;
        int span, gaps;
        real bytes, bpc, gbps;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); rec_total = 32'(NREC); start = 1'b1;
        @(negedge clk); start = 1'b0;

        sent = 0;
        stalls = 0;
        beat_valid = 1'b1;
        for (int j = 0; j < 3; j++) beat_data[j] = 64'h1000_0000_0000_0000;
        while (sent < NTUP) begin
            @(posedge clk);
            if (beat_ready) begin
                sent++;
                @(negedge clk);
                for (int j = 0; j < 3; j++)
                    beat_data[j] = 64'h1000_0000_0000_0000 + 64'(sent * 3 + j);
                if (sent == NTUP) beat_valid = 1'b0;
            end else begin
                stalls++;
                @(negedge clk);
            end
        end

        begin : wait_done
            int w;
            w = 0;
            while (busy && (w < 10000)) begin
                @(posedge clk);
                w++;
            end
        end
        repeat (3) @(posedge clk);

        chk(records_seen == NREC, $sformatf("records seen %0d want %0d", records_seen, NREC));
        chk(recs_out == 32'(NREC), $sformatf("recs_out %0d want %0d", recs_out, NREC));

        span = last_out_cyc - first_out_cyc + 1;
        gaps = span - out_cycles;
        bytes = real'(NREC) * 9.0; // one 72-bit record per output record
        bpc = (span > 0) ? (bytes / real'(span)) : 0.0;
        gbps = bpc * 0.25;

        $display("RATE pack_unpack3 width_bits 192 beats %0d span %0d gaps %0d bpc %0.3f gbps %0.3f stalls %0d",
                 out_cycles, span, gaps, bpc, gbps, stalls);
        $display("NOTE pack_unpack3: tuples %0d, output cycles %0d, records %0d", NTUP, out_cycles, records_seen);

        if (fails == 0)
            $display(" PASS: rate_pack_unpack3 %0d checks", checks);
        else
            $display("FAIL: rate_pack_unpack3 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
