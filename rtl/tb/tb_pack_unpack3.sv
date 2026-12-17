`timescale 1ns/1ps
// tb_pack_unpack3: 3 beat tuples per clock -> up to 3 records per clock; verifies all records and backpressure.
module tb_pack_unpack3;
    import fpg4_pkg::*;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] rec_total = 32'd0;
    logic beat_valid = 1'b0, beat_ready;
    logic [63:0] beat_data[3];
    logic rec_valid, rec_ready = 1'b1;
    logic [1:0] rec_count;
    logic [71:0] rec_data[3];
    logic busy, done;
    logic [31:0] recs_out, beats_in;

    pack_unpack3 dut (
        .clk(clk), .clr(clr), .start(start), .rec_total(rec_total),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_count(rec_count), .rec_data(rec_data),
        .busy(busy), .done(done), .recs_out(recs_out), .beats_in(beats_in));

    int fails = 0, checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin fails++; if (fails < 12) $display("FAIL: %s", msg); end
    endtask

    logic [71:0] want[0:63];
    int got = 0;
    always @(posedge clk) begin
        if (rec_valid && rec_ready) begin
            int g0;
            g0 = got;
            for (int j = 0; j < 3; j++) begin
                if (j < int'(rec_count)) begin
                    if (g0 < 64) begin
                        checks++;
                        if (rec_data[j] !== want[g0]) begin
                            fails++; $display("FAIL: rec %0d got %018h want %018h", g0, rec_data[j], want[g0]);
                        end
                    end
                    g0 = g0 + 1;
                end
            end
            got <= g0;
        end
    end

    task automatic send_tuple(input logic [63:0] d0, input logic [63:0] d1, input logic [63:0] d2);
        begin
            beat_valid = 1'b1; beat_data[0] = d0; beat_data[1] = d1; beat_data[2] = d2;
            @(posedge clk);
            while (!beat_ready) @(posedge clk);
            @(negedge clk);
            beat_valid = 1'b0;
        end
    endtask

    task automatic run_case(input int total);
        int grp;
        begin
            got = 0;
            for (int i = 0; i < total; i++)
                want[i] = {8'(8'h30 + i[7:0]), 64'h1000_0000_0000_0000 + 64'(i)};
            @(negedge clk); rec_total = 32'(total); start = 1'b1;
            @(negedge clk); start = 1'b0;
            for (int g = 0; g < total / 8; g++) begin
                // group g: payloads 0..7 in global record order, scale bytes
                logic [63:0] pay[8], scw;
                for (int j = 0; j < 8; j++) pay[j] = 64'h1000_0000_0000_0000 + 64'(g * 8 + j);
                scw = 64'd0;
                for (int j = 0; j < 8; j++) scw[8*j +: 8] = 8'(8'h30 + g * 8 + j);
                send_tuple(pay[0], pay[3], pay[6]);
                send_tuple(pay[1], pay[4], pay[7]);
                send_tuple(pay[2], pay[5], scw);
            end
            repeat (30) @(posedge clk);
            chk(got == total, $sformatf("got %0d of %0d", got, total));
            chk(recs_out == 32'(total), $sformatf("recs_out %0d", recs_out));
            chk(beats_in == 32'(total / 8 * 9), $sformatf("beats_in %0d", beats_in));
            while (busy) @(posedge clk);
        end
    endtask

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        run_case(16);
        run_case(32);
        // backpressure: hold rec_ready low for 20 clocks
        got = 0;
        for (int i = 0; i < 16; i++) want[i] = {8'(8'h50 + i[7:0]), 64'h2000_0000_0000_0000 + 64'(i)};
        @(negedge clk); rec_total = 32'd16; start = 1'b1; rec_ready = 1'b0;
        @(negedge clk); start = 1'b0;
        for (int g = 0; g < 2; g++) begin
            logic [63:0] pay[8], scw;
            for (int j = 0; j < 8; j++) pay[j] = 64'h2000_0000_0000_0000 + 64'(g * 8 + j);
            scw = 64'd0;
            for (int j = 0; j < 8; j++) scw[8*j +: 8] = 8'(8'h50 + g * 8 + j);
            send_tuple(pay[0], pay[3], pay[6]);
            send_tuple(pay[1], pay[4], pay[7]);
            send_tuple(pay[2], pay[5], scw);
        end
        repeat (5) @(posedge clk);
        @(negedge clk);
        chk(beat_ready === 1'b0, "beat_ready drops with both slots full");
        rec_ready = 1'b1;
        repeat (40) @(posedge clk);
        chk(got == 16, $sformatf("backpressure got %0d", got));
        if (fails == 0) $display(" PASS: pack_unpack3 %0d checks", checks);
        else $display("FAIL: pack_unpack3 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
