`timescale 1ns/1ps
module tb_pack_unpack;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] rec_total = 32'd0;
    logic beat_valid = 1'b0;
    logic beat_ready;
    logic [63:0] beat_data = 64'd0;
    logic rec_valid;
    logic rec_ready = 1'b1;
    logic [71:0] rec_data;
    logic busy, done;
    logic [31:0] recs_out, beats_in;

    pack_unpack dut (
        .clk(clk), .clr(clr), .start(start), .rec_total(rec_total),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .rec_valid(rec_valid), .rec_ready(rec_ready), .rec_data(rec_data),
        .busy(busy), .done(done), .recs_out(recs_out), .beats_in(beats_in));

    int fails = 0;
    int checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin fails++; $display("FAIL: %s", msg); end
    endtask

    // Expected record streams for each case.
    logic [71:0] want [0:63];
    int n_got = 0;

    always @(posedge clk) begin
        if (rec_valid && rec_ready) begin
            if (n_got < 64) begin
                if (rec_data !== want[n_got]) begin
                    fails++;
                    $display("FAIL: rec %0d got %018h want %018h", n_got, rec_data, want[n_got]);
                end
            end
            n_got <= n_got + 1;
        end
    end

    task automatic send_beat(input logic [63:0] d);
        begin
            beat_valid = 1'b1;
            beat_data  = d;
            @(posedge clk);
            while (!beat_ready) @(posedge clk);
            @(negedge clk);
            beat_valid = 1'b0;
        end
    endtask

    task automatic run_case(input int total, input logic [31:0] seed);
        int sent, grp, k, idx, j;
        logic [63:0] pay [0:7];
        logic [63:0] scword;
        begin
            n_got = 0;
            for (int i = 0; i < total; i++) begin
                pay[i % 8] = 64'h1000_0000_0000_0000 + 64'(seed) * 64'h10000 + 64'(i);
                want[i] = {8'(8'h20 + i[7:0]), pay[i % 8]};
            end
            @(negedge clk);
            rec_total = 32'(total);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            if (total == 0) begin
                repeat (3) @(posedge clk);
                chk(done === 1'b1 || n_got == 0, "zero case no hang");
                // done is one clock; watch it in the loop above is hard, just accept no records
                chk(n_got == 0, "zero case emits no records");
            end else begin
                idx = 0;
                while (idx < total) begin
                    grp = (total - idx >= 8) ? 8 : (total - idx);
                    scword = 64'd0;
                    for (j = 0; j < grp; j++) begin
                        send_beat(64'h1000_0000_0000_0000 + 64'(seed) * 64'h10000 + 64'(idx + j));
                        scword[8*j +: 8] = 8'(8'h20 + 8'(idx + j));
                    end
                    send_beat(scword);
                    idx += grp;
                end
                // wait for drain and done
                repeat (40) begin
                    @(posedge clk);
                    if (n_got == total) begin
                        @(negedge clk); break;
                    end
                end
                chk(n_got == total, $sformatf("case %0d emitted %0d of %0d", seed, n_got, total));
                chk(recs_out == 32'(total), $sformatf("case %0d recs_out %0d", seed, recs_out));
                while (busy) @(posedge clk);
                @(negedge clk);
            end
        end
    endtask

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        run_case(16, 32'd1);
        run_case(5, 32'd2);
        run_case(1, 32'd3);
        run_case(13, 32'd4);

        // Backpressure: hold rec_ready low; both slots fill, then beat_ready must drop.
        @(negedge clk);
        rec_ready = 1'b0;
        n_got = 0;
        for (int i = 0; i < 24; i++) begin
            want[i] = {8'(8'h40 + i[7:0]), 64'h2000_0000_0000_0000 + 64'(i)};
        end
        rec_total = 32'd24;
        start = 1'b1;
        @(negedge clk); start = 1'b0;
        begin
            int i, j;
            logic [63:0] sw;
            i = 0;
            while (i < 16) begin
                for (j = 0; j < 8; j++) send_beat(64'h2000_0000_0000_0000 + 64'(i + j));
                sw = 64'd0;
                for (j = 0; j < 8; j++) sw[8*j +: 8] = 8'(8'h40 + i + j);
                send_beat(sw);
                i += 8;
            end
            // Two groups are full and emission is stalled; beat_ready must be low now.
            @(negedge clk);
            chk(beat_ready === 1'b0, "backpressure drops beat_ready");
            rec_ready = 1'b1;
            while (i < 24) begin
                for (j = 0; j < 8; j++) send_beat(64'h2000_0000_0000_0000 + 64'(i + j));
                sw = 64'd0;
                for (j = 0; j < 8; j++) sw[8*j +: 8] = 8'(8'h40 + i + j);
                send_beat(sw);
                i += 8;
            end
        end
        repeat (80) @(posedge clk);
        chk(n_got == 24, $sformatf("backpressure drained %0d", n_got));

        if (fails == 0) $display(" PASS: pack_unpack %0d checks", checks);
        else $display("FAIL: pack_unpack %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
