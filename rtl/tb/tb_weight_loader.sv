`timescale 1ns/1ps
module tb_weight_loader;
    localparam int LANES = 4;
    localparam int AW = 9;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic start = 1'b0;
    logic [31:0] n_tiles = 32'd0;
    logic [7:0] kb_count = 8'd0;
    logic buf_release = 1'b0;
    logic beat_valid = 1'b0, beat_ready;
    logic [63:0] beat_data = 64'd0;
    logic wr_en[LANES];
    logic [AW-1:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic busy, done;
    logic [31:0] recs_written, tiles_done, beats_in, super_loaded;
    logic buf_free0, buf_free1;

    weight_loader #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start), .n_tiles(n_tiles), .kb_count(kb_count), .buf_release(buf_release),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(busy), .done(done), .recs_written(recs_written), .tiles_done(tiles_done), .beats_in(beats_in),
        .super_loaded(super_loaded), .buf_free0(buf_free0), .buf_free1(buf_free1));

    // Instantiate the real window behind it and read back.
    logic rd_en = 1'b0;
    logic [AW-1:0] rd_addr[LANES];
    logic [71:0] rd_data[LANES];
    weight_window #(.LANES(LANES), .AW(AW)) u_win (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data));

    int fails = 0, checks = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (!cond) begin fails++; $display("FAIL: %s", msg); end
    endtask

    task automatic send_beat(input logic [63:0] d);
        begin
            beat_valid = 1'b1; beat_data = d;
            @(posedge clk);
            while (!beat_ready) @(posedge clk);
            @(negedge clk);
            beat_valid = 1'b0;
        end
    endtask

    // Expected record for flat index i: payload pattern, scale byte pattern.
    function automatic logic [71:0] word_of(input int i);
        logic [63:0] p;
        p = 64'h5000_0000_0000_0000 + 64'(i);
        word_of = {8'(8'h80 + i[7:0]), p};
    endfunction

    initial begin
        for (int k = 0; k < LANES; k++) rd_addr[k] = '0;
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // Two supergroups (out_blocks=2) x 2 kb blocks = 4 tiles = 64 records.
        // Records are tile-major: tile 0 kb0, tile1 kb1 (same out block, parity0), tile2 kb0, tile3 kb1
        // (next out block, parity1).
        n_tiles = 32'd4;
        kb_count = 8'd2;
        start = 1'b1;
        @(negedge clk); start = 1'b0;

        // Send 64 records as 8 groups of 8 payload beats + 1 scale beat.
        begin
            int i, j;
            logic [63:0] sw;
            i = 0;
            while (i < 64) begin
                for (j = 0; j < 8; j++) send_beat(64'h5000_0000_0000_0000 + 64'(i + j));
                sw = 64'd0;
                for (j = 0; j < 8; j++) sw[8*j +: 8] = 8'(8'h80 + i + j);
                send_beat(sw);
                i += 8;
            end
        end
        repeat (30) @(posedge clk);
        chk(done === 1'b1 || recs_written == 64, "loader completes");
        chk(recs_written == 64, $sformatf("wrote %0d records", recs_written));
        chk(tiles_done == 4, $sformatf("tiles %0d", tiles_done));

        // Read back every expected slot: lane k, address {parity,q,kb}. Record number:
        // tile t = out_block*2 + kb; row r = q*LANES + lane; flat index = t*16 + r.
        for (int p = 0; p < 2; p++) begin
            for (int kb = 0; kb < 2; kb++) begin
                for (int q = 0; q < 4; q++) begin
                    @(negedge clk);
                    for (int k = 0; k < LANES; k++) begin
                        logic [AW-1:0] a;
                        a = {1'(p), 2'(q), 6'(kb)};
                        rd_addr[k] = a;
                    end
                    rd_en = 1'b1;
                    @(negedge clk);
                    rd_en = 1'b0;
                    for (int k = 0; k < LANES; k++) begin
                        int flat;
                        logic [71:0] w;
                        flat = (p * 2 + kb) * 16 + q * LANES + k;
                        w = word_of(flat);
                        chk(rd_data[k] === w,
                            $sformatf("p%0d kb%0d q%0d lane%0d got %018h want %018h", p, kb, q, k, rd_data[k], w));
                    end
                end
            end
        end

        // Case 2: three supergroups (out_blocks=3, kb_count=2) -> six tiles. Both buffers fill with
        // supergroups 0 and 1; the loader must wait for a release before overwriting parity 0 with supergroup 2.
        @(negedge clk);
        n_tiles = 32'd6;
        kb_count = 8'd2;
        start = 1'b1;
        @(negedge clk); start = 1'b0;
        begin
            int sent;
            sent = 0;
            fork
                begin : producer
                    int i, j;
                    logic [63:0] sw;
                    i = 0;
                    while (i < 96) begin
                        for (j = 0; j < 8; j++) send_beat(64'h5000_0000_0000_0000 + 64'(i + j));
                        sw = 64'd0;
                        for (j = 0; j < 8; j++) sw[8*j +: 8] = 8'(8'h80 + i + j);
                        send_beat(sw);
                        i += 8;
                    end
                end
                begin
                    wait (recs_written == 64);
                    repeat (50) @(posedge clk);
                    chk(recs_written == 64, $sformatf("loader stalls at 64 records, got %0d", recs_written));
                    chk(super_loaded == 2, $sformatf("super_loaded %0d when stalled", super_loaded));
                    @(negedge clk); buf_release = 1'b1;
                    @(negedge clk); buf_release = 1'b0;
                end
            join
        end
        repeat (20) @(posedge clk);
        chk(recs_written == 96, $sformatf("case2 wrote %0d records", recs_written));
        chk(super_loaded == 3, $sformatf("case2 super_loaded %0d", super_loaded));
        // supergroup 2 (parity 0) overwrote buffer 0: tile 4=kb0, tile5=kb1 -> flat start 64.
        @(negedge clk);
        for (int k = 0; k < LANES; k++) rd_addr[k] = {1'b0, 2'(0), 6'(0)};
        rd_en = 1'b1;
        @(negedge clk); rd_en = 1'b0;
        for (int k = 0; k < LANES; k++) begin
            chk(rd_data[k] === word_of(64 + k), $sformatf("sg2 row %0d got %018h", k, rd_data[k]));
        end
        // supergroup 1 (parity 1) still holds its data.
        @(negedge clk);
        for (int k = 0; k < LANES; k++) rd_addr[k] = {1'b1, 2'(0), 6'(0)};
        rd_en = 1'b1;
        @(negedge clk); rd_en = 1'b0;
        for (int k = 0; k < LANES; k++) begin
            chk(rd_data[k] === word_of(32 + k), $sformatf("sg1 row %0d got %018h", k, rd_data[k]));
        end

        if (fails == 0) $display(" PASS: weight_loader %0d checks", checks);
        else $display("FAIL: weight_loader %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
