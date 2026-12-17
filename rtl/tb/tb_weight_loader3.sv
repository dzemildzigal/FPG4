`timescale 1ns/1ps
// tb_weight_loader3: striped 3-beat tuples -> pack -> loader3 -> lane window for LANES=32 (supergroup spans two
// 16-output blocks). Checks every lane/address record and the double-buffer stall/release.
module tb_weight_loader3;
    import fpg4_pkg::*;
    localparam int LANES = 32;
    localparam int AW = 9;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic [31:0] n_tiles = 32'd0;
    logic [7:0] kb_count = 8'd0;
    logic buf_release = 1'b0;
    logic beat_valid = 1'b0, beat_ready;
    logic [63:0] beat_data[3];
    logic wr_en[LANES];
    logic [AW-1:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic busy, done;
    logic [31:0] recs_written, tiles_done, beats_in, super_loaded;
    logic buf_free0, buf_free1;

    weight_loader3 #(.LANES(LANES), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start), .n_tiles(n_tiles), .kb_count(kb_count),
        .buf_release(buf_release),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(busy), .done(done), .recs_written(recs_written), .tiles_done(tiles_done),
        .beats_in(beats_in), .super_loaded(super_loaded), .buf_free0(buf_free0), .buf_free1(buf_free1));

    logic rd_en = 1'b0;
    logic [AW-1:0] rd_addr[LANES];
    logic [71:0] rd_data[LANES];
    weight_window #(.LANES(LANES), .AW(AW)) u_win (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; if (fails < 12) $display("FAIL: %s", msg); end
    endtask

    task automatic send_tuple(input logic [63:0] d0, input logic [63:0] d1, input logic [63:0] d2);
        begin
            beat_valid = 1'b1; beat_data[0] = d0; beat_data[1] = d1; beat_data[2] = d2;
            @(posedge clk);
            while (!beat_ready) @(posedge clk);
            @(negedge clk);
            beat_valid = 1'b0;
        end
    endtask

    function automatic logic [71:0] word_of(input int i);
        logic [63:0] p;
        p = 64'h5000_0000_0000_0000 + 64'(i);
        word_of = {8'(8'h80 + i[7:0]), p};
    endfunction

    // send n_tiles tiles in tile-major order, striped into 3-beat tuples
    task automatic send_tiles(input int nt);
        begin
            // build beat arrays for all groups
            int total_groups = nt * 2;
            for (int g = 0; g < total_groups; g++) begin
                logic [63:0] beats[9];
                for (int j = 0; j < 8; j++) beats[j] = 64'h5000_0000_0000_0000 + 64'(g * 8 + j);
                beats[8] = 64'd0;
                for (int j = 0; j < 8; j++) beats[8][8*j +: 8] = 8'(8'h80 + g * 8 + j);
                // port0 chunk beats0..2, port1 beats3..5, port2 beats6..8, sent as 3 tuples
                send_tuple(beats[0], beats[3], beats[6]);
                send_tuple(beats[1], beats[4], beats[7]);
                send_tuple(beats[2], beats[5], beats[8]);
            end
        end
    endtask

    initial begin
        for (int k = 0; k < LANES; k++) begin rd_addr[k] = '0; end
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        // 4 tiles = 2 output blocks x 2 kb -> one LANES=32 supergroup. Records 64.
        n_tiles = 32'd4; kb_count = 8'd2;
        @(negedge clk); start = 1'b1; @(negedge clk); start = 1'b0;
        send_tiles(4);
        repeat (20) @(posedge clk);
        chk(recs_written == 32'd64, $sformatf("recs_written %0d", recs_written));
        chk(tiles_done == 32'd4, $sformatf("tiles_done %0d", tiles_done));
        chk(super_loaded == 32'd1, $sformatf("super_loaded %0d", super_loaded));
        chk(beats_in == 32'd72, $sformatf("beats_in %0d", beats_in));

        // Supergroup0 parity0: two output blocks b0/b1 each 2 kb; lane = b*16+row; addr {parity0, q0, kb}.
        // flat record index = tile*16 + row; tile = bo*kb_count + kb.
        for (int b = 0; b < 2; b++) begin
            for (int kb = 0; kb < 2; kb++) begin
                for (int row = 0; row < 16; row++) begin
                    int lane, flat;
                    lane = b * 16 + row;
                    flat = (b * 2 + kb) * 16 + row;
                    @(negedge clk);
                    for (int k = 0; k < LANES; k++) rd_addr[k] = {1'b0, 1'b0, 7'(kb)};
                    rd_en = 1'b1;
                    @(negedge clk); rd_en = 1'b0;
                    chk(rd_data[lane] === word_of(flat),
                        $sformatf("b%0d kb%0d row%0d lane%0d got %018h want %018h", b, kb, row, lane, rd_data[lane], word_of(flat)));
                end
            end
        end

        // Case 2: 12 tiles = 3 supergroups of 2 blocks x2 kb; buffer0 must stay held until release.
        @(negedge clk); n_tiles = 32'd12; kb_count = 8'd2; start = 1'b1;
        @(negedge clk); start = 1'b0;
        fork
            send_tiles(12);
            begin
                wait (recs_written == 32'd128);
                repeat (30) @(posedge clk);
                chk(recs_written == 128, $sformatf("stalled at %0d", recs_written));
                chk(super_loaded == 2, $sformatf("super_loaded at stall %0d", super_loaded));
                @(negedge clk); buf_release = 1'b1;
                @(negedge clk); buf_release = 1'b0;
            end
        join
        repeat (20) @(posedge clk);
        chk(recs_written == 192, $sformatf("case2 wrote %0d", recs_written));
        chk(super_loaded == 3, $sformatf("case2 super_loaded %0d", super_loaded));
        chk(beats_in == 32'd216, $sformatf("case2 beats_in %0d", beats_in));
        // Check lane0 and lane16 of supergroup1 parity1 kb0: tiles 4 and 6 (flat 64 and 96).
        @(negedge clk);
        for (int k = 0; k < LANES; k++) rd_addr[k] = {1'b1, 1'b0, 7'd0};
        rd_en = 1'b1;
        @(negedge clk); rd_en = 1'b0;
        chk(rd_data[0] === word_of(64), $sformatf("sg1 lane0 got %018h want %018h", rd_data[0], word_of(64)));
        chk(rd_data[16] === word_of(96), $sformatf("sg1 lane16 got %018h want %018h", rd_data[16], word_of(96)));

        if (fails == 0) $display(" PASS: weight_loader3 %0d checks", checks);
        else $display("FAIL: weight_loader3 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
