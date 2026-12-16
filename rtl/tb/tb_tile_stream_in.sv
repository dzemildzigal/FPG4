`timescale 1ns/1ps

// tb_tile_stream_in: two tiles as AXI-Stream beats come out as the store's write records, bit for bit.
module tb_tile_stream_in;
    import fpg4_pkg::*;
    localparam int BLOCK = 16;
    localparam int TAW   = 9;

    logic clk = 1'b0, clr = 1'b1;
    always #5 clk = ~clk;

    logic [63:0] s_axis_tdata;
    logic        s_axis_tvalid, s_axis_tready, s_axis_tlast;
    logic [7:0]  s_axis_tkeep;

    logic                   wr_en, sc_en;
    logic [TAW-1:0]         wr_tile, sc_tile;
    logic [3:0]             wr_bank, sc_bank;
    payload_t               wr_block[BLOCK];
    logic [BLOCK-1:0]       wr_msk;
    scale_t                 sc_code;
    logic [31:0]            tiles_done;
    logic                   busy;

    tile_stream_in #(.BLOCK(BLOCK), .TAW(TAW)) dut (
        .clk(clk), .clr(clr),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast), .s_axis_tkeep(s_axis_tkeep),
        .wr_en(wr_en), .wr_tile(wr_tile), .wr_bank(wr_bank), .wr_block(wr_block), .wr_msk(wr_msk),
        .sc_en(sc_en), .sc_tile(sc_tile), .sc_bank(sc_bank), .sc_code(sc_code),
        .tiles_done(tiles_done), .busy(busy));

    // expected content: tile t, bank b, pos p
    function automatic [3:0] exp_code(input int t, input int b, input int p);
        exp_code = 4'((t*7 + b*3 + p) & 15);
    endfunction
    function automatic bit exp_msk(input int t, input int b, input int p);
        exp_msk = ((t*13 + b*5 + p*3) & 7) == 0;
    endfunction

    int checks = 0, fails = 0;
    int recs_seen = 0, scs_seen = 0;
    int tile_cnt = 0, bank_cnt = 0, pos_cnt = 0;

    // capture the store write port
    always @(posedge clk) begin
        if (wr_en) begin
            for (int p = 0; p < 16; p++) begin
                checks++;
                if (wr_block[p] !== exp_code(tile_cnt, bank_cnt, p)) begin
                    fails++;
                    if (fails < 8) $display("FAIL: tile %0d bank %0d pos %0d got %0d want %0d",
                        tile_cnt, bank_cnt, p, wr_block[p], exp_code(tile_cnt, bank_cnt, p));
                end
                checks++;
                if (wr_msk[p] !== exp_msk(tile_cnt, bank_cnt, p)) begin
                    fails++;
                    if (fails < 8) $display("FAIL: mask tile %0d bank %0d pos %0d got %0b", tile_cnt, bank_cnt, p, wr_msk[p]);
                end
            end
            if (wr_tile !== TAW'(tile_cnt) || wr_bank !== 4'(bank_cnt)) begin
                fails++;
                $display("FAIL: address tile %0d bank %0d got %0d/%0d", tile_cnt, bank_cnt, wr_tile, wr_bank);
            end
            recs_seen++;
            if (bank_cnt == 15) begin bank_cnt = 0; end else bank_cnt++;
        end
        if (sc_en) begin
            checks++;
            if (sc_code !== scale_t'(tile_cnt * 11 + 5) || sc_tile !== TAW'(tile_cnt)) begin
                fails++;
                $display("FAIL: scale tile %0d got %0d at %0d", tile_cnt, sc_code, sc_tile);
            end
            scs_seen++;
            tile_cnt++;
        end
    end

    // build one tile's 161 bytes
    byte unsigned tbytes[161];
    task automatic fill_tile(input int t);
        for (int b = 0; b < 16; b++) begin
            for (int j = 0; j < 8; j++)
                tbytes[b*10 + j] = {exp_code(t, b, j*2+1), exp_code(t, b, j*2)};
            tbytes[b*10 + 8] = {exp_msk(t,b,7), exp_msk(t,b,6), exp_msk(t,b,5), exp_msk(t,b,4),
                                exp_msk(t,b,3), exp_msk(t,b,2), exp_msk(t,b,1), exp_msk(t,b,0)};
            tbytes[b*10 + 9] = {exp_msk(t,b,15), exp_msk(t,b,14), exp_msk(t,b,13), exp_msk(t,b,12),
                                exp_msk(t,b,11), exp_msk(t,b,10), exp_msk(t,b,9), exp_msk(t,b,8)};
        end
        tbytes[160] = byte'(t * 11 + 5);
    endtask

    task automatic send_tile(input int t);
        logic [63:0] d;
        logic [7:0]  k;
        int off;
        fill_tile(t);
        off = 0;
        while (off < 161) begin
            @(negedge clk);
            s_axis_tvalid = 1'b1;
            d = '0; k = '0;
            for (int i = 0; i < 8; i++) begin
                if (off + i < 161) begin
                    d[i*8 +: 8] = tbytes[off + i];
                    k[i] = 1'b1;
                end
            end
            s_axis_tdata = d;
            s_axis_tkeep = k;
            s_axis_tlast = (off + 8 >= 161);
            @(posedge clk);
            #1;
            while (!s_axis_tready) begin @(posedge clk); #1; end
            off += 8;
        end
        @(negedge clk);
        s_axis_tvalid = 1'b0;
        s_axis_tlast  = 1'b0;
        s_axis_tkeep  = '0;
    endtask

    initial begin
        s_axis_tvalid = 1'b0; s_axis_tlast = 1'b0; s_axis_tkeep = '0; s_axis_tdata = '0;
        repeat (3) @(negedge clk);
        clr = 1'b0;
        send_tile(0);
        send_tile(1);
        repeat (40) @(negedge clk);
        checks++;
        if (recs_seen !== 32 || scs_seen !== 2) begin
            fails++;
            $display("FAIL: records seen %0d (want 32) scales %0d (want 2)", recs_seen, scs_seen);
        end
        checks++;
        if (tiles_done !== 32'd2) begin
            fails++;
            $display("FAIL: tiles_done %0d want 2", tiles_done);
        end
        if (fails == 0) $display(" PASS: tile_stream_in two tiles, %0d checks, 0 failures", checks);
        else            $display("FAIL: tile_stream_in %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
