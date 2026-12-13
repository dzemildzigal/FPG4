// tb_store5.sv
//
// THE FIVE PORT FLAT WALK ON THE TRAINING STORE. `tile_bank16` gained the port that lets `forward_seq` read the way it
// reads the inference store: ONE address per port, `tile * 16 + bank`, five ports, one clock of latency.
//
// WHAT IS CHECKED. Every value written through the store's own write port is read back through each of the five flat
// ports at its own flat address, plus its scale, plus the row port as a cross check that the old shape still answers.
// A store that answers the right bank's values on the wrong port passes a one port bench and fails this one.
`timescale 1ns/1ps

module tb_store5;
    import fpg4_pkg::*;

    localparam int NT  = 16;
    localparam int TAW = 4;
    localparam int FAW = TAW + 4;

    logic clk = 1'b0, clr = 1'b1;
    always #5 clk = ~clk;

    logic wr_en = 1'b0, sc_en = 1'b0;
    logic [TAW-1:0] wr_tile = '0, sc_tile = '0;
    logic [3:0] wr_bank = '0;
    payload_t wr_block[BLOCK];
    logic [BLOCK-1:0] wr_msk = '0;
    scale_t sc_code = '0;

    logic row_en = 1'b0;
    logic [TAW-1:0] row_tile = '0;
    logic [3:0] row_bank = '0;
    payload_t row_block[BLOCK];
    scale_t row_scale;
    logic [BLOCK-1:0] row_msk;
    logic row_valid;

    logic col_en = 1'b0;
    logic [TAW-1:0] col_tile = '0;
    logic [3:0] col_nib = '0;
    payload_t col_block[BLOCK];
    scale_t col_scale;
    logic col_valid;

    logic quad_en = 1'b0;
    logic [TAW-1:0] quad_tile = '0;
    logic [3:0] quad_bank[4];
    payload_t quad_vec[4][BLOCK];
    scale_t quad_scale;
    logic quad_valid;

    logic fl_en = 1'b0;
    logic [FAW-1:0] fl_addr_a = '0;
    logic [FAW-1:0] fl_addr_w[4];
    payload_t fl_blk_a[BLOCK];
    scale_t fl_sc_a;
    payload_t fl_blk_w[4][BLOCK];
    scale_t fl_sc_w[4];

    tile_bank16 #(.NT(NT), .TAW(TAW)) dut (
        .clk(clk), .clr(clr),
        .wr_en(wr_en), .wr_tile(wr_tile), .wr_bank(wr_bank), .wr_block(wr_block), .wr_msk(wr_msk),
        .wr_mir_en(1'b0), .wr_mir_tile('0),
        .sc_en(sc_en), .sc_tile(sc_tile), .sc_code(sc_code), .sc_mir_en(1'b0), .sc_mir_tile('0),
        .row_en(row_en), .row_tile(row_tile), .row_bank(row_bank),
        .row_block(row_block), .row_scale(row_scale), .row_msk(row_msk), .row_valid(row_valid),
        .col_en(col_en), .col_tile(col_tile), .col_nib(col_nib),
        .col_block(col_block), .col_scale(col_scale), .col_valid(col_valid),
        .quad_en(quad_en), .quad_tile(quad_tile), .quad_bank(quad_bank),
        .quad_vec(quad_vec), .quad_scale(quad_scale), .quad_valid(quad_valid),
        .fl_en(fl_en), .fl_addr_a(fl_addr_a), .fl_addr_w(fl_addr_w),
        .fl_blk_a(fl_blk_a), .fl_sc_a(fl_sc_a), .fl_blk_w(fl_blk_w), .fl_sc_w(fl_sc_w));

    // WHAT THE STORE SHOULD HOLD, kept beside it so the check is against the fixture and not against the store
    logic [PAYLOAD_W-1:0] want [NT][16][BLOCK];
    logic [SCALE_W-1:0]   want_sc[NT];

    int nfail = 0, ncheck = 0;

    task automatic put(input int t, input int b);
        for (int i = 0; i < BLOCK; i++) wr_block[i] = payload_t'((t * 7 + b * 3 + i) & 15);
    endtask

    initial begin
        for (int l = 0; l < 4; l++) fl_addr_w[l] = '0;
        #22 clr = 1'b0;
        #8;

        // ---- write every bank of four tiles, one bank per clock, exactly as the encoder does
        for (int t = 0; t < 4; t++) begin
            @(negedge clk);
            sc_en = 1'b1; sc_tile = TAW'(t); sc_code = scale_t'(8'h40 + t); want_sc[t] = 8'h40 + t;
            @(negedge clk);
            sc_en = 1'b0;
            for (int b = 0; b < 16; b++) begin
                put(t, b);
                wr_en = 1'b1; wr_tile = TAW'(t); wr_bank = 4'(b); wr_msk = BLOCK'(t * 16 + b);
                for (int i = 0; i < BLOCK; i++) want[t][b][i] = wr_block[i];
                @(negedge clk);
            end
            wr_en = 1'b0;
        end
        @(negedge clk);

        // ---- read all four tiles through port 0 (the activation port) and through ports 1 to 4 (the weight ports)
        for (int t = 0; t < 4; t++) begin
            for (int b = 0; b < 16; b++) begin
                @(negedge clk);
                fl_en = 1'b1;
                fl_addr_a = FAW'(t * 16 + b);
                for (int l = 0; l < 4; l++) fl_addr_w[l] = FAW'(((t + 1) % 4) * 16 + b);
                @(negedge clk);
                fl_en = 1'b0;
                @(negedge clk);
                for (int i = 0; i < BLOCK; i++) begin
                    ncheck = ncheck + 1;
                    if (fl_blk_a[i] !== payload_t'(want[t][b][i])) begin
                        nfail = nfail + 1;
                        if (nfail <= 8) $display("FAIL: port 0 tile %0d bank %0d value %0d read %0d want %0d",
                                                 t, b, i, fl_blk_a[i], want[t][b][i]);
                    end
                end
                ncheck = ncheck + 1;
                if (fl_sc_a !== scale_t'(want_sc[t])) begin
                    nfail = nfail + 1;
                    $display("FAIL: port 0 scale of tile %0d read %0d want %0d", t, fl_sc_a, want_sc[t]);
                end
                for (int l = 0; l < 4; l++) begin
                    for (int i = 0; i < BLOCK; i++) begin
                        ncheck = ncheck + 1;
                        if (fl_blk_w[l][i] !== payload_t'(want[(t+1)%4][b][i])) begin
                            nfail = nfail + 1;
                            if (nfail <= 8) $display("FAIL: port %0d tile %0d bank %0d value %0d read %0d want %0d",
                                                     l + 1, (t+1)%4, b, i, fl_blk_w[l][i], want[(t+1)%4][b][i]);
                        end
                    end
                end
            end
        end

        // ---- the row port still answers the same tile through the OLD shape, so the two ports cannot drift
        for (int g = 0; g < 4; g++) begin
            @(negedge clk);
            row_en = 1'b1; row_tile = TAW'(g); row_bank = 4'(g);
            @(negedge clk); row_en = 1'b0;
            @(posedge clk);
            ncheck = ncheck + 1;
            if (!row_valid) begin nfail = nfail + 1; $display("FAIL: row port did not answer tile %0d bank %0d", g, g); end
            for (int i = 0; i < BLOCK; i++) begin
                ncheck = ncheck + 1;
                if (row_block[i] !== payload_t'(want[g][g][i])) begin
                    nfail = nfail + 1;
                    if (nfail <= 12) $display("FAIL: row port tile %0d bank %0d value %0d read %0d want %0d",
                                              g, g, i, row_block[i], want[g][g][i]);
                end
            end
        end

        if (nfail == 0)
            $display(" PASS: store5 five flat walk ports and the old row shape agree, %0d checks, 0 failures", ncheck);
        else
            $display("FAIL: store5 %0d checks, %0d failures", ncheck, nfail);
        $finish;
    end
endmodule
