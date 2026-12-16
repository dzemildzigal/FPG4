// tile_bank16.sv
//
// The tile store of the machine. A record is sixteen payload codes PLUS its scale code: 64 + 8 = 72 bits, which is
// exactly one RAMB36 width. A tile is sixteen records in SIXTEEN BANKS: bank b holds one record of sixteen values.
//
// ONE SCALE PER RECORD, NOT PER TILE. The training encoder writes the same code into all sixteen records of a tile
// (`np.repeat(atc.T, BLOCK)`), and the forward pass writes each 16-value block's OWN code: a 1-D block is one record
// and carries its own scale. Packing the scale beside the payload costs no extra block RAM (both fit one 72-bit slice),
// makes the scale travel with the record in the same clock, and removes the separate scale port and all its copies.
//
// THE TWO AXES OF A TILE.
//   a row read     picks bank b, tile t, and gets its whole record             sixteen values along k
//   a column read  picks nibble c, tile t, and takes that nibble from all banks  sixteen values along n
// The column read is a variable part select of four bits out of sixty four: sixteen nibble selectors, and that is the
// whole price of the transpose. Nothing is copied and no value ever moves.
//
// THE FLAT WALK PORT: five records in one clock, addressed by `{tile, bank}` = tile*16 + bank. This is the port the
// walker reads, in BOTH address forms: the forward pass walks it as 1-D blocks and the training passes as 16x16 tiles.
//
// THREE FEEDER COPIES (row, col, quad) exist for the old feeders (`lane_feeder`, `da_feeder`), which read two ports in
// one clock. `FEEDER = 0` removes them; the walker sets it.
//
// ONE VARIABLE, ONE WRITE ADDRESS, ONE READ ADDRESS per copy: Vivado refuses a variable over 1,000,000 bits
// ([Synth 8-4556]) and refuses a memory with several read ports ([Synth 8-3391]); five flat copies and sixteen bank
// arrays are the shapes it accepts. READ LATENCY IS ONE CLOCK on every port.

`timescale 1ns/1ps

module tile_bank16
  import fpg4_pkg::*;
#(
    parameter int unsigned NT  = 256,     // how many tiles the store holds, power of two for a clean address
    parameter bit          FEEDER = 1'b1, // the old feeder bank ports (row payload, col, quad); the walker does not use them
    parameter int unsigned TAW = 8        // the tile address width, log2 of NT
)(
    input  logic                    clk,
    input  logic                    clr,

    // ONE WRITE PORT, one bank of one tile per clock: the record's payload, its mask and its scale travel together.
    input  logic                    wr_en,
    input  logic [TAW-1:0]          wr_tile,
    input  logic [3:0]              wr_bank,
    input  payload_t                wr_block[BLOCK],
    input  logic [BLOCK-1:0]        wr_msk,
    input  scale_t                  wr_scale,

    // ROW READ: bank `row_bank` of tile `row_tile`, all sixteen payload codes at once
    input  logic                    row_en,
    input  logic [TAW-1:0]          row_tile,
    input  logic [3:0]              row_bank,
    output payload_t                row_block[BLOCK],
    output scale_t                  row_scale,
    output logic [BLOCK-1:0]        row_msk,
    output logic                    row_valid,

    // COLUMN READ: nibble `col_nib` of all sixteen banks of tile `col_tile`, which is one value from each bank
    input  logic                    col_en,
    input  logic [TAW-1:0]          col_tile,
    input  logic [3:0]              col_nib,
    output payload_t                col_block[BLOCK],
    output scale_t                  col_scale,
    output logic                    col_valid,

    // QUAD READ: FOUR banks of one tile in one clock, one whole record each.
    input  logic                    quad_en,
    input  logic [TAW-1:0]          quad_tile,
    input  logic [3:0]              quad_bank[4],
    output payload_t                quad_vec[4][BLOCK],
    output scale_t                  quad_scale,
    output logic                    quad_valid,

    // THE FLAT WALK PORT: FIVE RECORDS IN ONE CLOCK, ADDRESSED BY `{tile, bank}`.
    input  logic                    fl_en,
    input  logic [TAW+3:0]          fl_addr_a,
    input  logic [TAW+3:0]          fl_addr_w[4],
    output payload_t                fl_blk_a[BLOCK],
    output scale_t                  fl_sc_a,
    output payload_t                fl_blk_w[4][BLOCK],
    output scale_t                  fl_sc_w[4]
);

    localparam int unsigned PW = PAYLOAD_W;                  // 4 bits per payload code
    localparam int unsigned RW = BLOCK * PW;                 // 64 bits of payload
    localparam int unsigned WW = RW + SCALE_W;               // 72 bits: the payload and its scale in one word
    localparam int unsigned NA = 16 * NT;

    // FIVE COPIES OF THE FLAT WALK PORT. The write port writes all five, so they can never disagree.
    logic [WW-1:0]      fm0 [0:NA-1];
    logic [WW-1:0]      fm1 [0:NA-1];
    logic [WW-1:0]      fm2 [0:NA-1];
    logic [WW-1:0]      fm3 [0:NA-1];
    logic [WW-1:0]      fm4 [0:NA-1];

    // THE MASK, one per block: bit i is the sign of value i (the rectifier needs `z > 0`; a payload cannot supply it).
    logic [BLOCK-1:0]   msk_mem [0:NA-1];

    // THE FEEDER COPIES: three sets of sixteen bank arrays, one set per feeder port view.
    logic [WW-1:0]      bkc0 [0:NT-1]; logic [WW-1:0] bkc1 [0:NT-1]; logic [WW-1:0] bkc2 [0:NT-1]; logic [WW-1:0] bkc3 [0:NT-1];
    logic [WW-1:0]      bkc4 [0:NT-1]; logic [WW-1:0] bkc5 [0:NT-1]; logic [WW-1:0] bkc6 [0:NT-1]; logic [WW-1:0] bkc7 [0:NT-1];
    logic [WW-1:0]      bkc8 [0:NT-1]; logic [WW-1:0] bkc9 [0:NT-1]; logic [WW-1:0] bkc10 [0:NT-1]; logic [WW-1:0] bkc11 [0:NT-1];
    logic [WW-1:0]      bkc12 [0:NT-1]; logic [WW-1:0] bkc13 [0:NT-1]; logic [WW-1:0] bkc14 [0:NT-1]; logic [WW-1:0] bkc15 [0:NT-1];
    logic [WW-1:0]      bkr0 [0:NT-1]; logic [WW-1:0] bkr1 [0:NT-1]; logic [WW-1:0] bkr2 [0:NT-1]; logic [WW-1:0] bkr3 [0:NT-1];
    logic [WW-1:0]      bkr4 [0:NT-1]; logic [WW-1:0] bkr5 [0:NT-1]; logic [WW-1:0] bkr6 [0:NT-1]; logic [WW-1:0] bkr7 [0:NT-1];
    logic [WW-1:0]      bkr8 [0:NT-1]; logic [WW-1:0] bkr9 [0:NT-1]; logic [WW-1:0] bkr10 [0:NT-1]; logic [WW-1:0] bkr11 [0:NT-1];
    logic [WW-1:0]      bkr12 [0:NT-1]; logic [WW-1:0] bkr13 [0:NT-1]; logic [WW-1:0] bkr14 [0:NT-1]; logic [WW-1:0] bkr15 [0:NT-1];
    logic [WW-1:0]      bkq0 [0:NT-1]; logic [WW-1:0] bkq1 [0:NT-1]; logic [WW-1:0] bkq2 [0:NT-1]; logic [WW-1:0] bkq3 [0:NT-1];
    logic [WW-1:0]      bkq4 [0:NT-1]; logic [WW-1:0] bkq5 [0:NT-1]; logic [WW-1:0] bkq6 [0:NT-1]; logic [WW-1:0] bkq7 [0:NT-1];
    logic [WW-1:0]      bkq8 [0:NT-1]; logic [WW-1:0] bkq9 [0:NT-1]; logic [WW-1:0] bkq10 [0:NT-1]; logic [WW-1:0] bkq11 [0:NT-1];
    logic [WW-1:0]      bkq12 [0:NT-1]; logic [WW-1:0] bkq13 [0:NT-1]; logic [WW-1:0] bkq14 [0:NT-1]; logic [WW-1:0] bkq15 [0:NT-1];

    logic [RW-1:0]      flat_pack;
    logic [WW-1:0]      wr_word;
    always_comb for (int i = 0; i < BLOCK; i++) flat_pack[i*PW +: PW] = wr_block[i];
    assign wr_word = {wr_scale, flat_pack};

    // READ REGISTERS: one clock of latency on every port.
    logic [WW-1:0]      row_word_q;
    logic [3:0]         row_bank_q, quad_bank_q[4];
    logic [BLOCK-1:0]   row_msk_q;
    logic [3:0]         col_nib_q;
    logic [WW-1:0]      col_w_q[16];
    logic [WW-1:0]      q_q[16];
    logic [WW-1:0]      fl_a_q, fl_w_q[4];
    logic               row_v_q, col_v_q, quad_v_q;

    // ------------------------------------------------------------------ ONE WRITE PORT
    always_ff @(posedge clk) begin
        if (wr_en) begin
            if (FEEDER) case (wr_bank)
                4'd0:  begin bkc0[wr_tile]  <= wr_word; bkr0[wr_tile]  <= wr_word; bkq0[wr_tile]  <= wr_word; end
                4'd1:  begin bkc1[wr_tile]  <= wr_word; bkr1[wr_tile]  <= wr_word; bkq1[wr_tile]  <= wr_word; end
                4'd2:  begin bkc2[wr_tile]  <= wr_word; bkr2[wr_tile]  <= wr_word; bkq2[wr_tile]  <= wr_word; end
                4'd3:  begin bkc3[wr_tile]  <= wr_word; bkr3[wr_tile]  <= wr_word; bkq3[wr_tile]  <= wr_word; end
                4'd4:  begin bkc4[wr_tile]  <= wr_word; bkr4[wr_tile]  <= wr_word; bkq4[wr_tile]  <= wr_word; end
                4'd5:  begin bkc5[wr_tile]  <= wr_word; bkr5[wr_tile]  <= wr_word; bkq5[wr_tile]  <= wr_word; end
                4'd6:  begin bkc6[wr_tile]  <= wr_word; bkr6[wr_tile]  <= wr_word; bkq6[wr_tile]  <= wr_word; end
                4'd7:  begin bkc7[wr_tile]  <= wr_word; bkr7[wr_tile]  <= wr_word; bkq7[wr_tile]  <= wr_word; end
                4'd8:  begin bkc8[wr_tile]  <= wr_word; bkr8[wr_tile]  <= wr_word; bkq8[wr_tile]  <= wr_word; end
                4'd9:  begin bkc9[wr_tile]  <= wr_word; bkr9[wr_tile]  <= wr_word; bkq9[wr_tile]  <= wr_word; end
                4'd10: begin bkc10[wr_tile] <= wr_word; bkr10[wr_tile] <= wr_word; bkq10[wr_tile] <= wr_word; end
                4'd11: begin bkc11[wr_tile] <= wr_word; bkr11[wr_tile] <= wr_word; bkq11[wr_tile] <= wr_word; end
                4'd12: begin bkc12[wr_tile] <= wr_word; bkr12[wr_tile] <= wr_word; bkq12[wr_tile] <= wr_word; end
                4'd13: begin bkc13[wr_tile] <= wr_word; bkr13[wr_tile] <= wr_word; bkq13[wr_tile] <= wr_word; end
                4'd14: begin bkc14[wr_tile] <= wr_word; bkr14[wr_tile] <= wr_word; bkq14[wr_tile] <= wr_word; end
                default: begin bkc15[wr_tile] <= wr_word; bkr15[wr_tile] <= wr_word; bkq15[wr_tile] <= wr_word; end
            endcase
            msk_mem[int'(wr_tile)*16 + int'(wr_bank)] <= wr_msk;
            fm0[int'(wr_tile)*16 + int'(wr_bank)] <= wr_word;
            fm1[int'(wr_tile)*16 + int'(wr_bank)] <= wr_word;
            fm2[int'(wr_tile)*16 + int'(wr_bank)] <= wr_word;
            fm3[int'(wr_tile)*16 + int'(wr_bank)] <= wr_word;
            fm4[int'(wr_tile)*16 + int'(wr_bank)] <= wr_word;
        end
    end

    // ------------------------------------------------------------------ the three feeder port views (FEEDER)
    always_ff @(posedge clk) begin
        if (clr) begin
            row_v_q     <= 1'b0;
            col_v_q     <= 1'b0;
            quad_v_q    <= 1'b0;
            row_msk_q   <= '0;
            row_word_q  <= '0;
            col_nib_q   <= '0;
            row_bank_q  <= '0;
            for (int b = 0; b < 16; b++) begin q_q[b] <= '0; col_w_q[b] <= '0; end
            for (int l = 0; l < 4; l++) quad_bank_q[l] <= '0;
        end else begin
            row_v_q  <= row_en;
            col_v_q  <= col_en;
            quad_v_q <= quad_en;
            if (row_en) begin
                row_bank_q <= row_bank;
                if (FEEDER) case (row_bank)
                    4'd0:  row_word_q <= bkr0[row_tile];
                    4'd1:  row_word_q <= bkr1[row_tile];
                    4'd2:  row_word_q <= bkr2[row_tile];
                    4'd3:  row_word_q <= bkr3[row_tile];
                    4'd4:  row_word_q <= bkr4[row_tile];
                    4'd5:  row_word_q <= bkr5[row_tile];
                    4'd6:  row_word_q <= bkr6[row_tile];
                    4'd7:  row_word_q <= bkr7[row_tile];
                    4'd8:  row_word_q <= bkr8[row_tile];
                    4'd9:  row_word_q <= bkr9[row_tile];
                    4'd10: row_word_q <= bkr10[row_tile];
                    4'd11: row_word_q <= bkr11[row_tile];
                    4'd12: row_word_q <= bkr12[row_tile];
                    4'd13: row_word_q <= bkr13[row_tile];
                    4'd14: row_word_q <= bkr14[row_tile];
                    default: row_word_q <= bkr15[row_tile];
                endcase
                row_msk_q <= msk_mem[int'(row_tile)*16 + int'(row_bank)];
            end
            if (FEEDER) begin
                if (col_en) begin
                    col_nib_q  <= col_nib;
                    col_w_q[0]  <= bkc0[col_tile];
                    col_w_q[1]  <= bkc1[col_tile];
                    col_w_q[2]  <= bkc2[col_tile];
                    col_w_q[3]  <= bkc3[col_tile];
                    col_w_q[4]  <= bkc4[col_tile];
                    col_w_q[5]  <= bkc5[col_tile];
                    col_w_q[6]  <= bkc6[col_tile];
                    col_w_q[7]  <= bkc7[col_tile];
                    col_w_q[8]  <= bkc8[col_tile];
                    col_w_q[9]  <= bkc9[col_tile];
                    col_w_q[10] <= bkc10[col_tile];
                    col_w_q[11] <= bkc11[col_tile];
                    col_w_q[12] <= bkc12[col_tile];
                    col_w_q[13] <= bkc13[col_tile];
                    col_w_q[14] <= bkc14[col_tile];
                    col_w_q[15] <= bkc15[col_tile];
                end
                if (quad_en) begin
                    for (int l = 0; l < 4; l++) quad_bank_q[l] <= quad_bank[l];
                    q_q[0]  <= bkq0[quad_tile];
                    q_q[1]  <= bkq1[quad_tile];
                    q_q[2]  <= bkq2[quad_tile];
                    q_q[3]  <= bkq3[quad_tile];
                    q_q[4]  <= bkq4[quad_tile];
                    q_q[5]  <= bkq5[quad_tile];
                    q_q[6]  <= bkq6[quad_tile];
                    q_q[7]  <= bkq7[quad_tile];
                    q_q[8]  <= bkq8[quad_tile];
                    q_q[9]  <= bkq9[quad_tile];
                    q_q[10] <= bkq10[quad_tile];
                    q_q[11] <= bkq11[quad_tile];
                    q_q[12] <= bkq12[quad_tile];
                    q_q[13] <= bkq13[quad_tile];
                    q_q[14] <= bkq14[quad_tile];
                    q_q[15] <= bkq15[quad_tile];
                end
            end
        end
    end

    // ------------------------------------------------------------------ unpack the records onto the ports
    always_comb begin
        if (!FEEDER) begin
            for (int i = 0; i < BLOCK; i++) row_block[i] = '0;
            for (int b = 0; b < BLOCK; b++) col_block[b] = '0;
            for (int l = 0; l < 4; l++) for (int i = 0; i < BLOCK; i++) quad_vec[l][i] = '0;
        end else begin
            for (int i = 0; i < BLOCK; i++) row_block[i] = payload_t'(row_word_q[i*PW +: PW]);
            for (int b = 0; b < BLOCK; b++) col_block[b] = payload_t'(col_w_q[b][int'(col_nib_q)*PW +: PW]);
            for (int l = 0; l < 4; l++)
                for (int i = 0; i < BLOCK; i++) quad_vec[l][i] = payload_t'(q_q[quad_bank_q[l]][i*PW +: PW]);
        end
    end

    assign row_scale  = scale_t'(row_word_q[RW +: SCALE_W]);
    assign row_msk    = row_msk_q;
    assign col_scale  = scale_t'(col_w_q[0][RW +: SCALE_W]);
    assign quad_scale = scale_t'(q_q[quad_bank_q[0]][RW +: SCALE_W]);
    assign row_valid  = row_v_q;
    assign col_valid  = col_v_q;
    assign quad_valid = quad_v_q;

    // ---- THE FLAT WALK PORT. `{tile, bank}` arrives as one number, so a caller needs no notion of tiles.
    always_ff @(posedge clk) begin
        if (clr) begin
            fl_a_q <= '0;
            for (int l = 0; l < 4; l++) fl_w_q[l] <= '0;
        end else if (fl_en) begin
            fl_a_q    <= fm0[fl_addr_a[TAW+3:0]];
            fl_w_q[0] <= fm1[fl_addr_w[0][TAW+3:0]];
            fl_w_q[1] <= fm2[fl_addr_w[1][TAW+3:0]];
            fl_w_q[2] <= fm3[fl_addr_w[2][TAW+3:0]];
            fl_w_q[3] <= fm4[fl_addr_w[3][TAW+3:0]];
        end
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++) fl_blk_a[i] = payload_t'(fl_a_q[i*PW +: PW]);
        for (int l = 0; l < 4; l++)
            for (int i = 0; i < BLOCK; i++) fl_blk_w[l][i] = payload_t'(fl_w_q[l][i*PW +: PW]);
    end
    assign fl_sc_a = scale_t'(fl_a_q[RW +: SCALE_W]);
    for (genvar g = 0; g < 4; g++) begin : g_fl_sc
        assign fl_sc_w[g] = scale_t'(fl_w_q[g][RW +: SCALE_W]);
    end

endmodule
