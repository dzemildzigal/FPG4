// tile_bank16.sv
//
// One building block: the tile store of the backward pass. A tile is sixteen by sixteen values that share one scale
// code, and the store holds it in SIXTEEN BANKS, one row of the tile per bank. Bank b keeps a packed record of the
// sixteen payload codes of row b, so a record is 16 * 4 = 64 bits, and the tile's scale lives once, outside the banks.
//
// WHY BANKS AND NOT ONE MEMORY. The two consumers of a tile sum along the two different axes of it. The forward pass
// takes sixteen values along k for one output row n, which is one ROW of the tile. The gradient-down pass takes
// sixteen values along n for one input feature k, which is one COLUMN of the tile. One memory that returns sixteen
// consecutive values can answer only the first. Sixteen banks answer both, in one clock each:
//
//   a row read     picks bank b, tile t, and gets its whole record             sixteen values along k
//   a column read  picks nibble c, tile t, and takes that nibble from all banks  sixteen values along n
//
// The column read costs one nibble selector per bank, sixteen of them, which is a variable part select of four bits
// out of sixty four. That is the whole price of the transpose. Nothing is copied and no value ever moves.
//
// THIS IS ADR-024 MADE PHYSICAL. That record says the transposed blocking is a decision about the encoder and about
// the store, and that "1D and 16 by 16 present the same thing to a lane". Both reads below present exactly the same
// thing: sixteen payload codes and one scale code, which is the lane's operand. The lane therefore needs no mode bit
// and no change at all.
//
// THE ADDRESS MAP IS THE CALLER'S. The tile index, the bank and the nibble arrive as ports. The encoder decides that
// tile index t is row group rg times the column group count plus column group cg, and this file does not care.
//
// READ LATENCY IS ONE CLOCK, both ports, and both may read in the same clock from any tiles. The outputs are
// registered, which is what a block RAM does; a combinationally readable array would be registers and would cost
// sixteen times as much for this depth.

`timescale 1ns/1ps

module tile_bank16
  import fpg4_pkg::*;
#(
    parameter int unsigned NT  = 256,     // how many tiles the store holds, power of two for a clean address
    parameter int unsigned TAW = 8        // the tile address width, log2 of NT
)(
    input  logic                    clk,
    input  logic                    clr,

    // ONE WRITE PORT, one bank of one tile per clock. The encoder writes the sixteen banks of a tile in sixteen clocks.
    input  logic                    wr_en,
    input  logic [TAW-1:0]          wr_tile,
    input  logic [3:0]              wr_bank,
    input  payload_t                wr_block[BLOCK],
    // THE MASK THAT TRAVELS WITH THE RECORD (docs/rtl-plan.md 5.131): bit i is the sign of value i. Held beside the
    // payloads because the rectifier needs `z > 0` and a payload cannot supply it.
    input  logic [BLOCK-1:0]        wr_msk,

    // THE TRANSPOSED COPY, WRITTEN IN THE SAME CLOCK. A tile is 16 records of 16 values and its transpose is the SAME
    // 256 values with the two axes exchanged — so the transposed tile is not a new kind of memory, it is the same tile
    // read the other way, and it can be built as it is written. Sixteen single values, one per bank, is ONE write per
    // bank: no copy engine, no extra clock, and the forward pass does not pay for a port it does not use.


    // THE TILE'S SCALE, one code for all 256 values, written once per tile on its own small port
    input  logic                    sc_en,
    input  logic [TAW-1:0]          sc_tile,
    input  logic [3:0]              sc_bank,     // WHICH BLOCK of the tile: one code per sixteen values, not per tile
    input  scale_t                  sc_code,
    // THE MIRRORED TILE'S SCALE. A tile has one code for its 256 values and its transpose has the same one, so the mirror
    // write needs the code as well as the values, on its own small port.


    // ROW READ: bank `row_bank` of tile `row_tile`, all sixteen payload codes at once
    input  logic                    row_en,
    input  logic [TAW-1:0]          row_tile,
    input  logic [3:0]              row_bank,
    output payload_t                row_block[BLOCK],
    output scale_t                  row_scale,
    // THE MASK THAT TRAVELLED WITH THE RECORD (docs/rtl-plan.md 5.131): bit i is the sign of value i of that record, held
    // beside the payloads because the rectifier needs `z > 0` and the payload cannot supply it.
    output logic [BLOCK-1:0]        row_msk,
    output logic                    row_valid,

    // COLUMN READ: nibble `col_nib` of all sixteen banks of tile `col_tile`, which is one value from each bank
    input  logic                    col_en,
    input  logic [TAW-1:0]          col_tile,
    input  logic [3:0]              col_nib,
    output payload_t                col_block[BLOCK],
    output scale_t                  col_scale,
    output logic                    col_valid,

    // QUAD READ: FOUR banks of one tile in one clock, one whole record each. This is the port the weight gradient
    // needs: four lanes, four output columns, four banks of the same tile. All four banks share the tile's scale, so
    // the port returns ONE scale code.
    //
    // THE FOUR IS NOT A PARAMETER because the port exists for `dgemm`, whose lane count is four; a parameter that
    // only ever takes one value is a trap for the next reader.
    //
    // IT COSTS FOUR READS, NOT FOUR COPIES. The banks are already sixteen separate arrays, so four reads of four
    // DIFFERENT banks are four independent array reads. No value is duplicated and no block RAM is added; what grows is
    // only the tile index mux in front of each array.
    input  logic                    quad_en,
    input  logic [TAW-1:0]          quad_tile,
    input  logic [3:0]              quad_bank[4],
    output payload_t                quad_vec[4][BLOCK],
    output scale_t                  quad_scale,
    output logic                    quad_valid,

    // THE FLAT WALK PORT: FIVE BLOCKS IN ONE CLOCK, ADDRESSED BY `{tile, bank}` — AND THIS IS THE PORT THAT MAKES THE
    // STORE A BLOCK RAM. One activation and four weights arrive in the same clock, which is what `forward_seq` reads,
    // and the address is the flat number `tile * 16 + bank` so a caller needs no notion of tiles at all.
    //
    // THE READS ARE FROM FIVE SEPARATE COPIES AND THERE IS NO WAY AROUND IT. The inference store (`tile_mem_bank4`) has
    // the same five copies for the same reason. Sixteen separate arrays give sixteen free reads when each read names a
    // DIFFERENT bank, which is what the row and quad ports exploit; five reads that may name ANY bank need five copies,
    // and it is the copies that turn a megabit of flip-flops into block RAM tiles.
    input  logic                    fl_en,
    input  logic [TAW+3:0]          fl_addr_a,
    input  logic [TAW+3:0]          fl_addr_w[4],
    output payload_t                fl_blk_a[BLOCK],
    output scale_t                  fl_sc_a,
    output payload_t                fl_blk_w[4][BLOCK],
    output scale_t                  fl_sc_w[4]
);

    localparam int unsigned PW = PAYLOAD_W;                  // 4 bits per payload code
    localparam int unsigned RW = BLOCK * PW;                 // 64 bits, one bank's record for one tile

    // Sixteen banks, each with its own copy of the tile list. A read of all sixteen banks costs sixteen array reads
    // in one clock, which is what separate arrays give for free and one array cannot give at all.
    // FIVE COPIES OF THE TILE LIST, ONE PER FLAT WALK PORT. The write port writes all five, so they can never disagree.
    // FIVE SEPARATE VARIABLES, NOT ONE ARRAY OF FIVE. Synthesis refuses a single variable over 1,000,000 bits
    // ([Synth 8-4556]): five copies of 16 x NT x 64 bits is 2.6 Mbit in one variable at NT = 512. Five arrays of
    // 16 x 512 x 64 = 524,288 bits each are under the limit and are still five block RAM banks.
    // ONE ADDRESS PER BLOCK, {tile, bank} = tile*16 + bank. A two-digit array indexed from two different words made
    // Vivado hold the memory as registers ([Synth 8-11357]: 65536 registers for sc_mem and each fs copy) and then die;
    // a one-dimensional array with a single write address and a single read address is the shape a block RAM has.
    localparam int unsigned NA = 16 * NT;
    logic [RW-1:0]      fm0 [0:NA-1];
    logic [RW-1:0]      fm1 [0:NA-1];
    logic [RW-1:0]      fm2 [0:NA-1];
    logic [RW-1:0]      fm3 [0:NA-1];
    logic [RW-1:0]      fm4 [0:NA-1];
    logic [SCALE_W-1:0] fs0 [0:NT-1];
    logic [SCALE_W-1:0] fs1 [0:NT-1];
    logic [SCALE_W-1:0] fs2 [0:NT-1];
    logic [SCALE_W-1:0] fs3 [0:NT-1];
    logic [SCALE_W-1:0] fs4 [0:NT-1];
    logic [RW-1:0]      flat_pack;
    always_comb for (int i = 0; i < BLOCK; i++) flat_pack[i*PW +: PW] = wr_block[i];

    // READ REGISTERS: the walk port is registered, one clock of latency, exactly as `forward_seq` assumes.
    logic [RW-1:0]      fl_a_q;
    logic [SCALE_W-1:0] fl_a_s_q;
    logic [RW-1:0]      fl_w_q[4];
    logic [SCALE_W-1:0] fl_w_s_q[4];

    // SIXTEEN BANK ARRAYS, EACH ITS OWN VARIABLE WITH ONE WRITE ADDRESS AND ONE READ ADDRESS. One flat array read by
    // sixteen banks at once (col), four banks (quad) and one bank (row) is four read ports and cannot be a block RAM;
    // Vivado dissolved it into 524,288 bits and failed ([Synth 8-3391]). Only one of the three reads is ever enabled at
    // a time, so they share one read address and one register stage.
    logic [RW-1:0] bkc0  [0:NT-1];
    logic [RW-1:0] bkc1  [0:NT-1];
    logic [RW-1:0] bkc2  [0:NT-1];
    logic [RW-1:0] bkc3  [0:NT-1];
    logic [RW-1:0] bkc4  [0:NT-1];
    logic [RW-1:0] bkc5  [0:NT-1];
    logic [RW-1:0] bkc6  [0:NT-1];
    logic [RW-1:0] bkc7  [0:NT-1];
    logic [RW-1:0] bkc8  [0:NT-1];
    logic [RW-1:0] bkc9  [0:NT-1];
    logic [RW-1:0] bkc10 [0:NT-1];
    logic [RW-1:0] bkc11 [0:NT-1];
    logic [RW-1:0] bkc12 [0:NT-1];
    logic [RW-1:0] bkc13 [0:NT-1];
    logic [RW-1:0] bkc14 [0:NT-1];
    logic [RW-1:0] bkc15 [0:NT-1];
    logic [RW-1:0] bkr0 [0:NT-1];
    logic [RW-1:0] bkr1 [0:NT-1];
    logic [RW-1:0] bkr2 [0:NT-1];
    logic [RW-1:0] bkr3 [0:NT-1];
    logic [RW-1:0] bkr4 [0:NT-1];
    logic [RW-1:0] bkr5 [0:NT-1];
    logic [RW-1:0] bkr6 [0:NT-1];
    logic [RW-1:0] bkr7 [0:NT-1];
    logic [RW-1:0] bkr8 [0:NT-1];
    logic [RW-1:0] bkr9 [0:NT-1];
    logic [RW-1:0] bkr10 [0:NT-1];
    logic [RW-1:0] bkr11 [0:NT-1];
    logic [RW-1:0] bkr12 [0:NT-1];
    logic [RW-1:0] bkr13 [0:NT-1];
    logic [RW-1:0] bkr14 [0:NT-1];
    logic [RW-1:0] bkr15 [0:NT-1];
        logic [RW-1:0] bkq0 [0:NT-1];
    logic [RW-1:0] bkq1 [0:NT-1];
    logic [RW-1:0] bkq2 [0:NT-1];
    logic [RW-1:0] bkq3 [0:NT-1];
    logic [RW-1:0] bkq4 [0:NT-1];
    logic [RW-1:0] bkq5 [0:NT-1];
    logic [RW-1:0] bkq6 [0:NT-1];
    logic [RW-1:0] bkq7 [0:NT-1];
    logic [RW-1:0] bkq8 [0:NT-1];
    logic [RW-1:0] bkq9 [0:NT-1];
    logic [RW-1:0] bkq10 [0:NT-1];
    logic [RW-1:0] bkq11 [0:NT-1];
    logic [RW-1:0] bkq12 [0:NT-1];
    logic [RW-1:0] bkq13 [0:NT-1];
    logic [RW-1:0] bkq14 [0:NT-1];
    logic [RW-1:0] bkq15 [0:NT-1];
    logic [RW-1:0] q_q [16];
    logic [RW-1:0] col_w_q [16];
    logic [RW-1:0] row_word_q;
    logic [TAW-1:0] bk_raddr;
    logic [3:0]  row_bank_q, quad_bank_q[4];
    // THE MIRRORED REGION IS A SECOND COPY OF THE SAME SHAPE, written only when `wr_mir_en` is high.
    logic [BLOCK-1:0] msk_mem [0:NA-1];
    // ONE CODE PER BLOCK: sixteen codes per tile. Sixteen kbit at 1024 tiles, and it is the difference between a block
    // that carries its own scale and a block that borrows a tile's.
    logic [SCALE_W-1:0] scm0 [0:NT-1];
    logic [SCALE_W-1:0] scm1 [0:NT-1];
    logic [SCALE_W-1:0] scm2 [0:NT-1];
    logic [SCALE_W-1:0] scm3 [0:NT-1];
    logic [SCALE_W-1:0] scm4 [0:NT-1];
    logic [SCALE_W-1:0] scm5 [0:NT-1];
    logic [SCALE_W-1:0] scm6 [0:NT-1];
    logic [SCALE_W-1:0] scm7 [0:NT-1];
    logic [SCALE_W-1:0] scm8 [0:NT-1];
    logic [SCALE_W-1:0] scm9 [0:NT-1];
    logic [SCALE_W-1:0] scm10 [0:NT-1];
    logic [SCALE_W-1:0] scm11 [0:NT-1];
    logic [SCALE_W-1:0] scm12 [0:NT-1];
    logic [SCALE_W-1:0] scm13 [0:NT-1];
    logic [SCALE_W-1:0] scm14 [0:NT-1];
    logic [SCALE_W-1:0] scm15 [0:NT-1];   // ONE CODE PER (TILE, BANK): the encoder writes the tile's code to all sixteen, and the store keeps them apart

    logic [3:0]         col_nib_q;
    logic [SCALE_W-1:0] row_sc_q, col_sc_q, quad_sc_q;
    logic [BLOCK-1:0]   row_msk_q;
    logic               row_v_q, col_v_q, quad_v_q;

    // ------------------------------------------------------------------ the write port
    always_ff @(posedge clk) begin
        if (wr_en) begin
            // ONE WORD, ONE WRITE, ONE BANK ENABLED.
            case (wr_bank)
                4'd0: begin bkc0[wr_tile] <= flat_pack; bkr0[wr_tile] <= flat_pack; bkq0[wr_tile] <= flat_pack; end
                4'd1: begin bkc1[wr_tile] <= flat_pack; bkr1[wr_tile] <= flat_pack; bkq1[wr_tile] <= flat_pack; end
                4'd2: begin bkc2[wr_tile] <= flat_pack; bkr2[wr_tile] <= flat_pack; bkq2[wr_tile] <= flat_pack; end
                4'd3: begin bkc3[wr_tile] <= flat_pack; bkr3[wr_tile] <= flat_pack; bkq3[wr_tile] <= flat_pack; end
                4'd4: begin bkc4[wr_tile] <= flat_pack; bkr4[wr_tile] <= flat_pack; bkq4[wr_tile] <= flat_pack; end
                4'd5: begin bkc5[wr_tile] <= flat_pack; bkr5[wr_tile] <= flat_pack; bkq5[wr_tile] <= flat_pack; end
                4'd6: begin bkc6[wr_tile] <= flat_pack; bkr6[wr_tile] <= flat_pack; bkq6[wr_tile] <= flat_pack; end
                4'd7: begin bkc7[wr_tile] <= flat_pack; bkr7[wr_tile] <= flat_pack; bkq7[wr_tile] <= flat_pack; end
                4'd8: begin bkc8[wr_tile] <= flat_pack; bkr8[wr_tile] <= flat_pack; bkq8[wr_tile] <= flat_pack; end
                4'd9: begin bkc9[wr_tile] <= flat_pack; bkr9[wr_tile] <= flat_pack; bkq9[wr_tile] <= flat_pack; end
                4'd10: begin bkc10[wr_tile] <= flat_pack; bkr10[wr_tile] <= flat_pack; bkq10[wr_tile] <= flat_pack; end
                4'd11: begin bkc11[wr_tile] <= flat_pack; bkr11[wr_tile] <= flat_pack; bkq11[wr_tile] <= flat_pack; end
                4'd12: begin bkc12[wr_tile] <= flat_pack; bkr12[wr_tile] <= flat_pack; bkq12[wr_tile] <= flat_pack; end
                4'd13: begin bkc13[wr_tile] <= flat_pack; bkr13[wr_tile] <= flat_pack; bkq13[wr_tile] <= flat_pack; end
                4'd14: begin bkc14[wr_tile] <= flat_pack; bkr14[wr_tile] <= flat_pack; bkq14[wr_tile] <= flat_pack; end
                default: begin bkc15[wr_tile] <= flat_pack; bkr15[wr_tile] <= flat_pack; bkq15[wr_tile] <= flat_pack; end
            endcase
            msk_mem[int'(wr_tile)*16 + int'(wr_bank)] <= wr_msk;
            // EVERY COPY TAKES THE SAME WRITE, so five copies cannot disagree. A pack of the record once, then five
            // assignments: `flat_pack` is combinational and the five writes are the same value.
            fm0[int'(wr_tile)*16 + int'(wr_bank)] <= flat_pack;
            fm1[int'(wr_tile)*16 + int'(wr_bank)] <= flat_pack;
            fm2[int'(wr_tile)*16 + int'(wr_bank)] <= flat_pack;
            fm3[int'(wr_tile)*16 + int'(wr_bank)] <= flat_pack;
            fm4[int'(wr_tile)*16 + int'(wr_bank)] <= flat_pack;
        end
        if (sc_en) begin
            // THE ONE CODE COVERS ALL SIXTEEN BLOCKS. `block_gemm` takes one scale per row and block, and the reference
            // builds it as `np.repeat(atc.T, BLOCK)` — every block of a tile carries the TILE's code. The encoder writes
            // that code ONCE per tile, at `k_q == 0`, so a store that wrote it to one bank left the other fifteen without
            // a scale: measured, dW came back as a subset of the reference (17280 against 43200).
            // ONE CODE COVERS ALL SIXTEEN BANKS (`np.repeat(atc.T, BLOCK)`): the encoder writes it once per tile
            scm0[sc_tile] <= sc_code;
            scm1[sc_tile] <= sc_code;
            scm2[sc_tile] <= sc_code;
            scm3[sc_tile] <= sc_code;
            scm4[sc_tile] <= sc_code;
            scm5[sc_tile] <= sc_code;
            scm6[sc_tile] <= sc_code;
            scm7[sc_tile] <= sc_code;
            scm8[sc_tile] <= sc_code;
            scm9[sc_tile] <= sc_code;
            scm10[sc_tile] <= sc_code;
            scm11[sc_tile] <= sc_code;
            scm12[sc_tile] <= sc_code;
            scm13[sc_tile] <= sc_code;
            scm14[sc_tile] <= sc_code;
            scm15[sc_tile] <= sc_code;
            // THE FLAT COPIES ARE ADDRESSED BY BLOCK, so a copy's scale for flat address `t*16 + b` is the tile's code for
            // bank `b`: the copy takes the write at the SAME bank its payload write will use.
            fs0[int'(sc_tile)] <= sc_code;
            fs1[int'(sc_tile)] <= sc_code;
            fs2[int'(sc_tile)] <= sc_code;
            fs3[int'(sc_tile)] <= sc_code;
            fs4[int'(sc_tile)] <= sc_code;
        end
    end

    // ------------------------------------------------------------------ THREE PORT VIEWS, EACH ITS OWN COPY
    // The feeder reads a row and a quad in the same clock (lane_feeder) and a col and a quad at TWO DIFFERENT TILES
    // in the same clock (da_feeder). So each port has its own copy of the bank arrays: bkr, bkc, bkq. In the walker
    // only the row (mask) and the flat ports are used, and synthesis removes the copies nobody reads.
    always_ff @(posedge clk) begin
        if (clr) begin
            row_v_q     <= 1'b0;
            col_v_q     <= 1'b0;
            quad_v_q    <= 1'b0;
            row_sc_q    <= '0;
            row_msk_q   <= '0;
            col_sc_q    <= '0;
            quad_sc_q   <= '0;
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
                case (row_bank)
                    4'd0: row_word_q <= bkr0[row_tile];
                    4'd1: row_word_q <= bkr1[row_tile];
                    4'd2: row_word_q <= bkr2[row_tile];
                    4'd3: row_word_q <= bkr3[row_tile];
                    4'd4: row_word_q <= bkr4[row_tile];
                    4'd5: row_word_q <= bkr5[row_tile];
                    4'd6: row_word_q <= bkr6[row_tile];
                    4'd7: row_word_q <= bkr7[row_tile];
                    4'd8: row_word_q <= bkr8[row_tile];
                    4'd9: row_word_q <= bkr9[row_tile];
                    4'd10: row_word_q <= bkr10[row_tile];
                    4'd11: row_word_q <= bkr11[row_tile];
                    4'd12: row_word_q <= bkr12[row_tile];
                    4'd13: row_word_q <= bkr13[row_tile];
                    4'd14: row_word_q <= bkr14[row_tile];
                    default: row_word_q <= bkr15[row_tile];
                endcase
                case (row_bank)
                    4'd0: row_sc_q <= scm0[row_tile];
                    4'd1: row_sc_q <= scm1[row_tile];
                    4'd2: row_sc_q <= scm2[row_tile];
                    4'd3: row_sc_q <= scm3[row_tile];
                    4'd4: row_sc_q <= scm4[row_tile];
                    4'd5: row_sc_q <= scm5[row_tile];
                    4'd6: row_sc_q <= scm6[row_tile];
                    4'd7: row_sc_q <= scm7[row_tile];
                    4'd8: row_sc_q <= scm8[row_tile];
                    4'd9: row_sc_q <= scm9[row_tile];
                    4'd10: row_sc_q <= scm10[row_tile];
                    4'd11: row_sc_q <= scm11[row_tile];
                    4'd12: row_sc_q <= scm12[row_tile];
                    4'd13: row_sc_q <= scm13[row_tile];
                    4'd14: row_sc_q <= scm14[row_tile];
                    default: row_sc_q <= scm15[row_tile];
                endcase
                row_msk_q <= msk_mem[int'(row_tile)*16 + int'(row_bank)];
            end
            if (col_en) begin
                col_nib_q <= col_nib;
                case (col_nib)
                    4'd0: col_sc_q <= scm0[col_tile];
                    4'd1: col_sc_q <= scm1[col_tile];
                    4'd2: col_sc_q <= scm2[col_tile];
                    4'd3: col_sc_q <= scm3[col_tile];
                    4'd4: col_sc_q <= scm4[col_tile];
                    4'd5: col_sc_q <= scm5[col_tile];
                    4'd6: col_sc_q <= scm6[col_tile];
                    4'd7: col_sc_q <= scm7[col_tile];
                    4'd8: col_sc_q <= scm8[col_tile];
                    4'd9: col_sc_q <= scm9[col_tile];
                    4'd10: col_sc_q <= scm10[col_tile];
                    4'd11: col_sc_q <= scm11[col_tile];
                    4'd12: col_sc_q <= scm12[col_tile];
                    4'd13: col_sc_q <= scm13[col_tile];
                    4'd14: col_sc_q <= scm14[col_tile];
                    default: col_sc_q <= scm15[col_tile];
                endcase
                col_w_q[0] <= bkc0[col_tile];
                col_w_q[1] <= bkc1[col_tile];
                col_w_q[2] <= bkc2[col_tile];
                col_w_q[3] <= bkc3[col_tile];
                col_w_q[4] <= bkc4[col_tile];
                col_w_q[5] <= bkc5[col_tile];
                col_w_q[6] <= bkc6[col_tile];
                col_w_q[7] <= bkc7[col_tile];
                col_w_q[8] <= bkc8[col_tile];
                col_w_q[9] <= bkc9[col_tile];
                col_w_q[10] <= bkc10[col_tile];
                col_w_q[11] <= bkc11[col_tile];
                col_w_q[12] <= bkc12[col_tile];
                col_w_q[13] <= bkc13[col_tile];
                col_w_q[14] <= bkc14[col_tile];
                col_w_q[15] <= bkc15[col_tile];
            end
            if (quad_en) begin
                for (int l = 0; l < 4; l++) quad_bank_q[l] <= quad_bank[l];
                case (quad_bank[0])
                    4'd0: quad_sc_q <= scm0[quad_tile];
                    4'd1: quad_sc_q <= scm1[quad_tile];
                    4'd2: quad_sc_q <= scm2[quad_tile];
                    4'd3: quad_sc_q <= scm3[quad_tile];
                    4'd4: quad_sc_q <= scm4[quad_tile];
                    4'd5: quad_sc_q <= scm5[quad_tile];
                    4'd6: quad_sc_q <= scm6[quad_tile];
                    4'd7: quad_sc_q <= scm7[quad_tile];
                    4'd8: quad_sc_q <= scm8[quad_tile];
                    4'd9: quad_sc_q <= scm9[quad_tile];
                    4'd10: quad_sc_q <= scm10[quad_tile];
                    4'd11: quad_sc_q <= scm11[quad_tile];
                    4'd12: quad_sc_q <= scm12[quad_tile];
                    4'd13: quad_sc_q <= scm13[quad_tile];
                    4'd14: quad_sc_q <= scm14[quad_tile];
                    default: quad_sc_q <= scm15[quad_tile];
                endcase
                q_q[0] <= bkq0[quad_tile];
                q_q[1] <= bkq1[quad_tile];
                q_q[2] <= bkq2[quad_tile];
                q_q[3] <= bkq3[quad_tile];
                q_q[4] <= bkq4[quad_tile];
                q_q[5] <= bkq5[quad_tile];
                q_q[6] <= bkq6[quad_tile];
                q_q[7] <= bkq7[quad_tile];
                q_q[8] <= bkq8[quad_tile];
                q_q[9] <= bkq9[quad_tile];
                q_q[10] <= bkq10[quad_tile];
                q_q[11] <= bkq11[quad_tile];
                q_q[12] <= bkq12[quad_tile];
                q_q[13] <= bkq13[quad_tile];
                q_q[14] <= bkq14[quad_tile];
                q_q[15] <= bkq15[quad_tile];
            end
        end
    end

    // ------------------------------------------------------------------ unpack the records onto the ports
    always_comb begin
        for (int i = 0; i < BLOCK; i++) row_block[i]  = row_word_q[i*PW +: PW];
        for (int b = 0; b < BLOCK; b++) col_block[b]  = col_w_q[b][int'(col_nib_q)*PW +: PW];
        for (int l = 0; l < 4; l++)
            for (int i = 0; i < BLOCK; i++) quad_vec[l][i] = q_q[quad_bank_q[l]][i*PW +: PW];
    end

    assign row_scale = row_sc_q;
    assign row_msk   = row_msk_q;
    assign col_scale = col_sc_q;
    assign row_valid  = row_v_q;
    assign col_valid  = col_v_q;
    assign quad_scale = quad_sc_q;
    assign quad_valid = quad_v_q;

    // ---- THE FLAT WALK PORT. `{tile, bank}` arrives as one number and leaves as tile = addr[TAW+3:4], bank = addr[3:0].
    always_ff @(posedge clk) begin
        if (clr) begin
            fl_a_q   <= '0;
            fl_a_s_q <= '0;
            for (int l = 0; l < 4; l++) begin
                fl_w_q[l]   <= '0;
                fl_w_s_q[l] <= '0;
            end
        end else if (fl_en) begin
            fl_a_q   <= fm0[fl_addr_a[TAW+3:0]];
            fl_a_s_q <= fs0[fl_addr_a[TAW+3:4]];
            fl_w_q[0] <= fm1[fl_addr_w[0][TAW+3:0]];
            fl_w_q[1] <= fm2[fl_addr_w[1][TAW+3:0]];
            fl_w_q[2] <= fm3[fl_addr_w[2][TAW+3:0]];
            fl_w_q[3] <= fm4[fl_addr_w[3][TAW+3:0]];
            fl_w_s_q[0] <= fs1[fl_addr_w[0][TAW+3:4]];
            fl_w_s_q[1] <= fs2[fl_addr_w[1][TAW+3:4]];
            fl_w_s_q[2] <= fs3[fl_addr_w[2][TAW+3:4]];
            fl_w_s_q[3] <= fs4[fl_addr_w[3][TAW+3:4]];
        end
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++) fl_blk_a[i] = payload_t'(fl_a_q[i*PW +: PW]);
        for (int l = 0; l < 4; l++) begin
            for (int i = 0; i < BLOCK; i++) fl_blk_w[l][i] = payload_t'(fl_w_q[l][i*PW +: PW]);
        end
    end
    assign fl_sc_a   = scale_t'(fl_a_s_q);
    for (genvar g = 0; g < 4; g++) begin : g_fl_sc
        assign fl_sc_w[g] = scale_t'(fl_w_s_q[g]);
    end

endmodule
