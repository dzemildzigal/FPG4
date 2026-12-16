// desc_ram.sv
//
// One building block: where the per layer configuration lives. Eight entries of ninety six bits, one write port
// from the register file, one read port addressed by the layer the walk is on.
//
// WHY THIS IS NOT A BLOCK RAM. Eight entries of ninety six bits is seven hundred and sixty eight bits. The smallest
// block RAM tile on this part holds eighteen thousand bits. One entry table in a block RAM therefore throws away
// ninety nine point six per cent of a tile, and the part has one hundred and forty tiles, every one of which Dzemo
// wants for weights, activations and stream windows. Distributed RAM spends one lookup table for one bit of storage
// at this depth, so the same table costs ninety six LUT6 and NO tile at all. Measured numbers and the other two forms
// are in docs/rtl-plan.md section 5.62.
//
// WHY THE READ IS COMBINATIONAL. Block RAM always needs a clock on its read. Distributed RAM does not, so the entry for
// the layer whose turn it is appears on `q` in the same clock the address is presented. That is what lets the walk
// latch the whole entry into its run registers in one clock at a layer boundary, with one level of logic between the
// layer counter and those registers.
//
// WHY THREE BANKS AND NOT ONE NINETY SIX BIT ARRAY. A write carries thirty two bits, and a write to a slice of a wide
// word is a read, a merge and a write back. Three banks of thirty two bits each take a whole word at a time, which is
// the shape that infers distributed RAM. One bank per word also means a write to word 0 cannot disturb word 2.
//
// WHY THERE IS NO RESET. This is configuration, and configuration that a clear signal can erase is a trap: the
// processing system clears the engine between runs, and every clear would then silently wipe the model. Distributed
// RAM has no reset in the hardware either. In simulation an entry that was never written reads X, which is the honest
// answer and which no bench can mistake for a value.
`timescale 1ns/1ps

module desc_ram
  import fpg4_pkg::*;
#(
    // THE ENTRY COUNT IS A PARAMETER AND IT IS THE ONLY COST DRIVER. One entry is ninety six bits, one bit is one
    // LUT6, so eight entries cost ninety six LUT6, four cost forty eight, and three, which is all 784-16-16-10 needs,
    // cost thirty six.
    parameter int unsigned ENTRIES = DESC_ENTRIES
)(
    input  logic       clk,

    // ------------------------------------------------------------------ the write port, driven by the register file
    input  logic       we,          // one clock wide, and the register file makes it one clock wide
    input  logic [3:0] wr_layer,    // which entry. Bits above the entry count are dropped, see LAW below
    input  logic [1:0] wr_word,     // which of the three words: 0, 1 or 2. The fourth value writes nothing
    input  logic [31:0] wr_data,    // the word itself. Byte strobes are not carried: a descriptor word is written whole

    // ------------------------------------------------------------------ the read port, addressed by the walk
    input  logic [3:0] rd_layer,    // the layer the walk is on, which is also the entry number
    output desc_t      q,           // the whole entry, in the field order the package declares

    // ------------------------------------------------------------------ the next layer's point
    // THE REQUANTISATION BETWEEN LAYERS NEEDS THE NEXT LAYER'S POINT. It is a right shift by the difference, and the
    // encoder masks those low bits off the value before it quantises. Only the nine point bits are needed, so this port
    // has its own small distributed array and not a second copy of the whole entry: a read bit costs one lookup table at
    // this depth, so nine bits are nine lookup tables, against ninety six for a second full port.
    input  logic [3:0]        rd_layer_n,
    output logic signed [8:0] p_next
);

    // THE ADDRESS WIDTH IS THE ENTRY COUNT, NOT FOUR. `wr_layer` arrives at four bits because the register map and the
    // read back word are four bits wide. Truncating here rather than comparing here means a stray write cannot land
    // outside the table, and it costs no logic at all.
    localparam int unsigned LAW = (ENTRIES > 1) ? $clog2(ENTRIES) : 1;

    // ONE BANK PER WORD. `ram_style` is spelled out because the tool is free to build registers instead, and a
    // register file of this shape is five hundred and twelve flops where ninety six lookup tables do the same job.
    // If a later build reports no `LUT as Memory`, synthesis ignored this line and the cost moved; the report says
    // which form it took, so the change is never invisible.
    (* ram_style = "distributed" *) logic [31:0] bank0[ENTRIES];
    (* ram_style = "distributed" *) logic [31:0] bank1[ENTRIES];
    (* ram_style = "distributed" *) logic [31:0] bank2[ENTRIES];

    // THE POINT FIELD OF WORD ONE, NINE BITS WIDE, in its own small array for the next-layer read port.
    (* ram_style = "distributed" *) logic signed [8:0] pe_mem[ENTRIES];

    always_ff @(posedge clk) begin
        if (we) begin
            if (wr_word == 2'd0) bank0[wr_layer[LAW-1:0]] <= wr_data;
            if (wr_word == 2'd1) begin
                bank1[wr_layer[LAW-1:0]]  <= wr_data;
                pe_mem[wr_layer[LAW-1:0]] <= signed'(wr_data[30:22]);
            end
            if (wr_word == 2'd2) bank2[wr_layer[LAW-1:0]] <= wr_data;
        end
    end

    // WORD 2 IS THE TOP THIRTY TWO BITS, because the package puts `ac_stride`, `bias_base` and `enc_base` first.
    assign q = desc_t'({bank2[rd_layer[LAW-1:0]],
                        bank1[rd_layer[LAW-1:0]],
                        bank0[rd_layer[LAW-1:0]]});
    assign p_next = pe_mem[rd_layer_n[LAW-1:0]];

endmodule
