`timescale 1ns/1ps

// tr_regs: the window the host writes, and the arrays the training sequencer reads.
//
// WHY A REGISTER WINDOW AND NOT A DECODED FIELD LIST. `train_step` takes twelve descriptor fields per layer as ARRAYS —
// `p_a[NLAYER]`, `n_img[NLAYER]`, `rec_base[NLAYER]` and nine more — plus two offsets and twelve optimizer fields per layer.
// A host cannot write a port; it writes an address. So every field gets a word, the layer is part of the address, and the
// arrays the sequencer sees are the outputs of this file.
//
// THE ADDRESS IS (layer, field), and layer nought's field nought is the control word: the layer count in its low bits and the
// mode bit at bit eight. A host that has written nothing reads back a layer count of zero, and the sequencer refuses to start.
//
// A LIMIT IS COMPARED AS AN INTEGER, NOT THROUGH A CAST OF ITS OWN WIDTH. `NLW'(NLAYER)` with one bit of layer address is
// `1'(2)`, which is nought, and every write was rejected by `wa_lay < 0` (fault 200).
//
// THE WIDTHS ARE THE SEQUENCER'S, not this file's: nine bits for a point, sixteen for a count or a base, thirty two for a
// record address. A host that writes a wide value into a narrow field loses the top bits HERE, once, where the register is,
// rather than at the seven places the field is used.

module tr_regs
  import fpg4_pkg::*;
  #(
    parameter int unsigned NLAYER = 2,
    parameter int unsigned NLW    = 2,          // bits to address a layer
    parameter int unsigned PW     = 7,
    parameter int unsigned RAW    = 32
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 wr_en,
    input  logic [NLW+4:0]       wr_addr,        // {layer, field}, FIVE bits of field: there are thirty two
    input  logic [31:0]          wr_data,
    input  logic                 rd_en,
    input  logic [NLW+4:0]       rd_addr,
    output logic [31:0]          rd_data,
    output logic [31:0]          rd_valid,

    output logic [NLW:0]         nlayer,
    output logic                 mode,
    output logic [NLAYER-1:0]    rot,

    output logic signed [8:0]    p_a[NLAYER], p_z[NLAYER], p_w[NLAYER], p_g_dw[NLAYER], p_g_da[NLAYER],
    output logic [15:0]          n_img[NLAYER], n_feat[NLAYER], n_cls[NLAYER],
    output logic [15:0]          nb_a[NLAYER], ng_a[NLAYER], ng_w[NLAYER],
    output logic [15:0]          base_a[NLAYER], base_z[NLAYER], base_w[NLAYER],
    output logic [RAW-1:0]       rec_base[NLAYER], rec_stride[NLAYER],
    output logic [15:0]          nrec_w[NLAYER], nrec_a[NLAYER],
    output logic [15:0]          goff_w, goff_a,
    output logic [31:0]          opt_nblk_w[NLAYER], opt_nblk_b[NLAYER],
    output logic [PW-1:0]        opt_P_w[NLAYER], opt_P_b[NLAYER], opt_pg_w[NLAYER], opt_pg_b[NLAYER],
    output logic signed [47:0]   opt_ct_w[NLAYER], opt_ct_b[NLAYER], opt_at_w[NLAYER], opt_at_b[NLAYER]
);

    // FIELD NAMES, one number per word. The list is the sequencer's port list in order, so a reader can check one against the
    // other line by line; a field added here and not there is a field the sequencer never sees, which is why the bench reads
    // back every word it writes.
    localparam int F_NLAYER = 0,  F_MODE  = 1,  F_P_A  = 2,  F_P_Z   = 3,  F_P_W   = 4,
                   F_PGDW   = 5,  F_PGDA  = 6,  F_NIMG = 7,  F_NFEAT = 8,  F_NCLS  = 9,
                   F_NBA    = 10, F_NGA   = 11, F_NGW  = 12, F_BASA  = 13, F_BASZ  = 14,
                   F_BASW   = 15, F_RECB  = 16, F_RECS = 17, F_NRW   = 18, F_NRA   = 19,
                   F_GOFFW  = 20, F_GOFFA = 21, F_ONBW = 22, F_ONBB  = 23, F_OPW   = 24,
                   F_OPB    = 25, F_OPGW  = 26, F_OPGB = 27, F_OCTW  = 28, F_OCTB  = 29,
                   F_OATW   = 30, F_OATB  = 31;

    logic [31:0] regs [NLAYER][32];

    // THE HOST READBACK LIVES IN A SMALL DISTRIBUTED RAM. The live register bank is an array of individual words
    // because the sequencer reads many fields in parallel every clock. Feeding the host read from that same bank
    // put a 64-to-1, 32-bit mux (611 LUT) in front of `rd_data`. A mirror memory written on the same clock as the
    // live register answers the host read with a distributed RAM read instead. `seen` supplies the zero that the
    // reset bank would show for a word the host has not written yet, without resetting the RAM itself.
    localparam int unsigned NR = NLAYER * 32;
    (* ram_style = "distributed" *) logic [31:0] rd_mem [0:NR-1];
    logic [NR-1:0] seen;
    logic [NLW-1:0] wa_lay, ra_lay;
    assign wa_lay = wr_addr[NLW+4:5];
    assign ra_lay = rd_addr[NLW+4:5];
    logic [NLW+4:0] widx, ridx;
    assign widx = wr_addr;
    assign ridx = {ra_lay, rd_addr[4:0]};

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int l = 0; l < NLAYER; l++)
                for (int f = 0; f < 32; f++) regs[l][f] <= '0;
            seen  <= '0;
            nlayer <= '0;
            mode   <= 1'b0;
            rot    <= '0;
        end else if (wr_en && (wr_addr[4:0] != 4'(F_NLAYER)) && (int'(wa_lay) < NLAYER)) begin
            regs[wa_lay][wr_addr[4:0]] <= wr_data;
            rd_mem[widx] <= wr_data;
            seen[widx] <= 1'b1;
        end else if (wr_en && (wr_addr[4:0] == 4'(F_NLAYER))) begin
            nlayer <= NLW'(wr_data);
            mode   <= wr_data[8];
            rot    <= wr_data[9 +: NLAYER];
        end
    end

    // THE FIELD IS FIVE BITS AND THE LAYER IS ABOVE IT. Four bits of field and a layer at bit four made field sixteen and
    // layer one the same address, so every write past fifteen landed on a field the host never named (fault 199).
    logic [31:0] rd_reg;
    always_comb begin
        rd_reg = 32'd0;
        if ((int'(ra_lay) < NLAYER) && (rd_addr[4:0] != 5'd0))
            rd_reg = seen[ridx] ? rd_mem[ridx] : 32'd0;
    end
    assign rd_data  = (rd_addr[4:0] == 5'd0) ? {23'd0, mode, 4'd0, nlayer} : rd_reg;
    assign rd_valid = rd_en;

    // THE ARRAYS, one line each, sliced at the sequencer's own width.
    always_comb begin
        for (int l = 0; l < NLAYER; l++) begin
            p_a[l]      = 9'(regs[l][F_P_A]);
            p_z[l]      = 9'(regs[l][F_P_Z]);
            p_w[l]      = 9'(regs[l][F_P_W]);
            p_g_dw[l]   = 9'(regs[l][F_PGDW]);
            p_g_da[l]   = 9'(regs[l][F_PGDA]);
            n_img[l]    = 16'(regs[l][F_NIMG]);
            n_feat[l]   = 16'(regs[l][F_NFEAT]);
            n_cls[l]    = 16'(regs[l][F_NCLS]);
            nb_a[l]     = 16'(regs[l][F_NBA]);
            ng_a[l]     = 16'(regs[l][F_NGA]);
            ng_w[l]     = 16'(regs[l][F_NGW]);
            base_a[l]   = 16'(regs[l][F_BASA]);
            base_z[l]   = 16'(regs[l][F_BASZ]);
            base_w[l]   = 16'(regs[l][F_BASW]);
            rec_base[l] = RAW'(regs[l][F_RECB]);
            rec_stride[l] = RAW'(regs[l][F_RECS]);
            nrec_w[l]   = 16'(regs[l][F_NRW]);
            nrec_a[l]   = 16'(regs[l][F_NRA]);
            opt_nblk_w[l] = regs[l][F_ONBW];
            opt_nblk_b[l] = regs[l][F_ONBB];
            opt_P_w[l]  = PW'(regs[l][F_OPW]);
            opt_P_b[l]  = PW'(regs[l][F_OPB]);
            opt_pg_w[l] = PW'(regs[l][F_OPGW]);
            opt_pg_b[l] = PW'(regs[l][F_OPGB]);
            opt_ct_w[l] = 48'($signed(regs[l][F_OCTW]));
            opt_ct_b[l] = 48'($signed(regs[l][F_OCTB]));
            opt_at_w[l] = 48'($signed(regs[l][F_OATW]));
            opt_at_b[l] = 48'($signed(regs[l][F_OATB]));
        end
    end

    // THE TWO OFFSETS ARE LAYER NOUGHT'S WORDS, because they are the same for every layer: one layout, two gradients.
    assign goff_w = 16'(regs[0][F_GOFFW]);
    assign goff_a = 16'(regs[0][F_GOFFA]);

endmodule
