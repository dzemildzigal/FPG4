// grad_window.sv
//
// THE OPERAND WINDOW. A layer's input integers sit here while the encoder reads them.
//
// ONE IMAGE, ONE MEMORY. The window holds sixteen images of a block of positions. The old shape packed sixteen
// images into one 640-bit word, so every single-value write paid a 640-bit read-modify-write mux and every column
// read paid a 640-bit row/column output mux. Both muxes cost about 1,300 LUT for no arithmetic. Here each image owns
// its own forty-bit memory. A write goes straight into one memory selected by `wr_img`, and a column read returns
// sixteen independent memory outputs with no selection. These are simple dual-port BRAM shapes, so the memory stays
// in block RAM and the LUTs go away.
//
// TWO READ ORIENTATIONS, TWO PORTS:
//   column mode (`tr_en = 0`): one position, sixteen images, answered one clock after the request on `col_vec`.
//   row mode (`tr_en = 1`): sixteen positions of one image, a sixteen-clock sweep, answered on `row_vec` and held
//   on `row_valid` until the next row request. The image is selected once per sweep from the sixteen memory
//   outputs; no column output mux exists in this module. The consumer selects the port it needs.
//
// Copyright 2026 FPG4 project
`timescale 1ns/1ps

module grad_window
  import fpg4_pkg::*;
#(
    parameter int unsigned N   = 64,      // values per image
    parameter int unsigned DW  = 40,      // bits per value, signed
    parameter int unsigned AW  = 6,       // log2 of N, the position width
    parameter int unsigned NB  = 1,       // how many groups of sixteen images the window holds
    parameter int unsigned BAW = 1        // log2 of NB, the block index width
)(
    input  logic                     clk,
    input  logic                     clr,

    // WRITE: one value of one image. Sixteen images of N values are N*16 clocks.
    input  logic                     wr_en,
    input  logic [BAW-1:0]           wr_blk,
    input  logic [3:0]               wr_img,
    input  logic [AW-1:0]            wr_pos,
    input  logic signed [DW-1:0]     wr_val,

    // COLUMN READ: one record, sixteen images, one clock of latency.
    input  logic                     col_en,
    input  logic [BAW-1:0]           col_blk,
    input  logic [AW-1:0]            col_pos,
    output logic signed [DW-1:0]     col_vec[16],
    output logic                     col_valid,

    // ROW READ: the record is a ROW of the block, sixteen positions of one image.
    input  logic                     tr_en,
    output logic signed [DW-1:0]     row_vec[16],
    output logic                     row_valid
);

    localparam int unsigned NWORD = NB * N;   // one word per (block, position)
    localparam int unsigned IW    = BAW + AW; // the word index width

    logic [IW-1:0] wr_addr, col_addr, row_addr, raddr;

    // THE FILL WRITES DIRECTLY. Each memory has its own write enable, and no read-modify-write path exists.
    assign wr_addr  = IW'(wr_blk) * IW'(N) + IW'(wr_pos);
    assign col_addr = IW'(col_blk) * IW'(N) + IW'(col_pos);

    // ------------------------------------------------------------------ the row sweep state
    logic             tr_busy;      // a row sweep is running
    logic [3:0]       tr_i;         // the position being read this clock
    logic [3:0]       tr_img_q;     // the image whose row is wanted
    logic [BAW-1:0]   tr_blk_q;
    logic             tr_iss_v;     // a sweep read was issued last clock
    logic [3:0]       tr_iss_slot;
    logic             tr_served;    // this address has been answered; wait for the request to end
    logic [1:0]       tr_low;       // how many consecutive clocks the request has been low
    logic             tr_v_q;       // the row record is ready and held
    logic signed [DW-1:0] tr_acc [16];

    assign row_addr = IW'(tr_blk_q) * IW'(N) + IW'(tr_i);
    assign raddr    = tr_busy ? row_addr : col_addr;

    // SIXTEEN IMAGE MEMORIES. Each one is a simple dual-port RAM: one write address and one read address.
    // The read data is registered inside the same always_ff so Vivado infers block RAM.
    //
    // KEEP THE FULL FORTY BITS IN BLOCK RAM. Splitting off the low four bits to distributed RAM (to map each image
    // into one RAMB18) added 768 LUT of distributed memory plus logic and cost more LUT than the device can spare at
    // LANES=64. The explicit attribute keeps all sixteen 512 x 40 memories in RAMB36 tiles instead of letting the
    // synthesiser spill four of them to distributed RAM.
    logic signed [DW-1:0] rdata [16];
    generate
        for (genvar g = 0; g < 16; g++) begin : g_img
            (* ram_style = "block" *) logic [DW-1:0] mem [0:NWORD-1];
            logic [DW-1:0] r_q;
            always_ff @(posedge clk) begin
                if (wr_en && (wr_img == 4'(g))) mem[wr_addr] <= wr_val;
                r_q <= mem[raddr];
            end
            assign rdata[g] = $signed(r_q);
        end
    endgenerate

    // THE COLUMN READ IS ONE CLOCK BEHIND ITS ASK, and needs no selection.
    logic col_rd;
    always_ff @(posedge clk) begin
        if (clr) col_rd <= 1'b0;
        else     col_rd <= col_en && !tr_en;
    end

    always_comb begin
        for (int m = 0; m < 16; m++) col_vec[m] = rdata[m];
    end
    assign col_valid = col_rd;

    // ------------------------------------------------------------------ the row sweep
    logic             tr_req;
    logic signed [DW-1:0] tr_sel;
    assign tr_req = col_en && tr_en;

    // ONE IMAGE SELECTION PER SWEEP, NOT A WIDE OUTPUT MUX. The selected memory output is copied into the slot
    // of the position that was read on the previous clock.
    always_comb begin
        tr_sel = rdata[tr_img_q];
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            tr_busy     <= 1'b0;
            tr_i        <= '0;
            tr_img_q    <= '0;
            tr_blk_q    <= '0;
            tr_iss_v    <= 1'b0;
            tr_iss_slot <= '0;
            tr_served   <= 1'b0;
            tr_low      <= '0;
            tr_v_q      <= 1'b0;
            for (int m = 0; m < 16; m++) tr_acc[m] <= '0;
        end else begin
            tr_iss_v <= 1'b0;

            if (tr_iss_v) tr_acc[tr_iss_slot] <= tr_sel;
            if (tr_iss_v && (tr_iss_slot == 4'd15)) tr_v_q <= 1'b1;

            if (!tr_req && !tr_busy) tr_low <= (tr_low == 2'd2) ? 2'd2 : tr_low + 2'd1;
            else                     tr_low <= '0;
            if (tr_low == 2'd2) tr_served <= 1'b0;

            if (tr_req && !tr_busy && (!tr_served || (tr_blk_q != col_blk) || (tr_img_q != col_pos[3:0]))) begin
                tr_busy   <= 1'b1;
                tr_served <= 1'b1;
                tr_blk_q  <= col_blk;
                tr_img_q  <= col_pos[3:0];
                tr_i      <= 4'd0;
                tr_v_q    <= 1'b0;
            end else if (tr_busy) begin
                tr_iss_v    <= 1'b1;
                tr_iss_slot <= tr_i;
                if (tr_i == 4'd15) tr_busy <= 1'b0;
                else               tr_i    <= tr_i + 4'd1;
            end
        end
    end

    always_comb begin
        for (int m = 0; m < 16; m++) row_vec[m] = tr_acc[m];
    end
    assign row_valid = tr_v_q;

endmodule
