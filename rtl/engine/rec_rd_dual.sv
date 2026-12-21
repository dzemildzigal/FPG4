`timescale 1ns/1ps
// rec_rd_dual: two record read masters, two words per clock aggregate read capacity.
//
// The record set starts at `base_addr` with byte stride `stride`. Channel 0 reads the even
// records (0, 2, 4, ...) and channel 1 reads the odd records (1, 3, 5, ...). Each channel
// has its own four-slot block-RAM prefetch buffer and its own AXI4 read master. The consumer
// reads one 64-bit word per clock from each channel: aggregate output is 128 bits per clock.
//
// The two channels preserve the record order of their own parity stream. `done` pulses after
// both channels have delivered all records.

module rec_rd_dual #(
    parameter int unsigned NWORD     = 32,
    parameter int unsigned AXI_AW    = 32,
    parameter int unsigned NSLOT     = 4,
    parameter int unsigned MAX_BURST = 64,
    parameter int unsigned MAX_OUT   = 8
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [AXI_AW-1:0]    base_addr,
    input  logic [AXI_AW-1:0]    stride,
    input  logic [31:0]          nrec,

    // channel 0 consumer
    input  logic [$clog2(NWORD)-1:0] rd_idx0,
    output logic [63:0]          rd_data0,
    output logic                 rec_valid0,
    input  logic                 take0,

    // channel 1 consumer
    input  logic [$clog2(NWORD)-1:0] rd_idx1,
    output logic [63:0]          rd_data1,
    output logic                 rec_valid1,
    input  logic                 take1,

    output logic                 busy,
    output logic                 done,
    output logic                 err,
    output logic [31:0]          beats,
    output logic [31:0]          bursts,

    // channel 0 AXI master
    output logic [AXI_AW-1:0]    m_axi0_araddr,
    output logic [7:0]           m_axi0_arlen,
    output logic [2:0]           m_axi0_arsize,
    output logic [1:0]           m_axi0_arburst,
    output logic                 m_axi0_arlock,
    output logic [3:0]           m_axi0_arcache,
    output logic [2:0]           m_axi0_arprot,
    output logic [3:0]           m_axi0_arqos,
    output logic [3:0]           m_axi0_arregion,
    output logic                 m_axi0_arvalid,
    input  logic                 m_axi0_arready,
    input  logic [63:0]          m_axi0_rdata,
    input  logic [1:0]           m_axi0_rresp,
    input  logic                 m_axi0_rlast,
    input  logic                 m_axi0_rvalid,
    output logic                 m_axi0_rready,

    // channel 1 AXI master
    output logic [AXI_AW-1:0]    m_axi1_araddr,
    output logic [7:0]           m_axi1_arlen,
    output logic [2:0]           m_axi1_arsize,
    output logic [1:0]           m_axi1_arburst,
    output logic                 m_axi1_arlock,
    output logic [3:0]           m_axi1_arcache,
    output logic [2:0]           m_axi1_arprot,
    output logic [3:0]           m_axi1_arqos,
    output logic [3:0]           m_axi1_arregion,
    output logic                 m_axi1_arvalid,
    input  logic                 m_axi1_arready,
    input  logic [63:0]          m_axi1_rdata,
    input  logic [1:0]           m_axi1_rresp,
    input  logic                 m_axi1_rlast,
    input  logic                 m_axi1_rvalid,
    output logic                 m_axi1_rready
);

    logic [31:0] n_even, n_odd;
    logic [AXI_AW-1:0] stride2;
    logic start_i;
    logic done0, done1, err0, err1, busy0, busy1;
    logic [31:0] beats0, beats1, bursts0, bursts1;

    logic run_q, fin0_q, fin1_q, done_q;

    assign n_even = (nrec + 32'd1) >> 1;
    assign n_odd  = nrec >> 1;
    assign stride2 = AXI_AW'({stride[AXI_AW-2:0], 1'b0});

    assign start_i = start && !run_q;
    assign busy = busy0 || busy1 || run_q;
    assign done = done_q;
    assign err  = err0 || err1;
    assign beats = beats0 + beats1;
    assign bursts = bursts0 + bursts1;

    always_ff @(posedge clk) begin
        if (clr) begin
            run_q  <= 1'b0;
            fin0_q <= 1'b0;
            fin1_q <= 1'b0;
            done_q <= 1'b0;
        end else begin
            done_q <= 1'b0;
            if (start_i) begin
                run_q  <= 1'b1;
                fin0_q <= 1'b0;
                fin1_q <= 1'b0;
            end else if (run_q) begin
                if (done0) fin0_q <= 1'b1;
                if (done1) fin1_q <= 1'b1;
                if ((fin0_q || done0) && (fin1_q || done1)) begin
                    done_q <= 1'b1;
                    run_q  <= 1'b0;
                    fin0_q <= 1'b0;
                    fin1_q <= 1'b0;
                end
            end
        end
    end

    rec_axi_rd #(
        .NWORD(NWORD), .AXI_AW(AXI_AW), .NSLOT(NSLOT), .MAX_BURST(MAX_BURST), .MAX_OUT(MAX_OUT)
    ) u_rd0 (
        .clk(clk), .clr(clr), .start(start_i),
        .base_addr(base_addr), .stride(stride2), .nrec(n_even),
        .rd_idx(rd_idx0), .rd_data(rd_data0), .rec_valid(rec_valid0), .take(take0),
        .busy(busy0), .done(done0), .err(err0), .beats(beats0), .bursts(bursts0),
        .m_axi_araddr(m_axi0_araddr), .m_axi_arlen(m_axi0_arlen), .m_axi_arsize(m_axi0_arsize),
        .m_axi_arburst(m_axi0_arburst), .m_axi_arlock(m_axi0_arlock), .m_axi_arcache(m_axi0_arcache),
        .m_axi_arprot(m_axi0_arprot), .m_axi_arqos(m_axi0_arqos), .m_axi_arregion(m_axi0_arregion),
        .m_axi_arvalid(m_axi0_arvalid), .m_axi_arready(m_axi0_arready),
        .m_axi_rdata(m_axi0_rdata), .m_axi_rresp(m_axi0_rresp), .m_axi_rlast(m_axi0_rlast),
        .m_axi_rvalid(m_axi0_rvalid), .m_axi_rready(m_axi0_rready));

    rec_axi_rd #(
        .NWORD(NWORD), .AXI_AW(AXI_AW), .NSLOT(NSLOT), .MAX_BURST(MAX_BURST), .MAX_OUT(MAX_OUT)
    ) u_rd1 (
        .clk(clk), .clr(clr), .start(start_i),
        .base_addr(base_addr + stride), .stride(stride2), .nrec(n_odd),
        .rd_idx(rd_idx1), .rd_data(rd_data1), .rec_valid(rec_valid1), .take(take1),
        .busy(busy1), .done(done1), .err(err1), .beats(beats1), .bursts(bursts1),
        .m_axi_araddr(m_axi1_araddr), .m_axi_arlen(m_axi1_arlen), .m_axi_arsize(m_axi1_arsize),
        .m_axi_arburst(m_axi1_arburst), .m_axi_arlock(m_axi1_arlock), .m_axi_arcache(m_axi1_arcache),
        .m_axi_arprot(m_axi1_arprot), .m_axi_arqos(m_axi1_arqos), .m_axi_arregion(m_axi1_arregion),
        .m_axi_arvalid(m_axi1_arvalid), .m_axi_arready(m_axi1_arready),
        .m_axi_rdata(m_axi1_rdata), .m_axi_rresp(m_axi1_rresp), .m_axi_rlast(m_axi1_rlast),
        .m_axi_rvalid(m_axi1_rvalid), .m_axi_rready(m_axi1_rready));

endmodule
