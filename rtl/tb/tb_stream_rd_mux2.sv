`timescale 1ns/1ps
// tb_stream_rd_mux2: two logical read masters share one physical read port.

module stream_rd_mux2_slave (
    input  logic        clk,
    input  logic        clr,
    output logic        arready,
    input  logic        arvalid,
    input  logic [31:0] araddr,
    input  logic [7:0]  arlen,
    output logic [63:0] rdata,
    output logic [1:0]  rresp,
    output logic        rlast,
    output logic        rvalid,
    input  logic        rready
);
    logic active;
    logic [31:0] addr_q;
    logic [7:0] len_q, beat_q;

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    assign arready = !active;
    assign rvalid  = active;
    assign rdata   = mword(addr_q + (32'(beat_q) << 3));
    assign rresp   = 2'b00;
    assign rlast   = active && (beat_q == len_q);

    always @(posedge clk) begin
        if (clr) begin
            active <= 1'b0; addr_q <= 0; len_q <= 0; beat_q <= 0;
        end else begin
            if (arvalid && arready) begin
                active <= 1'b1;
                addr_q <= araddr;
                len_q  <= arlen;
                beat_q <= 8'd0;
            end
            if (rvalid && rready) begin
                if (rlast) begin
                    active <= 1'b0;
                    beat_q <= 8'd0;
                end else begin
                    beat_q <= beat_q + 8'd1;
                end
            end
        end
    end
endmodule

module tb_stream_rd_mux2;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic sel = 1'b0;

    logic a_arvalid = 0, a_arready, a_rlast, a_rvalid, a_rready = 0;
    logic [31:0] a_araddr = 0;
    logic [7:0] a_arlen = 0;
    logic [2:0] a_arsize = 3'b011;
    logic [1:0] a_arburst = 2'b01;
    logic a_arlock = 0;
    logic [3:0] a_arcache = 4'b0011;
    logic [2:0] a_arprot = 0;
    logic [3:0] a_arqos = 0, a_arregion = 0;
    logic [63:0] a_rdata;
    logic [1:0] a_rresp;

    logic b_arvalid = 0, b_arready, b_rlast, b_rvalid, b_rready = 0;
    logic [31:0] b_araddr = 0;
    logic [7:0] b_arlen = 0;
    logic [2:0] b_arsize = 3'b011;
    logic [1:0] b_arburst = 2'b01;
    logic b_arlock = 0;
    logic [3:0] b_arcache = 4'b0011;
    logic [2:0] b_arprot = 0;
    logic [3:0] b_arqos = 0, b_arregion = 0;
    logic [63:0] b_rdata;
    logic [1:0] b_rresp;

    logic [31:0] m_araddr;
    logic [7:0] m_arlen;
    logic [2:0] m_arsize;
    logic [1:0] m_arburst;
    logic m_arlock;
    logic [3:0] m_arcache;
    logic [2:0] m_arprot;
    logic [3:0] m_arqos, m_arregion;
    logic m_arvalid, m_arready;
    logic [63:0] m_rdata;
    logic [1:0] m_rresp;
    logic m_rlast, m_rvalid, m_rready;

    stream_rd_mux2 #(.AXI_AW(32)) dut (
        .sel(sel),
        .a_arvalid(a_arvalid), .a_arready(a_arready), .a_araddr(a_araddr), .a_arlen(a_arlen),
        .a_arsize(a_arsize), .a_arburst(a_arburst), .a_arlock(a_arlock), .a_arcache(a_arcache),
        .a_arprot(a_arprot), .a_arqos(a_arqos), .a_arregion(a_arregion),
        .a_rdata(a_rdata), .a_rresp(a_rresp), .a_rlast(a_rlast), .a_rvalid(a_rvalid), .a_rready(a_rready),
        .b_arvalid(b_arvalid), .b_arready(b_arready), .b_araddr(b_araddr), .b_arlen(b_arlen),
        .b_arsize(b_arsize), .b_arburst(b_arburst), .b_arlock(b_arlock), .b_arcache(b_arcache),
        .b_arprot(b_arprot), .b_arqos(b_arqos), .b_arregion(b_arregion),
        .b_rdata(b_rdata), .b_rresp(b_rresp), .b_rlast(b_rlast), .b_rvalid(b_rvalid), .b_rready(b_rready),
        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
        .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache),
        .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos), .m_axi_arregion(m_arregion),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
        .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast),
        .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready));

    stream_rd_mux2_slave u_s (
        .clk(clk), .clr(clr), .arready(m_arready), .arvalid(m_arvalid), .araddr(m_araddr),
        .arlen(m_arlen), .rdata(m_rdata), .rresp(m_rresp), .rlast(m_rlast),
        .rvalid(m_rvalid), .rready(m_rready));

    function automatic logic [63:0] mword(input logic [31:0] byte_addr);
        logic [31:0] wi;
        wi = byte_addr >> 3;
        mword = {wi ^ 32'h1357_9BDF, wi + 32'h2468_ACE0};
    endfunction

    int checks = 0, fails = 0;
    task automatic chk(input string what, input logic [63:0] got, input logic [63:0] exp);
        checks++;
        if (got !== exp) begin
            fails++;
            if (fails <= 20) $display("FAIL: %s got %0d want %0d", what, got, exp);
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);

        // client A owns the port: request 4 beats at 0x1000
        sel = 1'b0;
        a_araddr = 32'h1000; a_arlen = 8'd3; a_arvalid = 1'b1;
        b_araddr = 32'h2000; b_arlen = 8'd7; b_arvalid = 1'b1;  // blocked by select
        #1;
        chk("A arready", 64'(a_arready), 64'd1);
        chk("B blocked", 64'(b_arready), 64'd0);
        chk("phys addr A", 64'(m_araddr), 64'h1000);
        @(posedge clk); @(negedge clk);
        a_arvalid = 1'b0;
        b_arvalid = 1'b0;
        for (int w = 0; w < 4; w++) begin
            #1;
            chk("A data", 64'(a_rdata), 64'(mword(32'h1000 + 32'(w*8))));
            chk("A valid", 64'(a_rvalid), 64'd1);
            chk("B invalid", 64'(b_rvalid), 64'd0);
            a_rready = 1'b1;
            @(posedge clk); @(negedge clk);
        end
        a_rready = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk);

        // client B owns the port: request 2 beats at 0x2000
        sel = 1'b1;
        b_araddr = 32'h2000; b_arlen = 8'd1; b_arvalid = 1'b1;
        #1;
        chk("B arready", 64'(b_arready), 64'd1);
        chk("phys addr B", 64'(m_araddr), 64'h2000);
        @(posedge clk); @(negedge clk);
        b_arvalid = 1'b0;
        for (int w = 0; w < 2; w++) begin
            #1;
            chk("B data", 64'(b_rdata), 64'(mword(32'h2000 + 32'(w*8))));
            chk("B valid", 64'(b_rvalid), 64'd1);
            chk("A invalid", 64'(a_rvalid), 64'd0);
            b_rready = 1'b1;
            @(posedge clk); @(negedge clk);
        end
        b_rready = 1'b0;

        if (fails == 0) $display(" PASS: stream_rd_mux2 %0d checks", checks);
        else $display("FAIL: stream_rd_mux2 %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
