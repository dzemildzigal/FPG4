// tb/tb_tile_mem.sv
//
// The gate for the tile memory. It holds no reference model: every expected payload and every expected scale comes
// from python/tile_vectors.py, which packs the same word with the rule written out in integers.
//
// EIGHTEEN FIELDS AND SO EIGHTEEN CONVERSIONS. My first format carried seventeen, one for the address, one for the
// scale and sixteen for the payloads, and then read sixteen payloads out of a seventeen field scan: every line
// came back short and the bench compared nothing at all.
//
// It writes every block of the file at its own address, then reads every address back and compares the sixteen
// payloads and the scale. A block RAM with a registered read answers one clock after `rd_en`, so the stimulus
// moves on the falling edge and the comparison happens on the next falling edge.
`timescale 1ns/1ps

module tb_tile_mem
  import fpg4_pkg::*;
#(parameter string VEC = "tb/vec_tile_mem.txt", parameter string NAME = "TILE_MEM");

  localparam int unsigned DEPTH = 64;
  localparam int unsigned AW    = 6;

  logic          clk = 1'b0;
  logic          wr_en = 1'b0;
  logic [AW-1:0] wr_addr = '0;
  payload_t      wr_block[BLOCK];
  scale_t        wr_scale = '0;
  logic          rd_en = 1'b0;
  logic [AW-1:0] rd_addr = '0;
  payload_t      rd_block[BLOCK];
  scale_t        rd_scale;

  tile_mem #(.DEPTH(DEPTH), .AW(AW)) dut (.clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block),
                                           .wr_scale(wr_scale), .rd_en(rd_en), .rd_addr(rd_addr),
                                           .rd_block(rd_block), .rd_scale(rd_scale));

  always #5 clk = ~clk;

  int          fd, n, checks = 0, fails = 0;
  bit          first = 1'b1;
  int          a;
  logic [7:0]  s;
  int          p [BLOCK];

  initial begin
    for (int i = 0; i < BLOCK; i++) begin
      wr_block[i] = '0;
      p[i] = 0;
    end
    fd = $fopen(VEC, "r");
    if (fd == 0) $fatal(1, "%s: cannot open %s. Run it from the rtl/ directory.", NAME, VEC);
    @(negedge clk);
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                  a, s, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
                  p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
      if (first) begin
        first = 1'b0;
        $display("NOTE %s first scan returned %0d: addr %0d scale %0d payload0 %0d", NAME, n, a, s, p[0]);
      end
      if (n == 18) begin
        wr_addr  = AW'(a);
        wr_scale = s;
        for (int i = 0; i < BLOCK; i++) wr_block[i] = payload_t'(p[i]);
        wr_en = 1'b1;
        @(negedge clk);
        wr_en = 1'b0;
      end
    end
    $fclose(fd);

    fd = $fopen(VEC, "r");
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                  a, s, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
                  p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
      if (n == 18) begin
        rd_addr = AW'(a);
        rd_en   = 1'b1;
        @(negedge clk);
        rd_en = 1'b0;
        @(negedge clk);
        checks += BLOCK + 1;
        if (rd_scale !== 8'(s)) begin
          fails++;
          if (fails <= 10) $display("FAIL %s: addr %0d scale got %h want %h", NAME, a, rd_scale, s);
        end
        for (int i = 0; i < BLOCK; i++) begin
          if (rd_block[i] !== 4'(p[i])) begin
            fails++;
            if (fails <= 10) $display("FAIL %s: addr %0d payload %0d got %h want %h", NAME, a, i, rd_block[i], p[i]);
          end
        end
      end
    end
    $fclose(fd);

    if (checks == 0) begin
      fails++;
      $display("FAIL %s: no block was read, so this bench proves nothing", NAME);
    end
    if (fails == 0) $display("%s PASS: %0d checks, 0 failures", NAME, checks);
    else            $display("%s FAIL: %0d checks, %0d failures", NAME, checks, fails);
    if (fails != 0) $fatal(1, "%s gate failed", NAME);
    $finish;
  end

endmodule
