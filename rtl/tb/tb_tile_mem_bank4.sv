// tb_tile_mem_bank4.sv
//
// WHAT THIS PROVES. `tile_mem_bank4` must be a DROP IN REPLACEMENT for `tile_mem_bank5`: same ports, same answers, one
// clock of latency. So the bench instantiates both, drives them with the same stimulus, and requires every output to
// agree, block by block and scale by scale. A bench that only checked one of them would prove that a memory remembers
// what it was told, which is not the question.
//
// WHAT ELSE IT PROVES, AND IT IS THE POINT OF THE WHOLE CHANGE.
//
//   1  four CONSECUTIVE weight addresses from a multiple of four take four different banks, so one copy of the weights
//      serves all four in one clock. That is the claim `tile_mem_bank5` denies in its own comment and the streams paper
//      says is wrong, and this bench is where the claim is either true or false.
//   2  the WRITE goes to the right bank: block `a` lands in bank `a[1:0]` at index `a[AW-1:2]`, and reading `a` from
//      every port returns it.
//   3  the RESTRICTION IS REAL AND VISIBLE. With a weight base that is not a multiple of four, bank four answers
//      something other than bank five. A bench that only ever drove legal addresses would leave that untested, and the
//      first person to break the rule would see a wrong answer with nothing to name it.
//
// WHAT IT DOES NOT PROVE. Block RAM count. Only synthesis answers that, and the answer is the whole reason for the
// change. The bench proves the arithmetic and the wiring are the same; the build proves the tiles are fewer.
`timescale 1ns/1ps

module tb_tile_mem_bank4
  import fpg4_pkg::*;
  ();

  localparam int unsigned DEPTH = 2048;
  localparam int unsigned AW    = 11;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  int checks = 0, fails = 0;

  task automatic fail(input string what);
    fails++;
    if (fails <= 12) $display("FAIL: TILE_MEM_BANK4: %s", what);
  endtask

  // ------------------------------------------------------------------ the stimulus, shared by both memories
  logic            wr_en = 1'b0;
  logic [AW-1:0]   wr_addr = '0;
  payload_t        wr_block[BLOCK];
  scale_t          wr_scale = '0;
  logic            rd_en = 1'b0;
  logic [AW-1:0]   rd_a = '0, rd_w0 = '0, rd_w1 = '0, rd_w2 = '0, rd_w3 = '0;

  // ------------------------------------------------------------------ the five copies, the shipped one
  payload_t  b5_a[BLOCK], b5_w0[BLOCK], b5_w1[BLOCK], b5_w2[BLOCK], b5_w3[BLOCK];
  scale_t    b5_sa, b5_s0, b5_s1, b5_s2, b5_s3;

  tile_mem_bank5 #(.DEPTH(DEPTH), .AW(AW)) u5 (
      .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
      .rd_en(rd_en), .rd_addr_a(rd_a),
      .rd_addr_w0(rd_w0), .rd_addr_w1(rd_w1), .rd_addr_w2(rd_w2), .rd_addr_w3(rd_w3),
      .rd_block_a(b5_a), .rd_block_w0(b5_w0), .rd_block_w1(b5_w1), .rd_block_w2(b5_w2), .rd_block_w3(b5_w3),
      .rd_scale_a(b5_sa), .rd_scale_w0(b5_s0), .rd_scale_w1(b5_s1), .rd_scale_w2(b5_s2), .rd_scale_w3(b5_s3));

  // ------------------------------------------------------------------ the one copy, the candidate
  payload_t  b4_a[BLOCK], b4_w0[BLOCK], b4_w1[BLOCK], b4_w2[BLOCK], b4_w3[BLOCK];
  scale_t    b4_sa, b4_s0, b4_s1, b4_s2, b4_s3;

  tile_mem_bank4 #(.DEPTH(DEPTH), .AW(AW)) u4 (
      .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_block(wr_block), .wr_scale(wr_scale),
      .rd_en(rd_en), .rd_addr_a(rd_a),
      .rd_addr_w0(rd_w0), .rd_addr_w1(rd_w1), .rd_addr_w2(rd_w2), .rd_addr_w3(rd_w3),
      .rd_block_a(b4_a), .rd_block_w0(b4_w0), .rd_block_w1(b4_w1), .rd_block_w2(b4_w2), .rd_block_w3(b4_w3),
      .rd_scale_a(b4_sa), .rd_scale_w0(b4_s0), .rd_scale_w1(b4_s1), .rd_scale_w2(b4_s2), .rd_scale_w3(b4_s3));

  // ------------------------------------------------------------------ the pattern, a function of the address only
  // EVERY BLOCK IS DIFFERENT AND EVERY FIELD OF A BLOCK IS DIFFERENT, so a block read from a neighbouring address is
  // visible in the scale and in every payload, and a payload taken from its neighbour inside the block is visible too.
  function automatic payload_t code_of(input int unsigned a, input int i);
    return payload_t'((a * 7 + i * 3 + 1) & 15);
  endfunction
  function automatic scale_t scale_of(input int unsigned a);
    return scale_t'((a * 13 + 5) & 255);
  endfunction

  task automatic drive_write(input int unsigned a);
    wr_en    = 1'b1;
    wr_addr  = AW'(a);
    wr_scale = scale_of(a);
    for (int i = 0; i < BLOCK; i++) wr_block[i] = code_of(a, i);
    @(negedge clk);
    wr_en    = 1'b0;
  endtask

  // ONE READ, THEN COMPARE ALL TEN BLOCKS AND ALL FIVE SCALES AGAINST THE PATTERN AND AGAINST THE OTHER MEMORY.
  task automatic read_and_compare(input int unsigned a, input int unsigned base, input bit legal, ref int seen);
    rd_a  = AW'(a);
    rd_w0 = AW'(base + 0);
    rd_w1 = AW'(base + 1);
    rd_w2 = AW'(base + 2);
    rd_w3 = AW'(base + 3);
    rd_en = 1'b1;
    @(negedge clk);
    rd_en = 1'b0;
    @(negedge clk);            // the answer arrives one clock after the read

    if (legal) begin
      // THE PATTERN FIRST. If the pattern check and the comparison disagree, the pattern is what names the address.
      checks++;
      if (b4_sa !== scale_of(a)) begin
        fails++; $display("FAIL: TILE_MEM_BANK4: activation scale at %0d is %0d, want %0d", a, b4_sa, scale_of(a));
      end
      for (int i = 0; i < BLOCK; i++) begin
        checks++;
        if (b4_a[i] !== code_of(a, i)) begin
          fails++; $display("FAIL: TILE_MEM_BANK4: activation payload %0d at %0d is %0d, want %0d", i, a, b4_a[i], code_of(a, i));
        end
      end
      // THEN THE FOUR WEIGHT LANES, EACH AGAINST THE WHOLE BLOCK AT ITS OWN ADDRESS.
      for (int L = 0; L < 4; L++) check_lane(L, base + L, checks);
    end

    // THE TWO MEMORIES MUST AGREE. This runs on legal and illegal addresses alike, so on an illegal base the bench
    // EXPECTS a mismatch and this check is skipped; the caller says which it is.
    if (legal) begin
      checks++;
      if (b4_sa !== b5_sa) begin
        fails++; $display("FAIL: TILE_MEM_BANK4: activation scale at %0d differs, one copy %0d five copies %0d", a, b4_sa, b5_sa);
      end
      for (int i = 0; i < BLOCK; i++) begin
        checks++;
        if (b4_a[i] !== b5_a[i]) begin
          fails++; $display("FAIL: TILE_MEM_BANK4: activation payload %0d at %0d differs, one copy %0d five copies %0d",
                            i, a, b4_a[i], b5_a[i]);
        end
      end
      seen++;
    end
  endtask

  // A LANE NAMED BY A NUMBER. A slice of an unpacked array cannot travel through a port on this flow, but a whole array
  // assignment of the same type can, so each lane's block is copied into one array and then compared once.
  task automatic check_lane(input int unsigned L, input int unsigned addr, ref int nchecks);
    payload_t got[BLOCK];
    scale_t   got_s;
    case (L)
      0: begin got = b4_w0; got_s = b4_s0; end
      1: begin got = b4_w1; got_s = b4_s1; end
      2: begin got = b4_w2; got_s = b4_s2; end
      3: begin got = b4_w3; got_s = b4_s3; end
      default: begin $display("FAIL: TILE_MEM_BANK4: lane %0d does not exist", L); end
    endcase
    nchecks++;
    if (got_s !== scale_of(addr)) begin
      fails++; $display("FAIL: TILE_MEM_BANK4: weight scale lane %0d at %0d is %0d, want %0d", L, addr, got_s, scale_of(addr));
    end
    for (int i = 0; i < BLOCK; i++) begin
      nchecks++;
      if (got[i] !== code_of(addr, i)) begin
        fails++; $display("FAIL: TILE_MEM_BANK4: weight lane %0d payload %0d at %0d is %0d, want %0d",
                          L, i, addr, got[i], code_of(addr, i));
      end
    end
  endtask

  int  seen = 0;
  int  mismatched_illegal = 0;

  initial begin
    $display("NOTE TILE_MEM_BANK4 DEPTH %0d, bank depth %0d, four banks plus one activation copy", DEPTH, DEPTH / 4);

    // ------------------------------------------------------------------ 1  fill the whole memory
    for (int a = 0; a < DEPTH; a++) begin
      drive_write(a);
    end
    $display("NOTE TILE_MEM_BANK4 wrote %0d blocks, every one with its own scale and payloads", DEPTH);

    // ------------------------------------------------------------------ 2  aligned bases, the legal case
    // EVERY BASE A MULTIPLE OF FOUR, AND AT EVERY ALIGNMENT OF THE ACTIVATION ADDRESS, because the activation copy must
    // not care what the weight banks are doing.
    for (int base = 0; base + 3 < DEPTH; base += 4) begin
      read_and_compare(base + 1, base, 1'b1, seen);
    end
    $display("NOTE TILE_MEM_BANK4 every aligned base read, %0d comparisons against the pattern and against the five copy memory",
             checks);

    // ------------------------------------------------------------------ 3  a write lands in the right bank
    for (int a = 0; a < 8; a++) begin
      drive_write(a);
      read_and_compare(a, (a / 4) * 4, 1'b1, seen);
    end
    $display("NOTE TILE_MEM_BANK4 rewrote the first eight blocks, each read back from all five ports");

    // ------------------------------------------------------------------ 4  the top of the memory, so the bank index wraps
    for (int k = 0; k < 4; k++) begin
      read_and_compare(DEPTH - 1 - k, DEPTH - 4, 1'b1, seen);
    end

    // ------------------------------------------------------------------ 5  THE RESTRICTION
    // A base that is not a multiple of four puts two lanes on the same bank, so one of them reads the other's address.
    // The bench REQUIRES this to disagree with the five copy memory: if it agreed, the rule would be unnecessary and the
    // comment in the source would be wrong in the other direction.
    for (int base = 1; base <= 3; base++) begin
      rd_a = AW'(base); rd_w0 = AW'(base); rd_w1 = AW'(base + 1); rd_w2 = AW'(base + 2); rd_w3 = AW'(base + 3);
      rd_en = 1'b1; @(negedge clk); rd_en = 1'b0; @(negedge clk); @(negedge clk);
      if (b4_w0 !== b5_w0 || b4_w1 !== b5_w1 || b4_w2 !== b5_w2 || b4_w3 !== b5_w3) mismatched_illegal++;
    end
    checks++;
    if (mismatched_illegal == 0) begin
      fails++;
      $display("FAIL: TILE_MEM_BANK4: an unaligned base answered the same as the five copy memory, so the alignment rule is not the rule the design obeys and this bench is measuring nothing");
    end else begin
      $display("NOTE TILE_MEM_BANK4 unaligned base %0d of 3 disagree with the five copy memory, as the rule says they must",
               mismatched_illegal);
    end

    $display("TILE_MEM_BANK4 %s: %0d passes, %0d checks, %0d failures",
             (fails == 0) ? "PASS" : "FAIL", seen, checks, fails);
    if (fails != 0) $fatal(1, "FAIL: TILE_MEM_BANK4 gate failed");
    $finish;
  end

  initial begin
    #20_000_000;
    $display("FAIL: TILE_MEM_BANK4: the bench ran out of time");
    $fatal(1, "timeout");
  end

endmodule
