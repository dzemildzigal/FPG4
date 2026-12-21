`timescale 1ns/1ps

// tb_collector_pipe64: feed 64-value rows at the worst wide tile cadence (one row every four clocks),
// check four encoded blocks per row in lane order against vec_enc_block.txt.
module tb_collector_pipe64;
  import fpg4_pkg::*;
  localparam int LANES = 64;
  localparam int BLOCK = 16;
  localparam int MAXB = 256;
  localparam int MAXROW = 64;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic clr = 1'b1;
  logic in_valid = 1'b0;
  logic [1:0] in_block = 2'd0;
  logic signed [ACC_W:0] in_sum[BLOCK];
  logic in_relu = 1'b0;
  logic signed [8:0] p_exp = '0;
  logic up = 1'b0;
  logic [1:0] rq_mode = 2'd0;
  logic [ACC_W-1:0] rq_mask = '0;
  logic out_valid;
  logic [1:0] out_block;
  payload_t out_p[BLOCK];
  scale_t out_scale;
  logic out_clip;
  logic [31:0] overflow;

  logic ext_start = 1'b0;
  logic signed [8:0] ext_p_exp = '0;
  logic ext_up = 1'b0;
  logic signed [ACC_W-1:0] ext_v[BLOCK];
  logic ext_vs[BLOCK];
  logic [ACC_W-1:0] ext_amax = '0;
  logic ext_out_valid;
  payload_t ext_out_p[BLOCK];
  scale_t ext_out_scale;
  logic ext_out_clip;
  int ext_idx = 0, ext_blks = 0, ext_checks = 0, ext_errors = 0;

  collector_pipe64 #(.FMT(SCALE_UE6M2), .LANES(LANES), .BLOCK(BLOCK)) dut (
    .clk(clk), .clr(clr), .in_valid(in_valid), .in_block(in_block), .in_sum(in_sum), .in_relu(in_relu), .p_exp(p_exp), .up(up),
    .rq_mode(rq_mode), .rq_mask(rq_mask),
    .out_valid(out_valid), .out_block(out_block), .out_p(out_p), .out_scale(out_scale),
    .out_clip(out_clip), .overflow(overflow),
    .ext_start(ext_start), .ext_p_exp(ext_p_exp), .ext_up(ext_up),
    .ext_v(ext_v), .ext_vs(ext_vs), .ext_amax(ext_amax),
    .ext_out_valid(ext_out_valid), .ext_out_p(ext_out_p),
    .ext_out_scale(ext_out_scale), .ext_out_clip(ext_out_clip));


  logic signed [ACC_W-1:0] val_mem[0:MAXB-1][BLOCK];
  logic signed [8:0] pe_mem[0:MAXB-1];
  logic up_mem[0:MAXB-1];
  scale_t sc_mem[0:MAXB-1];
  payload_t p_mem[0:MAXB-1][BLOCK];
  logic cl_mem[0:MAXB-1];
  logic [1:0] rqm_mem[0:MAXB-1];
  logic [ACC_W-1:0] rqk_mem[0:MAXB-1];
  int nblocks = 0;
  int blocks_per_row = 4;
  int checks = 0, errors = 0, out_rows = 0, out_blks = 0;
  int blk_total = 0, rows_total = 0;

  int fd, pe_i, u_i, cl_i, m_i;
  logic [47:0] raw, msk_raw;
  logic [7:0] ws; logic [3:0] wc;
  string line;

  // output checker: each output block index maps to the global block number row*4 + block
  always @(posedge clk) begin
    if (!clr && out_valid) begin
      int base;
      base = out_rows * blocks_per_row + int'(out_block);
      if (base >= nblocks) begin
        errors++;
        $display("FAIL: extra output block %0d", base);
      end else begin
        checks++;
        if (out_scale !== sc_mem[base]) begin
          errors++;
          if (errors < 20) $display("FAIL: block %0d scale got %0h want %0h", base, out_scale, sc_mem[base]);
        end
        checks++;
        if (out_clip !== cl_mem[base]) begin
          errors++;
          if (errors < 20) $display("FAIL: block %0d clip got %0b want %0b", base, out_clip, cl_mem[base]);
        end
        for (int k = 0; k < BLOCK; k++) begin
          checks++;
          if (out_p[k] !== p_mem[base][k]) begin
            errors++;
            if (errors < 20) $display("FAIL: block %0d code %0d got %0h want %0h", base, k, out_p[k], p_mem[base][k]);
          end
        end
        out_blks++;
        if (out_block == 2'(blocks_per_row - 1)) out_rows++;
      end
    end
    if (!clr && ext_out_valid) begin
      if (ext_idx >= nblocks) begin
        ext_errors++;
        $display("FAIL: extra external output block %0d", ext_idx);
      end else begin
        ext_checks++;
        if (ext_out_scale !== sc_mem[ext_idx]) begin
          ext_errors++;
          if (ext_errors < 20) $display("FAIL: ext block %0d scale got %0h want %0h", ext_idx, ext_out_scale, sc_mem[ext_idx]);
        end
        ext_checks++;
        if (ext_out_clip !== cl_mem[ext_idx]) begin
          ext_errors++;
          if (ext_errors < 20) $display("FAIL: ext block %0d clip got %0b want %0b", ext_idx, ext_out_clip, cl_mem[ext_idx]);
        end
        for (int k = 0; k < BLOCK; k++) begin
          ext_checks++;
          if (ext_out_p[k] !== p_mem[ext_idx][k]) begin
            ext_errors++;
            if (ext_errors < 20) $display("FAIL: ext block %0d code %0d got %0h want %0h", ext_idx, k, ext_out_p[k], p_mem[ext_idx][k]);
          end
        end
      end
      ext_idx <= ext_idx + 1;
      ext_blks <= ext_blks + 1;
    end
  end

  initial begin
    for (int k = 0; k < BLOCK; k++) in_sum[k] = '0;
    fd = $fopen("tb/vec_enc_block.txt", "r");
    if (fd == 0) begin $display("FAIL: cannot open vector"); $fatal(1); end
    while ($fscanf(fd, "%d", pe_i) == 1 && nblocks < MAXB) begin
      if ($fscanf(fd, "%d", u_i) != 1) break;
      for (int i = 0; i < BLOCK; i++) begin
        if ($fscanf(fd, "%h", raw) != 1) begin $display("FAIL: short vector"); $fatal(1); end
        val_mem[nblocks][i] = $signed(raw);
      end
      if ($fscanf(fd, "%h", ws) != 1) begin $display("FAIL: no scale"); $fatal(1); end
      sc_mem[nblocks] = ws;
      for (int i = 0; i < BLOCK; i++) begin
        if ($fscanf(fd, "%h", wc) != 1) begin $display("FAIL: no code"); $fatal(1); end
        p_mem[nblocks][i] = wc[3:0];
      end
      if ($fscanf(fd, "%d", cl_i) != 1) begin $display("FAIL: no clip"); $fatal(1); end
      pe_mem[nblocks] = 9'(pe_i);
      up_mem[nblocks] = u_i[0];
      cl_mem[nblocks] = cl_i[0];
      rqm_mem[nblocks] = 2'd0;
      rqk_mem[nblocks] = '0;
      nblocks++;
    end
    $fclose(fd);
    if (nblocks != 128) begin $display("FAIL: blocks %0d", nblocks); $fatal(1); end

    repeat (4) @(posedge clk);
    @(negedge clk);
    clr = 1'b0;

    // 32 rows of 64 values = 128 blocks. Each row is four block beats, one per clock.
    for (int r = 0; r < nblocks / blocks_per_row; r++) begin
      p_exp = pe_mem[r*blocks_per_row];
      up = up_mem[r*blocks_per_row];
      for (int b = 0; b < blocks_per_row; b++) begin
        in_block = 2'(b);
        for (int k = 0; k < BLOCK; k++)
          in_sum[k] = {val_mem[r*blocks_per_row + b][k][ACC_W-1], val_mem[r*blocks_per_row + b][k]};
        in_valid = 1'b1;
        @(negedge clk);
      end
      in_valid = 1'b0;
      repeat (3) @(negedge clk);
    end
    repeat (80) @(negedge clk);

    if (out_blks != nblocks) begin
      errors++;
      $display("FAIL: output blocks %0d want %0d", out_blks, nblocks);
    end
    if (overflow != 0) begin
      errors++;
      $display("FAIL: overflow %0d", overflow);
    end
    blk_total = out_blks;
    rows_total = out_rows;

    // Phase 1b: external block encode path. Feed sixteen blocks as magnitudes/signs plus their
    // maximum, the same inputs the training and aux paths use, and check the same expected codes.
    for (int b = 0; b < 16; b++) begin
      logic [ACC_W-1:0] mx;
      logic signed [ACC_W-1:0] rv;
      logic [ACC_W-1:0] mg;
      mx = '0;
      for (int k = 0; k < BLOCK; k++) begin
        rv = val_mem[b][k];
        mg = rv[ACC_W-1] ? (ACC_W'(~rv) + 48'd1) : ACC_W'(rv);
        ext_v[k]  = $signed(mg);
        ext_vs[k] = rv[ACC_W-1];
        if (mg > mx) mx = mg;
      end
      ext_amax  = mx;
      ext_p_exp = pe_mem[b];
      ext_up    = up_mem[b];
      @(negedge clk);
      ext_start = 1'b1;
      @(negedge clk);
      ext_start = 1'b0;
      begin
        int guard = 0;
        while (ext_blks <= b) begin
          @(posedge clk);
          guard++;
          if (guard > 500) begin
            ext_errors++;
            $display("FAIL: ext block %0d did not finish", b);
            break;
          end
        end
      end
    end
    repeat (4) @(negedge clk);
    if (ext_blks != 16) begin
      ext_errors++;
      $display("FAIL: ext output blocks %0d want 16", ext_blks);
    end
    blk_total += ext_blks;
    checks += ext_checks;
    errors += ext_errors;

    // Phase 2: requantisation modes 1 and 2, and mode 0 with a nonzero mask.
    // The fixture holds raw inputs and expected outputs computed by fixp_train.requant + fixp.payload_codes.
    out_rows = 0; out_blks = 0; nblocks = 0;
    fd = $fopen("tb/vec_collector_rq.txt", "r");
    if (fd == 0) begin $display("FAIL: cannot open rq vector"); $fatal(1); end
    while ($fscanf(fd, "%d", m_i) == 1 && nblocks < MAXB) begin
      if ($fscanf(fd, "%h", msk_raw) != 1) break;
      if ($fscanf(fd, "%d", pe_i) != 1) break;
      if ($fscanf(fd, "%d", u_i) != 1) break;
      for (int i = 0; i < BLOCK; i++) begin
        if ($fscanf(fd, "%h", raw) != 1) begin $display("FAIL: short rq vector"); $fatal(1); end
        val_mem[nblocks][i] = $signed(raw);
      end
      if ($fscanf(fd, "%h", ws) != 1) begin $display("FAIL: no rq scale"); $fatal(1); end
      sc_mem[nblocks] = ws;
      for (int i = 0; i < BLOCK; i++) begin
        if ($fscanf(fd, "%h", wc) != 1) begin $display("FAIL: no rq code"); $fatal(1); end
        p_mem[nblocks][i] = wc[3:0];
      end
      if ($fscanf(fd, "%d", cl_i) != 1) begin $display("FAIL: no rq clip"); $fatal(1); end
      pe_mem[nblocks] = 9'(pe_i);
      up_mem[nblocks] = u_i[0];
      cl_mem[nblocks] = cl_i[0];
      rqm_mem[nblocks] = 2'(m_i);
      rqk_mem[nblocks] = ACC_W'(msk_raw);
      nblocks++;
    end
    $fclose(fd);
    if (nblocks != 32) begin $display("FAIL: rq blocks %0d", nblocks); $fatal(1); end

    repeat (4) @(negedge clk);
    for (int r = 0; r < nblocks / blocks_per_row; r++) begin
      for (int b = 1; b < blocks_per_row; b++) begin
        if (pe_mem[r*blocks_per_row + b] !== pe_mem[r*blocks_per_row] ||
            up_mem[r*blocks_per_row + b] !== up_mem[r*blocks_per_row] ||
            rqm_mem[r*blocks_per_row + b] !== rqm_mem[r*blocks_per_row] ||
            rqk_mem[r*blocks_per_row + b] !== rqk_mem[r*blocks_per_row]) begin
          $display("FAIL: rq row %0d is not uniform", r);
          $fatal(1);
        end
      end
      p_exp = pe_mem[r*blocks_per_row];
      up = up_mem[r*blocks_per_row];
      rq_mode = rqm_mem[r*blocks_per_row];
      rq_mask = rqk_mem[r*blocks_per_row];
      for (int b = 0; b < blocks_per_row; b++) begin
        in_block = 2'(b);
        for (int k = 0; k < BLOCK; k++)
          in_sum[k] = {val_mem[r*blocks_per_row + b][k][ACC_W-1], val_mem[r*blocks_per_row + b][k]};
        in_valid = 1'b1;
        @(negedge clk);
      end
      in_valid = 1'b0;
      repeat (3) @(negedge clk);
    end
    repeat (80) @(negedge clk);

    if (out_blks != nblocks) begin
      errors++;
      $display("FAIL: rq output blocks %0d want %0d", out_blks, nblocks);
    end
    if (overflow != 0) begin
      errors++;
      $display("FAIL: rq overflow %0d", overflow);
    end
    blk_total += out_blks;
    rows_total += out_rows;
    if (errors == 0) $display(" PASS: COLLECTOR_PIPE64, %0d rows, %0d blocks, %0d checks, 0 failures", rows_total, blk_total, checks);
    else             $display("FAIL: COLLECTOR_PIPE64 %0d failures of %0d", errors, checks);
    $finish;
  end
endmodule
