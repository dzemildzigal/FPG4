`timescale 1ns/1ps
// tb_forward_seq_tr: forward_seq 2-D training walk with streamed (preloaded) weights.
// Shape: LANES=64, m=2 images, n=128 feature columns (2 supergroups), kb=2 class blocks.
// Weight address must be {supergroup, kb} in the low seven bits, shared by all 64 lanes.
module tb_forward_seq_tr;
  import fpg4_pkg::*;
  localparam int LANES = 64;
  localparam int AW = 10;
  logic clk = 1'b0;
  always #5 clk = ~clk;
  logic clr = 1'b1, start = 1'b0;
  logic [7:0] kb_count = 8'd2, n_count = 8'd128, m_count = 8'd2;
  logic [AW-1:0] ac_base = '0, wc_base = '0, acc_base = '0;
  logic w_stream = 1'b1;
  logic st_mode = 1'b1;
  logic [AW-1:0] ac_blk_st = AW'(16), ac_row_st = '0, w_blk_st = '0, w_col_st = '0, ac_grp_st = AW'(32), w_grp_st = '0;
  logic [AW-1:0] w_nst_in = '0;
  logic w_swap = 1'b1;

  logic rd_en;
  logic [AW-1:0] rd_addr_a;
  logic [AW-1:0] rd_addr_w[LANES];
  payload_t rd_block_a[BLOCK];
  payload_t rd_block_w[LANES][BLOCK];
  scale_t rd_scale_a, rd_scale_w[LANES];
  logic lane_clr, lane_valid, lane_last;
  payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
  scale_t sc_a[LANES], sc_w[LANES];
  logic acc_last = 1'b0;
  logic acc_we;
  logic [AW-1:0] acc_addr;
  logic busy, done;
  logic [7:0] fires;
  logic [2:0] phase;
  logic super_done;

  forward_seq #(.LANES(LANES), .AW(AW)) dut (
    .clk(clk), .clr(clr), .start(start), .kb_count(kb_count), .n_count(n_count), .m_count(m_count),
    .ac_base(ac_base), .wc_base(wc_base), .w_swap(w_swap), .w_stream(w_stream), .wbuf_loaded(32'd0),
    .w_nst_in(w_nst_in), .st_mode(st_mode), .ac_blk_st(ac_blk_st), .ac_row_st(ac_row_st),
    .w_blk_st(w_blk_st), .w_col_st(w_col_st), .ac_grp_st(ac_grp_st), .w_grp_st(w_grp_st),
    .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
    .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a), .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
    .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
    .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
    .acc_last(acc_last), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base(acc_base),
    .busy(busy), .done(done), .fires(fires), .phase(phase), .super_done(super_done));

  logic [AW-1:0] m_a;
  logic [AW-1:0] m_w[LANES];
  always_ff @(posedge clk) begin
    if (rd_en) begin
      m_a <= rd_addr_a;
      for (int k = 0; k < LANES; k++) m_w[k] <= rd_addr_w[k];
      for (int i = 0; i < BLOCK; i++) begin
        rd_block_a[i] <= payload_t'(4'(rd_addr_a[3:0]) + 4'(i));
        for (int k = 0; k < LANES; k++) rd_block_w[k][i] <= payload_t'(4'(rd_addr_w[k][3:0]) + 4'(i));
      end
      rd_scale_a <= scale_t'(8'd1 + 8'(rd_addr_a));
      for (int k = 0; k < LANES; k++) rd_scale_w[k] <= scale_t'(8'd1 + 8'(rd_addr_w[k]));
    end
  end

  localparam int LANE_STAGES = 7;
  logic [LANE_STAGES-1:0] last_pipe = '0;
  always_ff @(posedge clk) last_pipe <= {last_pipe[LANE_STAGES-2:0], lane_last};
  always_comb acc_last = last_pipe[LANE_STAGES-1];

  logic [AW-1:0] rec_a[0:15];
  logic [AW-1:0] rec_w[0:15];
  logic [AW-1:0] wrote_at[0:15];
  logic rec_last[0:15];
  int fire_n = 0, we_n = 0, busy_n = 0;
  int clk_q = 0;
  always @(posedge clk) begin
    if (clr) begin fire_n <= 0; we_n <= 0; busy_n <= 0; end
    else begin
      if (lane_valid && fire_n < 16) begin
        rec_a[fire_n] <= m_a;
        for (int k = 0; k < LANES; k++)
          if (m_w[k] !== m_w[0]) rec_w[fire_n] <= '1; // flag a mismatch
        rec_w[fire_n] <= m_w[0];
        rec_last[fire_n] <= lane_last;
        fire_n <= fire_n + 1;
      end
      if (acc_we && we_n < 16) begin wrote_at[we_n] <= acc_addr; we_n <= we_n + 1; end
      if (busy) busy_n <= busy_n + 1;
    end
  end

  int checks = 0, fails = 0;
  task automatic chk(input bit c, input string msg);
    checks++;
    if (!c) begin fails++; $display("FAIL: %s", msg); end
  endtask

  initial begin
    int exp_a[0:7];
    int exp_w[0:7];
    int exp_word[0:3];
    exp_a = '{0, 16, 0, 16, 1, 17, 1, 17};
    exp_w = '{0, 1, 8, 9, 0, 1, 8, 9};
    exp_word = '{0, 1, 2, 3};
    repeat (3) @(posedge clk);
    @(negedge clk); clr = 1'b0;
    repeat (2) @(posedge clk);
    @(negedge clk); start = 1'b1;
    @(negedge clk); start = 1'b0;
    fork : guard
      begin wait (done === 1'b1); disable guard; end
      begin repeat (200) @(negedge clk); chk(1'b0, "walk never finished"); disable guard; end
    join
    repeat (3) @(posedge clk);
    chk(fire_n == 8, $sformatf("fires %0d want 8", fire_n));
    for (int i = 0; i < 8; i++) begin
      if (i < fire_n) begin
        chk(rec_a[i] == AW'(exp_a[i]), $sformatf("fire %0d activation addr %0d want %0d", i, rec_a[i], exp_a[i]));
        chk(rec_w[i] == AW'(exp_w[i]), $sformatf("fire %0d weight addr %0d want %0d", i, rec_w[i], exp_w[i]));
        chk(rec_last[i] == (i % 2 == 1), $sformatf("fire %0d last %0b", i, rec_last[i]));
      end
    end
    chk(we_n == 4, $sformatf("writes %0d want 4", we_n));
    for (int i = 0; i < 4; i++)
      if (i < we_n) chk(wrote_at[i] == AW'(exp_word[i]), $sformatf("write %0d addr %0d want %0d", i, wrote_at[i], exp_word[i]));
    chk(busy_n == 16, $sformatf("busy clocks %0d want 16", busy_n));
    if (fails == 0) $display(" PASS: forward_seq_tr %0d checks", checks);
    else $display("FAIL: forward_seq_tr %0d failures of %0d", fails, checks);
    $finish;
  end
endmodule
