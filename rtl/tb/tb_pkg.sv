// tb_pkg.sv
//
// The step 0 gate. Every check names the document that fixes the number. A failure is a $fatal, so the
// simulator exit code carries the answer and no reading of the log is needed.
`timescale 1ns/1ps

module tb_pkg;
  import fpg4_pkg::*;

  integer checks = 0;
  integer fails  = 0;
  longint off6, off5;

  logic [7:0]  block, payload_w, scale_w, nan_code, exp_w, man_w, bias, term_w, s_w, acc_w;
  logic [7:0]  m_bits, v_exp_w, v_code_w, frac, e_max, mul_a_w, mul_b_w, mul_w, lr_shift;
  logic [7:0]  scalar_frac, ct_idx_frac, ct_w, n_counters;
  logic [15:0] b1_q, b1c_q, b2_q, b2c_q, m_clip, ct_entries;
  logic [19:0] lr_q;

  task automatic chk_int(input string name, input longint got, input longint want, input string src);
    checks = checks + 1;
    if (got !== want) begin
      fails = fails + 1;
      $display("FAIL %-34s got %0d want %0d   (%s)", name, got, want, src);
    end else begin
      $display("ok   %-34s %0d", name, got);
    end
  endtask

  initial begin
    $display("");
    $display("=== step 0 gate: the package against docs/spec.md v0.16 ===");

    // ---- the format -------------------------------------------------------------------------------
    chk_int("BLOCK",              BLOCK,      16, "spec 2, ADR-040");
    chk_int("PAYLOAD_W",          PAYLOAD_W,   4, "spec 4.1");
    chk_int("SCALE_W",            SCALE_W,     8, "spec 4.3");
    chk_int("SCALE_NAN",          SCALE_NAN, 255, "spec 4.3");
    chk_int("UE6M2 exp bits",     UE6M2_EXP_W, 6, "spec 4.3");
    chk_int("UE6M2 man bits",     UE6M2_MAN_W, 2, "spec 4.3");
    chk_int("UE6M2 bias",         UE6M2_BIAS, 31, "spec 4.3");
    chk_int("UE5M3 exp bits",     UE5M3_EXP_W, 5, "spec 4.3");
    chk_int("UE5M3 man bits",     UE5M3_MAN_W, 3, "spec 4.3");
    chk_int("UE5M3 bias",         UE5M3_BIAS, 15, "spec 4.3");
    chk_int("exp plus man is 8",  UE6M2_EXP_W + UE6M2_MAN_W, 8, "spec 4.3");
    chk_int("exp plus man is 8",  UE5M3_EXP_W + UE5M3_MAN_W, 8, "spec 4.3");

    // ---- the exact datapath -----------------------------------------------------------------------
    chk_int("TERM_W",  TERM_W, 21, "spec 5.5, [21|7] = 28 settled");
    chk_int("S_W",     S_W,    13, "spec 5.5");
    chk_int("ACC_W",   ACC_W,  48, "spec 5.7, ADR-014");
    chk_int("K0 UE6M2", K0_UE6M2, -66, "datapath.md 3: K0 = -(2*bias + 2*M), the scale part only");
    chk_int("K0 UE5M3", K0_UE5M3, -36, "datapath.md 3");
    chk_int("OFFSET UE6M2", OFFSET_UE6M2, 68, "spec 5.3: 2*(bias + M + 1), includes the 1/4");
    chk_int("OFFSET UE5M3", OFFSET_UE5M3, 38, "spec 5.3");
    // The sum goes through a variable first. Written directly as a task argument, xsim gave -4294967228 for
    // "-K0 + 2" (2026-11-29). The same expression in an assignment gives 68. I do not know why.
    off6 = -K0_UE6M2 + 2;
    off5 = -K0_UE5M3 + 2;
    chk_int("OFFSET = -K0 + 2 (UE6M2)", OFFSET_UE6M2, off6, "the 1/4 is two octaves outside K0");
    chk_int("OFFSET = -K0 + 2 (UE5M3)", OFFSET_UE5M3, off5, "the 1/4 is two octaves outside K0");

    // ---- the optimizer state ----------------------------------------------------------------------
    chk_int("M_BITS",       M_BITS,    16, "spec 5.9, ADR-040");
    chk_int("V_EXP_W",      V_EXP_W,    8, "spec 5.9, ADR-037");
    chk_int("V_CODE_W",     V_CODE_W,   6, "spec 5.9, L7d");
    chk_int("V_CODE_ZERO",  V_CODE_ZERO, 0, "spec 5.9, code 0 is v exactly zero");
    chk_int("V_CODE_MAX",   V_CODE_MAX, 63, "spec 5.9, 6 bits");
    chk_int("range below max, octaves", V_RANGE_HALF_OCT / 2, 31, "spec 5.9, 62 half octave steps");
    chk_int("E_MAX",        E_MAX,     24, "spec 5.10, ADR-040");

    // ---- the optimizer arithmetic -----------------------------------------------------------------
    chk_int("B1_Q",            B1_Q,  58982, "spec 5.10, ADR-040");
    chk_int("B1C_Q",           B1C_Q,  6554, "spec 5.10, ADR-040");
    chk_int("B1_Q + B1C_Q",    B1_Q + B1C_Q, 65536, "the two taps sum exactly");
    chk_int("B2_Q",            B2_Q,  65470, "spec 5.10, ADR-040");
    chk_int("B2C_Q",           B2C_Q,    66, "spec 5.10, ADR-040");
    chk_int("B2_Q + B2C_Q",    B2_Q + B2C_Q, 65536, "the two taps sum exactly");
    chk_int("LR_Q",            LR_Q,   1049, "spec 5.10, ADR-040");
    chk_int("LR_SHIFT",        LR_SHIFT, 20, "spec 5.10");
    chk_int("SCALAR_FRAC",     SCALAR_FRAC, 20, "spec 5.10");
    chk_int("FRAC",            FRAC,     14, "spec 5.10, ADR-040");
    chk_int("MUL_A_W",         MUL_A_W,  16, "spec 5.10");
    chk_int("MUL_B_W",         MUL_B_W,  20, "spec 5.10");
    chk_int("MUL_W",           MUL_W,    36, "spec 5.10, 16 by 20 into 36");
    chk_int("M_CLIP",          M_CLIP, 32767, "spec 5.10, the 16-bit rail");
    chk_int("STEP_RND is a shift", STEP_RND, 0, "spec 5.10, arithmetic shift right");

    // ---- the per step scalar ----------------------------------------------------------------------
    chk_int("CT_IDX_FRAC",  CT_IDX_FRAC,  6, "spec 5.12");
    chk_int("CT_ENTRIES",   CT_ENTRIES, 1280, "spec 5.12");
    chk_int("CT_W",         CT_W,        16, "spec 5.12");
    chk_int("N_COUNTERS",   N_COUNTERS,   6, "spec 5.10");

    $display("");
    if (fails == 0) $display("STEP 0 PASS: %0d checks, 0 failures", checks);
    else            $display("STEP 0 FAIL: %0d checks, %0d failures", checks, fails);
    $display("");
    if (fails != 0) $fatal(1, "step 0 gate failed");
    $finish;
  end
endmodule
