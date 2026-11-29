// tb/tb_payload_mul16.sv
//
// The gate for payload_mul16. It does three things.
//   1. it sweeps all 64 magnitude pairs and compares against the payload grid written here by hand
//   2. it checks that the sign bit does not change a product, on all sixteen lanes
//   3. it counts the DISTINCT products, which must be 19, and prints them. The 64 pairs are not 64
//      values: 8 values by themselves give 36 unordered pairs and 19 distinct products
//
// The reference is the grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, not the table inside the module, because a test
// that copies the module cannot find a fault in the module.
`timescale 1ns/1ps

module tb_payload_mul16;
  import fpg4_pkg::*;

  localparam int MAG[8] = '{0, 1, 2, 3, 4, 6, 8, 12};   // the grid in halves
  localparam real VAL[8] = '{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

  payload_t a[BLOCK];
  payload_t b[BLOCK];
  prod_t    p[BLOCK];

  int checks = 0;
  int fails  = 0;
  int seen[64];
  int distinct = 0;

  payload_mul16 dut (.a(a), .b(b), .p(p));

  task automatic chk(input int got, input int want, input string what);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL %s: got %0d want %0d", what, got, want);
    end
  endtask

  initial begin
    $display("");
    $display("=== payload_mul16: 64 pairs, 16 lanes ===");
    $display(" a      b      product   halves   value");
    $display("-----  -----  -------  -------  ------");

    // All sixteen lanes start at zero.
    for (int i = 0; i < BLOCK; i++) begin
      a[i] = '0;
      b[i] = '0;
    end

    // 1. all 64 pairs, driven on lane 0, with the signs positive.
    for (int ai = 0; ai < 8; ai++) begin
      for (int bi = 0; bi < 8; bi++) begin
        a[0] = {1'b0, payload_mag_t'(ai)};
        b[0] = {1'b0, payload_mag_t'(bi)};
        #1;
        chk(int'(p[0]), ((a[0][3] ^ b[0][3]) ? -1 : 1) * MAG[ai] * MAG[bi],
            $sformatf("lane 0, magnitude %0d by %0d", ai, bi));
        $display(" %04b   %04b    %3d     %2d x %2d   %4.1f x %4.1f",
                 a[0], b[0], p[0], MAG[ai], MAG[bi], VAL[ai], VAL[bi]);
      end
    end

    // 2. the sign bit must not change the product. Negative zero is the case that would break a naive
    //    decoder: code 1000 is zero, so its product must be zero.
    for (int i = 0; i < BLOCK; i++) begin
      a[i] = {1'b1, payload_mag_t'(i % 8)};
      b[i] = {1'b1, payload_mag_t'((i + 1) % 8)};
    end
    #1;
    for (int i = 0; i < BLOCK; i++) begin
      chk(int'(p[i]), MAG[i % 8] * MAG[(i + 1) % 8],
          $sformatf("lane %0d with both signs negative", i));
    end

    // 3. the distinct products. The plan asks for 37. Collect them with a linear search.
    for (int ai = 0; ai < 8; ai++) begin
      for (int bi = 0; bi < 8; bi++) begin
        a[0] = payload_mag_t'(ai);
        b[0] = payload_mag_t'(bi);
        #1;
        begin
          bit found = 0;
          for (int k = 0; k < distinct; k++) if (seen[k] == int'(p[0])) found = 1;
          if (!found) begin seen[distinct] = int'(p[0]); distinct++; end
        end
      end
    end
    chk(distinct, 19, "the number of distinct products");
    $display("");
    $display(" %0d distinct products:", distinct);
    for (int k = 0; k < distinct; k++) $display("   %0d", seen[k]);

    $display("");
    if (fails == 0) $display("PAYLOAD_MUL16 PASS: %0d checks, 0 failures", checks);
    else            $display("PAYLOAD_MUL16 FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "payload_mul16 gate failed");
    $finish;
  end

endmodule
