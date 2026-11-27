// tb/tb_payload_dec.sv
//
// The testbench for payload_dec. It sweeps all sixteen payload codes and compares the decoder against a
// table that is written here by hand. The table is deliberately NOT the same code as the module, because a
// test that copies the module cannot find a fault in it.
//
// A failure is $fatal, so the simulator exit code carries the answer.
`timescale 1ns/1ps

module tb_payload_dec;
  import fpg4_pkg::*;

  payload_t     code;
  payload_dec_t dec;

  // The reference. Index is the three magnitude bits, value is the magnitude in halves.
  localparam logic [3:0] WANT_MAG[8] = '{4'd0, 4'd1, 4'd2, 4'd3, 4'd4, 4'd6, 4'd8, 4'd12};
  // The same grid as a real number, so the printed table can be read by eye.
  localparam real       WANT_VAL[8] = '{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

  int checks = 0;
  int fails  = 0;

  payload_dec dut (.code(code), .dec(dec));

  task automatic chk(input string what, input logic got, input logic want, input int c);
    checks++;
    if (got !== want) begin
      fails++;
      $display("FAIL code %0d (%04b): %s got %0b want %0b", c, c, what, got, want);
    end
  endtask

  initial begin
    $display("");
    $display("=== payload_dec: all sixteen codes ===");
    $display(" code  sign  halves  value   zero");
    $display("-----  ----  ------  -----  -----");

    for (int c = 0; c < 16; c++) begin
      code = payload_t'(c);
      #1;                                           // let the combinational logic settle

      // The three checks. The reference is the table above, and the zero flag is its own rule.
      chk("sign",    dec.sign,    c[PAYLOAD_W-1],           c);
      chk("mag",     dec.mag_half == WANT_MAG[c[2:0]], 1'b1, c);
      chk("zero",    dec.is_zero, (c[2:0] == 3'd0),          c);

      // The first column is the code ON THE WIRE, printed in binary, so the reader sees the input the
      // decoder saw and not a loop counter.
      $display(" %04b    %0b    %2d    %4.1f     %0b", code, dec.sign, dec.mag_half,
               1.0 * WANT_VAL[code[PAYLOAD_MAG_W-1:0]], dec.is_zero);
    end

    // Two spot checks that name the format rule, so the numbers in the log can be read against spec 4.1.
    code = 4'b0101; #1;                             // magnitude 3.0, positive
    checks++; if (dec.mag_half != 4'd6 || dec.sign != 1'b0) begin fails++; $display("FAIL code 5 is +3.0"); end
    code = 4'b1101; #1;                             // magnitude 3.0, negative
    checks++; if (dec.mag_half != 4'd6 || dec.sign != 1'b1) begin fails++; $display("FAIL code 13 is -3.0"); end
    code = 4'b1000; #1;                             // negative zero
    checks++; if (dec.is_zero != 1'b1) begin fails++; $display("FAIL code 8 is a zero"); end

    $display("");
    if (fails == 0) $display("PAYLOAD_DEC PASS: %0d checks, 0 failures", checks);
    else            $display("PAYLOAD_DEC FAIL: %0d checks, %0d failures", checks, fails);
    if (fails != 0) $fatal(1, "payload_dec gate failed");
    $finish;
  end

endmodule
