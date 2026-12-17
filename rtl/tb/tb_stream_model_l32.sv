`timescale 1ns/1ps
module tb_stream_model_l32;
  tb_stream_model_lane #(
    .LANES(32), .NPAD(32), .G(16), .AW(12), .WBYTES(31680),
    .WSTREAM("C:/Users/dzemi/fpg4/board/wstream3_L32.bin"),
    .DESC("C:/Users/dzemi/fpg4/board/desc3_L32.txt"),
    .BIAS("C:/Users/dzemi/fpg4/board/bias3_L32.txt")
  ) u();
endmodule
