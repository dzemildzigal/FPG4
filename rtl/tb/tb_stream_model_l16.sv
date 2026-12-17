`timescale 1ns/1ps
module tb_stream_model_l16;
  tb_stream_model_lane #(
    .LANES(16), .NPAD(16), .G(16), .AW(12), .WBYTES(31104),
    .WSTREAM("C:/Users/dzemi/fpg4/board/wstream3_L16.bin"),
    .DESC("C:/Users/dzemi/fpg4/board/desc3_L16.txt"),
    .BIAS("C:/Users/dzemi/fpg4/board/bias3_L16.txt")
  ) u();
endmodule
