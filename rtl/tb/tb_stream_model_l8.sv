`timescale 1ns/1ps
module tb_stream_model_l8;
  tb_stream_model_lane #(
    .LANES(8), .NPAD(16), .G(16), .AW(12), .WBYTES(31104),
    .WSTREAM("C:/Users/dzemi/fpg4/board/wstream3_L8.bin"),
    .DESC("C:/Users/dzemi/fpg4/board/desc3_L8.txt"),
    .BIAS("C:/Users/dzemi/fpg4/board/bias3_L8.txt")
  ) u();
endmodule
