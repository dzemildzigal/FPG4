`timescale 1ns/1ps
module tb_stream_model_l64_s2;
  tb_stream_model_lane_s2 #(
    .LANES(64), .NPAD(64), .G(16), .AW(12), .WBYTES(32832),
    .WSTREAM("C:/Users/dzemi/fpg4/board/wstream3_L64.bin"),
    .DESC("C:/Users/dzemi/fpg4/board/desc3_L64.txt"),
    .BIAS("C:/Users/dzemi/fpg4/board/bias3_L64.txt")
  ) u();
endmodule
