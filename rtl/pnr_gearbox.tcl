# pnr_gearbox.tcl
#
# Area and path of `axis_gearbox` alone, out of context, at 100 MHz, with the DSP count pinned to zero.
# The block is four flip flop bytes, a two bit counter and a sticky last flag, so the report should be small.
set part xc7z020clg400-1
read_verilog -sv stream/axis_gearbox.sv
synth_design -top axis_gearbox -part $part -max_dsp 0 -mode out_of_context
# THE CLOCK COMES AFTER SYNTHESIS. Vivado refuses `create_clock` with no open design, and this exact fault cost an
# earlier forward engine run before it was recorded.
create_clock -name clk -period 10.000 [get_ports clk]
opt_design
place_design
route_design
report_utilization -file util_gearbox.rpt
report_timing_summary -file tim_gearbox.rpt
set util [report_utilization -return_string]
set luts [regexp -inline {Slice LUTs\s+\|\s+(\d+)} $util]
set slack [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "GEARBOX_LUTS [lindex $luts 1]"
puts "GEARBOX_SLACK $slack"
puts "GEARBOX_DONE"
