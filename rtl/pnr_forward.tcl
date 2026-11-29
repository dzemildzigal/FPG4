# pnr_forward.tcl: place and route of the forward engine on the part the board carries.
#
# The engine has no board pins yet: the ports are the stream in, the descriptor, the bias and the stream out, and
# the processing system will drive them. So this run reports what the fabric costs and how fast the internal paths
# are, and it does not claim a working input output interface. `-max_dsp 0` keeps the promise that the datapath is
# pure logic.
set part xc7z020clg400-1
create_clock -period 10.000 -name clk [get_ports clk]
read_verilog -sv [glob ./*.sv]
synth_design -top fwd_engine -part $part -max_dsp 0 -generic AW=8 -generic DEPTH=256
opt_design
place_design
route_design
report_utilization -file util_fwd.rpt
report_timing_summary -file timing_fwd.rpt -delay_type max
# The numbers that matter, one line each, in the shape every other report of this project uses.
set util [report_utilization -return_string]
foreach line [split $util "\n"] {
    if {[string match "*Slice LUTs*" $line] || [string match "*Slice Registers*" $line] ||
        [string match "*Block RAM Tile*" $line] || [string match "*DSPs*" $line]} {
        puts "PNR $line"
    }
}
set path [get_timing_paths -delay_type max]
puts "PNR PATH worst slack [get_property SLACK $path] ns, levels [get_property LOGIC_LEVELS $path]"
puts "PNR DONE"
