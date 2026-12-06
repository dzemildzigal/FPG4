# pnr_forward.tcl: place and route of the forward engine on the part the board carries.
#
# The engine has no board pins yet: the ports are the stream in, the descriptor, the bias and the stream out, and
# the processing system will drive them. So this run reports what the fabric costs and how fast the internal paths
# are, and it does not claim a working input output interface. `-max_dsp 0` keeps the promise that the datapath is
# pure logic.
set part xc7z020clg400-1
# THE FILE LIST IS EXPLICIT. `glob ./*.sv` picks up testbenches and stale copies that happen to sit in the same
# directory, and a testbench has no clock port, so the run dies on an unrelated file.
read_verilog -sv package/fpg4_pkg.sv number/payload_dec.sv number/payload_carry16.sv datapath/align_shift.sv number/scale_prod.sv datapath/term_mul.sv \
               datapath/acc48.sv datapath/block_sum_tree.sv datapath/lane.sv datapath/lane_array.sv memory/tile_mem.sv stream/dma_bridge.sv \
               engine/forward_seq.sv datapath/acc_store.sv stream/out_path.sv engine/fwd_engine.sv
# OUT OF CONTEXT, because the engine has 515 ports and the part has 200 pins. Out of context marks every port
# internal, so placement is about the fabric and not about a board that does not exist yet. The first attempt
# without it stopped with `IO Placement failed due to overutilization`.
synth_design -top fwd_engine -part $part -max_dsp 0 -mode out_of_context \
             -generic AW=10 -generic DEPTH=1024 -generic LANES=4 -generic P_EXP=40
# THE CLOCK IS CREATED AFTER THE DESIGN EXISTS. `create_clock` on a port needs an elaborated design, and before
# `synth_design` there is none: the run stopped with "No open project".
create_clock -period 10.000 -name clk [get_ports clk]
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
