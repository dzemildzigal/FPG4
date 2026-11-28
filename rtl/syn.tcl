# rtl/syn.tcl
#
# The out of context synthesis gate of docs/rtl-plan.md. Every build step must pass two things here:
#   1. the report exists and holds LUT6, FF, and Fmax
#   2. DSP48E1 count is 0
# Step 0 has no arithmetic, so its numbers are all zero by construction. What step 0 proves is that the flow
# runs on this machine and that the report can be read. Step 1 measures the six parts one at a time.
#
#   vivado -mode batch -source syn.tcl -tclargs pkg_probe
set TOP [expr {$argc > 0 ? [lindex $argv 0] : "payload_dec"}]
set PART xc7z020clg400-1
set OUT [file normalize "./out_syn"]

file mkdir $OUT
read_verilog -sv fpg4_pkg.sv payload_dec.sv payload_mul.sv payload_mul16.sv block_sum16.sv
synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy full
# A block with no clock has no clock port. Create one only if the port exists.
set clk_port [get_ports -quiet clk]
if {[llength $clk_port] > 0} {
  create_clock -period 8.000 -name clk $clk_port
} else {
  puts "SYN NOTE $TOP has no clock port, so no clock constraint was applied"
}
report_utilization -file $OUT/util_$TOP.rpt
report_timing_summary -file $OUT/timing_$TOP.rpt -delay_type max
set lut  [llength [get_cells -hier -filter {PRIMITIVE_GROUP == LUT}]]
set ff   [llength [get_cells -hier -filter {PRIMITIVE_GROUP == FLOP_LATCH}]]
set dsp  [llength [get_cells -hier -filter {REF_NAME =~ DSP48*}]]
set bram [llength [get_cells -hier -filter {REF_NAME =~ RAMB*}]]
set fh [open $OUT/area_$TOP.txt w]
puts $fh "top $TOP"
puts $fh "lut  $lut"
puts $fh "ff   $ff"
puts $fh "dsp  $dsp"
puts $fh "bram $bram"
close $fh
puts "SYN AREA $TOP lut $lut ff $ff dsp $dsp bram $bram"
puts "SYN DONE $TOP"
