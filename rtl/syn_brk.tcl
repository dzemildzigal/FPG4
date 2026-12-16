# syn_brk.tcl -- the per-instance area map of a top, for the area fight.
#
# Same sources and same rules as syn.tcl, with one difference: the hierarchy is NOT flattened, so
# `report_utilization -hierarchical` gives LUT, FF and BRAM per instance. syn.tcl stays the gate's area report.
#   vivado -mode batch -source syn_brk.tcl -tclargs engine_top
set TOP [expr {$argc > 0 ? [lindex $argv 0] : "engine_top"}]
set PART xc7z020clg400-1
set OUT [file normalize "./out_syn"]
file mkdir $OUT
set _src {}
foreach _d {package number datapath encoder engine memory stream registers top} {
  foreach _f [glob -nocomplain $_d/*.sv] {
    if {![string match "tb_*" [file tail $_f]]} { lappend _src $_f }
  }
}
read_verilog -sv $_src
synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy none -max_dsp 0
report_utilization -hierarchical -file $OUT/hier_$TOP.rpt
report_utilization -file $OUT/util_brk_$TOP.rpt
puts "BRK DONE $TOP"
