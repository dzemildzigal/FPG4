# syn_brk.tcl -- the per-instance area map of a top, for the area fight.
#   vivado -mode batch -source syn_brk.tcl -tclargs engine_top "LANES=64" l64
set TOP [expr {$argc > 0 ? [lindex $argv 0] : "engine_top"}]
set PARAMS [expr {$argc > 1 ? [lindex $argv 1] : ""}]
set TAG [expr {$argc > 2 ? "_[lindex $argv 2]" : ""}]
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
set _gen {}
if {$PARAMS ne ""} {
  foreach _kv [split [string map {"," " "} $PARAMS]] { lappend _gen $_kv }
}
if {[llength $_gen] > 0} {
  synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy none -max_dsp 0 -generic $_gen
} else {
  synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy none -max_dsp 0
}
report_utilization -hierarchical -file $OUT/hier_$TOP$TAG.rpt
report_utilization -file $OUT/util_brk_$TOP$TAG.rpt
set _p [get_timing_paths -delay_type max -max_paths 1]
if {[llength $_p] > 0} {
  puts "BRK PATH $TOP$TAG [format %.3f [get_property DATAPATH_DELAY $_p]] ns levels [get_property LOGIC_LEVELS $_p]"
}
puts "BRK DONE $TOP$TAG"
