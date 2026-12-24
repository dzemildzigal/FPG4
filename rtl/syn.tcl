# rtl/syn.tcl
#
# The out of context synthesis gate of docs/rtl-plan.md. Every build step must pass two things here:
#   1. the report exists and holds LUT6, FF, and Fmax
#   2. DSP48E1 count is 0
# Step 0 has no arithmetic, so its numbers are all zero by construction. What step 0 proves is that the flow
# runs on this machine and that the report can be read. Step 1 measures the six parts one at a time.
#
#   vivado -mode batch -source syn.tcl -tclargs pkg_probe
#
# A BLOCK WITH A PARAMETER IS SYNTHESISED AT EACH SETTING, so the trade is measured and not argued. The second argument
# carries `NAME=VALUE` pairs separated by commas, and the third is a tag that keeps the reports apart.
#
#   vivado -mode batch -source syn.tcl -tclargs enc_block "UNITS=16 QUNITS=2" u16q2
#
# THE PAIRS ARE SEPARATED BY SPACES AND THE WHOLE GROUP IS ONE QUOTED ARGUMENT. A comma was my first separator, and
# `cmd` splits on the comma before Vivado sees it, so the run read `UNITS=` with no value and synthesis failed on a
# range of width zero.
set TOP [expr {$argc > 0 ? [lindex $argv 0] : "payload_dec"}]
set PARAMS [expr {$argc > 1 ? [lindex $argv 1] : ""}]
set TAG [expr {$argc > 2 ? "_[lindex $argv 2]" : ""}]
set DIRECTIVE [expr {$argc > 3 ? [lindex $argv 3] : ""}]
set PART xc7z020clg400-1
set_param general.maxThreads 16
puts "SYN THREADS [get_param general.maxThreads]"
set OUT [file normalize "./out_syn"]

file mkdir $OUT
# Every block in this directory, so a new file needs no edit here. The testbenches live in tb/ and are not
# read, and the top is chosen on the command line.
# BENCHES LIVE IN tb/ AND ARE NOT READ. Copies of four old benches sat in this directory and the glob picked them up, so
# `synth_design` failed on `foreach` loops written for a simulator. A build that fails on a file nobody wants is a build
# that wastes an hour, so the filter is here and not in the operator's head.
set _src {}
# THE SOURCES LIVE IN FOLDERS NOW, and this glob cannot be recursive: `exp/` holds experiment files that
# are not part of any build and `tb/` holds benches, so the folder list is written out and nothing else is
# read. A recursive glob that picked up `exp/lane3.sv` would fail synth_design an hour into a build.
foreach _d {package number datapath encoder engine memory stream registers top} {
  foreach _f [glob -nocomplain $_d/*.sv] {
    if {![string match "tb_*" [file tail $_f]]} { lappend _src $_f }
  }
}
read_verilog -sv $_src
# THE CLOCK CONSTRAINT MUST BE LOADED BEFORE `synth_design`, because Vivado synthesis is timing-driven
# only when it sees the clock during synthesis. A constraint created after `synth_design` only changes
# the report and leaves the netlist unoptimized. An XDC file does not support `if`, so this script
# finds the top module port list and writes the one constraint that matches the block.
set _has_clk 0
foreach _f $_src {
  set _fh3 [open $_f r]
  set _txt [read $_fh3]
  close $_fh3
  set _pos [regexp -indices -inline "module\\s+${TOP}\\M" $_txt]
  if {[llength $_pos] > 0} {
    set _rest [string range $_txt [lindex [lindex $_pos 0] 1] end]
    set _semi [string first ");" $_rest]
    if {$_semi >= 0} {
      set _hdr [string range $_rest 0 [expr {$_semi + 1}]]
    } else {
      set _hdr $_rest
    }
    if {[regexp {\mclk\M} $_hdr]} { set _has_clk 1 }
    break
  }
}
set _xdc [file normalize "$OUT/timing_$TOP$TAG.xdc"]
set _fh [open $_xdc w]
if {$_has_clk} {
  puts $_fh {create_clock -period 4.000 -name clk [get_ports clk]}
} else {
  puts $_fh {set_max_delay 4.000 -from [all_inputs] -to [all_outputs]}
}
close $_fh
read_xdc $_xdc
# THE PARAMETERS GO IN ON `synth_design`, because a parameter decides which logic is built at all. `chparam` is a
# Vitis HLS command and Vivado answers `invalid command name "chparam"`, so the pairs become the `-generic` list.
set _gen {}
if {$PARAMS ne ""} {
  foreach _kv [split [string map {"," " "} $PARAMS]] {
    lappend _gen $_kv
    puts "SYN PARAM $TOP [lindex [split $_kv "="] 0] = [lindex [split $_kv "="] 1]"
  }
}
# -max_dsp 0 is a project rule, not a preference: the datapath must hold zero DSP48E1 slices. This
# makes the tool prove it instead of letting a multiply fall into one.
puts "SYN GENERICS $TOP $_gen"
set _dir {}
if {$DIRECTIVE ne ""} { set _dir [list -directive $DIRECTIVE]; puts "SYN DIRECTIVE $DIRECTIVE" }
if {[llength $_gen] > 0} {
  synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy full -max_dsp 0 -global_retiming off -generic $_gen {*}$_dir
} else {
  synth_design -top $TOP -part $PART -mode out_of_context -flatten_hierarchy full -max_dsp 0 -global_retiming off {*}$_dir
}
# The clock or input-to-output constraint is already loaded before synthesis. Print the clocks so
# the log shows that the timing-driven synthesis run saw them.
set _clks [get_clocks -quiet]
if {[llength $_clks] > 0} {
  puts "SYN CLOCKS $TOP $_clks"
} else {
  puts "SYN NOTE $TOP has no clock port, so only the input-to-output constraint was used"
}
report_utilization -file $OUT/util_$TOP$TAG.rpt
report_utilization -hierarchical -file $OUT/hier_$TOP$TAG.rpt
report_timing_summary -file $OUT/timing_$TOP$TAG.rpt -delay_type max
# ALL FAILING ENDPOINTS, ONE PATH EACH, so the next worst path is named without a second run.
report_timing -delay_type max -slack_lesser_than 0.0 -max_paths 500 -nworst 1 -file $OUT/fail_$TOP$TAG.rpt
# THE COUNTS COME FROM VIVADO'S OWN UTILIZATION REPORT, not from counting primitives. Counting LUT
# primitives over-counts any block that contains a carry chain, because the sum logic of a CARRY4 is counted
# twice. Measured on acc48: the primitive count said 146 and this report says 98. The report is the truth.
proc util_num {file key} {
    set fh [open $file r]
    while {[gets $fh line] >= 0} {
        if {[string first $key $line] >= 0} {
            set field [string trim [lindex [split $line "|"] 2]]
            regsub -all {[^0-9]} $field "" field
            close $fh
            return $field
        }
    }
    close $fh
    return -1
}
set lut  [util_num $OUT/util_$TOP$TAG.rpt "Slice LUTs"]
set ff   [util_num $OUT/util_$TOP$TAG.rpt "Register as Flip Flop"]
set dsp  [llength [get_cells -hier -filter {REF_NAME =~ DSP48*}]]
set bram [llength [get_cells -hier -filter {REF_NAME =~ RAMB*}]]
set fh [open $OUT/area_$TOP$TAG.txt w]
puts $fh "top $TOP"
puts $fh "lut  $lut"
puts $fh "ff   $ff"
puts $fh "dsp  $dsp"
puts $fh "bram $bram"
close $fh
# A block with no clock still has a path. Ask for it as one combinatorial path from every input to every
# output, constrained to the 4 ns of the 250 MHz target, then print the delay and the logic levels.
set _p [get_timing_paths -delay_type max -max_paths 1]
if {[llength $_p] > 0} {
    puts "SYN PATH $TOP [format %.3f [get_property DATAPATH_DELAY $_p]] ns levels [get_property LOGIC_LEVELS $_p]"
}

write_checkpoint -force $OUT/$TOP$TAG.dcp
puts "SYN AREA $TOP$TAG lut $lut ff $ff dsp $dsp bram $bram"
puts "SYN DONE $TOP$TAG"
