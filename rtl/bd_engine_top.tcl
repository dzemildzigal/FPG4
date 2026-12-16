# bd_engine_top.tcl
#
# ONE TIME MIGRATION: swap the block design's module reference from `fwd_top_bd` (8-bit AXI-Lite) to `engine_top_bd`
# (12-bit AXI-Lite), and write the change back into `rtl/fwd.bd`.
#
# WHY. After the one-engine refactor `engine_top` is THE machine: the streaming inference path and the training path on
# ONE `engine_core` instance. The block design still holds a module reference to the old `fwd_top_bd`. This script
# deletes the old cell, builds `fwdtop` again from `top/engine_top_bd.v`, reconnects the five nets and the address
# segment, validates, and copies the saved `fwd.bd` back over `rtl/fwd.bd`.
#
# THE CELL NAME STAYS `fwdtop`, so the generated wrapper, the nets and the PYNQ driver keep their names.
#
# IT RUNS IN ITS OWN PROJECT DIRECTORY (`../bdmig_et`), like the two stream migrations, so it cannot collide with
# `xsim.dir` in `rtl/` while the gate runs.
#
# RUN:  vivado -mode batch -source bd_engine_top.tcl -notrace

set root    [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig_et"]

file delete -force $projdir
create_project -force bdmig_et $projdir/mig -part xc7z020clg400-1

# THE RTL COMES FIRST, because a module reference cannot be resolved without the module it names. The sources live in
# folders now, so the folder list is written out, exactly as `syn.tcl` and `bd_top.tcl` list them.
set sv {}
foreach _d {package number datapath encoder engine memory stream registers top} {
    foreach _f [glob -nocomplain $root/$_d/*.sv] {
        if {![string match "tb_*" [file tail $_f]]} { lappend sv $_f }
    }
}
add_files -norecurse $sv
foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
add_files -norecurse $root/top/engine_top_bd.v

# THE COMMITTED `.bd` ONLY REGISTERS IF IT SITS IN THE SOURCES TREE BEFORE `add_files`.
file mkdir $projdir/mig/bdmig_et.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig_et.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig_et.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

puts "BDMIG_ET old cell : [get_bd_cells -quiet fwdtop]"
puts "BDMIG_ET old pins : [get_bd_intf_pins -quiet fwdtop/*]"

# 1  THE CELL IS REMOVED, and with it the nets that used to join it.
if {[llength [get_bd_cells -quiet fwdtop]]} { delete_bd_objs [get_bd_cells fwdtop] }
catch { update_module_reference -quiet [get_files engine_top_bd.v] } uret
puts "BDMIG_ET update_module_reference -> $uret"

# 2  THE CELL IS BUILT AGAIN FROM THE RTL.
create_bd_cell -type module -reference engine_top_bd fwdtop

# 3  THE WIRING. `clr` IS ACTIVE HIGH AND TIES TO GROUND, not to `peripheral_aresetn`, which is active low.
proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "BDMIG_ET SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}
trynet fwdtop/clk ps/FCLK_CLK0
trynet fwdtop/clr gnd/dout
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI]      [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S]  [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axis_result] [get_bd_intf_pins dma/S_AXIS_S2MM]

# 4  THE REGISTER SEGMENT AT THE SAME OFFSET, 4K so the whole 12-bit window is mapped.
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "BDMIG_ET fwdtop rebuilt, segment reassigned at 0x43C00000"
puts "BDMIG_ET clk association = [get_property -quiet CONFIG.ASSOCIATED_BUSIF [get_bd_pins fwdtop/clk]]"

# 5  THE CLOCK DOMAIN OF A MODULE REFERENCE INTERFACE IS A PROPERTY, NOT A NET (same as the stream migration).
foreach ifp {fwdtop/m_axis_result fwdtop/s_axis fwdtop/s_axil} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "BDMIG_ET clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

# 6  THE PROOF GOES IN THE LOG.
puts "BDMIG_ET axil pins  = [get_bd_intf_pins -quiet fwdtop/s_axil]"
puts "BDMIG_ET awaddr pin  = [get_bd_pins -quiet fwdtop/s_axil_awaddr]"
puts "BDMIG_ET ms2s pins   = [get_bd_intf_pins dma/M_AXIS_MM2S]"
puts "BDMIG_ET s2mm pins   = [get_bd_intf_pins dma/S_AXIS_S2MM]"
puts "BDMIG_ET segments    = [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]]"

validate_bd_design
save_bd_design

# 7  IT LIVES HERE AFTER THIS, and `bd_top.tcl` needs no change at all.
file copy -force $projdir/mig/bdmig_et.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "BDMIG_ET WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "BDMIG_ET DONE"
