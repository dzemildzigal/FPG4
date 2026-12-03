# bd_mm2s64.tcl
#
# ONE TIME MIGRATION: widen the input stream from thirty two bits to sixty four, and write the change back into
# `rtl/fwd.bd`.
#
# WHY. `axis_block_asm` needs seventeen bytes per block and the engine takes one block per clock. A four byte beat gives
# 4/17 of a block per clock, which is 0.235, and the engine asks for 0.238. Measured on silicon: the stream ran at
# 335 MB/s against its own 400 MB/s ceiling and the engine waited sixteen per cent of the wall time. Eight bytes per beat
# doubles that ceiling. See docs/rtl-plan.md section 5.43.
#
# WHAT IT CHANGES, in order:
#   1  the input stream is disconnected from `fwdtop`, because its width is about to change under it
#   2  `c_m_axis_mm2s_tdata_width` on `dma` goes from 32 to 64. The MM2S stream is an OUTPUT of the DMA, so the parameter
#      is `c_m_axis_...`. The S2MM side is `c_s_axis_s2mm_tdata_width` because that stream is an INPUT. Getting this
#      backwards is a recorded fault.
#   3  `fwdtop` is refreshed from `fwd_top_bd.v`, which now declares `s_axis_tdata [63:0]` and `s_axis_tkeep [7:0]`
#   4  the cell is deleted and built again from the RTL, because a module reference's `CLK_DOMAIN` is read only and
#      refreshing in place leaves the interfaces unassociated
#   5  both streams, the clock, the clear and the two address segments are reconnected
#   6  the design is validated and saved, and the saved `.bd` is copied back over `rtl/fwd.bd`
#
# IT RUNS IN ITS OWN PROJECT DIRECTORY. The gate runs `xsim.dir` in `rtl/`. A second Vivado process in the same directory
# while the gate runs is a fault I have already committed twice. This one lives in `../bdmig64/`, and the S2MM migration
# lived in `../bdmig/`, so neither can collide with the gate or with the other.

set root    [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig64"]

file delete -force $projdir
create_project -force bdmig64 $projdir/mig -part xc7z020clg400-1

# THE RTL COMES FIRST, because a module reference cannot be resolved without the module it names.
set sv [glob -nocomplain $root/*.sv]
add_files -norecurse $sv
foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
add_files -norecurse $root/fwd_top_bd.v

# THE COMMITTED `.bd` ONLY REGISTERS IF IT SITS IN THE SOURCES TREE BEFORE `add_files`.
file mkdir $projdir/mig/bdmig64.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

puts "MM2S64 before: c_m_axis_mm2s_tdata_width = [get_property CONFIG.c_m_axis_mm2s_tdata_width [get_bd_cells dma]]"

# 1  THE STREAM IS DISCONNECTED BEFORE ITS WIDTH CHANGES. A connected interface at the old width refuses the new one.
set old_net [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins -quiet dma/M_AXIS_MM2S]]
if {$old_net ne ""} { delete_bd_objs $old_net }

# 2  THE WIDTH. The parameter is named for the DMA's own direction, so an output stream is `c_m_axis_`.
set_property CONFIG.c_m_axis_mm2s_tdata_width {64} [get_bd_cells dma]
puts "MM2S64 after:  c_m_axis_mm2s_tdata_width = [get_property CONFIG.c_m_axis_mm2s_tdata_width [get_bd_cells dma]]"
puts "MM2S64 s2mm kept at c_s_axis_s2mm_tdata_width = [get_property CONFIG.c_s_axis_s2mm_tdata_width [get_bd_cells dma]]"

# 3  THE MODULE DEFINITION IS REFRESHED BEFORE ANY CELL IS MADE FROM IT.
update_module_reference -quiet [get_files fwd_top_bd.v]

# 4  THE CELL IS BUILT AGAIN FROM THE RTL. Its port list changed, and a module reference's clock association comes with
# the ports and cannot be patched afterwards.
if {[llength [get_bd_cells -quiet fwdtop]]} { delete_bd_objs [get_bd_cells fwdtop] }
create_bd_cell -type module -reference fwd_top_bd fwdtop

# 5  THE WIRING. `clr` IS ACTIVE HIGH AND TIES TO GROUND, not to `peripheral_aresetn`, which is active low.
proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "MM2S64 SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}

trynet fwdtop/clk ps/FCLK_CLK0
trynet fwdtop/clr gnd/dout
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI]      [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S]  [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axis_result] [get_bd_intf_pins dma/S_AXIS_S2MM]

# THE REGISTER SEGMENT BELONGED TO THE CELL THAT WAS JUST DELETED, so it is assigned again at the same offset.
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "MM2S64 fwdtop rebuilt, segment reassigned at 0x43C00000"
puts "MM2S64 clk association = [get_property -quiet CONFIG.ASSOCIATED_BUSIF [get_bd_pins fwdtop/clk]]"
update_module_reference -quiet [get_files fwd_top_bd.v]

# THE CLOCK DOMAIN OF A MODULE REFERENCE INTERFACE IS A PROPERTY, NOT A NET. The built design carries
# `fwd_ps_0_FCLK_CLK0` on `s_axis` and `m_axis_result`, and this writes the same value on both.
foreach ifp {fwdtop/m_axis_result fwdtop/s_axis} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "MM2S64 clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

# THE RESULT IS PRINTED, SO THE LOG IS THE PROOF AND NOT MY WORD.
puts "MM2S64 input pins  = [get_bd_intf_pins fwdtop/s_axis]"
foreach p {s_axis_tdata s_axis_tkeep} {
    puts "MM2S64 fwdtop/$p = [get_bd_pins -quiet fwdtop/$p]"
}
puts "MM2S64 ms2s pins   = [get_bd_intf_pins dma/M_AXIS_MM2S]"
puts "MM2S64 s2mm pins   = [get_bd_intf_pins dma/S_AXIS_S2MM]"
puts "MM2S64 segments    = [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]]"

validate_bd_design
save_bd_design

# 6  IT LIVES HERE AFTER THIS, and `bd_top.tcl` needs no change at all.
file copy -force $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "MM2S64 WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "MM2S64 DONE"
