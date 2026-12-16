# bd_rec.tcl
#
# ONE TIME MIGRATION: give `engine_top` an AXI4 record master (`m_axi_rec`) on the PS's third high performance port
# (S_AXI_HP2), so the gradient records go to DDR through ADR-049's fixed-stride layout. The change is written back into
# `rtl/fwd.bd`, the committed architecture; `bd_top.tcl` keeps copying it and needs no change.
#
# WHAT IT CHANGES, in order:
#   1  the fwdtop module reference is refreshed from top/engine_top_bd.v, which grew the nineteen m_axi_rec pins, and
#      the cell is rebuilt from the new definition (the same reason as bd_s2mm.tcl: update_module_reference alone adds
#      pins without their clock association)
#   2  its five existing connections are re-made: clk, clr, s_axil (ic M00), s_axis (dma M_AXIS_MM2S),
#      m_axis_result (dma S_AXIS_S2MM), and the 0x43C00000 register segment is reassigned
#   3  ps gains S_AXI_HP2, 64 bits wide; a new axi_protocol_converter `rec_pc` (AXI4 to AXI3, like s2mm_pc) converts
#      fwdtop/m_axi_rec to ps/S_AXI_HP2; the clocks and resets are connected
#   4  the HP2 DDR segment is assigned into the master's address space
#   5  validate, save, and copy the saved fwd.bd back over rtl/fwd.bd
#
# WHY IT RUNS IN ITS OWN PROJECT DIRECTORY. The gate runs xsim.dir in rtl/, and a second Vivado process in the same
# directory while a gate runs is a fault already committed twice. This project lives in ../bdmig/.

set root   [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig"]

file delete -force $projdir
create_project -force bdmig $projdir/mig -part xc7z020clg400-1

# THE RTL COMES FIRST, because a module reference cannot be resolved without the module it names.
foreach d {package number datapath encoder engine memory stream registers top} {
    set sv [glob -nocomplain $root/$d/*.sv]
    if {[llength $sv] > 0} {
        add_files -norecurse $sv
        foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
    }
}
add_files -norecurse $root/top/engine_top_bd.v

# THE COMMITTED `.bd` ONLY REGISTERS IF IT SITS IN THE SOURCES TREE BEFORE `add_files`.
file mkdir $projdir/mig/bdmig.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

# 1  REFRESH THE MODULE DEFINITION, THEN REBUILD THE CELL FROM IT.
update_module_reference -quiet [get_files engine_top_bd.v]
if {[llength [get_bd_cells -quiet fwdtop]]} {
    delete_bd_objs [get_bd_cells fwdtop]
}
create_bd_cell -type module -reference engine_top_bd fwdtop

# 2  THE EXISTING CONNECTIONS, re-made exactly as they were.
connect_bd_net [get_bd_pins fwdtop/clk] [get_bd_pins ps/FCLK_CLK0]
connect_bd_net [get_bd_pins fwdtop/clr] [get_bd_pins gnd/dout]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI] [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins dma/S_AXIS_S2MM] [get_bd_intf_pins fwdtop/m_axis_result]
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "BD_REC fwdtop rebuilt, segment reassigned at 0x43C00000"

# 3  THE THIRD HIGH PERFORMANCE PORT AND THE PROTOCOL CONVERTER.
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP2 {1} CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64}] [get_bd_cells ps]
set rec_pc [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_protocol_converter:2.1 rec_pc]
set_property CONFIG.MI_PROTOCOL {AXI3} $rec_pc

proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "BD_REC SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}

connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_rec] [get_bd_intf_pins rec_pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins rec_pc/M_AXI] [get_bd_intf_pins ps/S_AXI_HP2]
trynet rec_pc/aclk ps/FCLK_CLK0
trynet rec_pc/aresetn rst/peripheral_aresetn
trynet ps/S_AXI_HP2_ACLK ps/FCLK_CLK0

# THE CLOCK DOMAIN OF A MODULE REFERENCE INTERFACE IS A PROPERTY, NOT A NET.
foreach ifp {fwdtop/s_axil fwdtop/s_axis fwdtop/m_axis_result fwdtop/m_axi_rec} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "BD_REC clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

# 4  THE ADDRESS SEGMENT: find the master's address space by name, assign the HP2 DDR segment into it.
puts "BD_REC address spaces = [get_bd_addr_spaces -quiet]"
set seg [get_bd_addr_segs -quiet ps/S_AXI_HP2/HP2_DDR_LOWOCM]
set spc ""
foreach s [get_bd_addr_spaces -quiet] {
    if {[string match *m_axi_rec* $s]} { set spc $s }
}
puts "BD_REC master space = $spc"
puts "BD_REC hp2 segment  = $seg"
if {$seg ne "" && $spc ne ""} {
    assign_bd_address -target_address_space $spc $seg
    puts "BD_REC assigned $seg into $spc"
} else {
    error "BD_REC cannot assign the HP2 segment: space='$spc' seg='$seg'"
}

validate_bd_design
save_bd_design

# 5  IT LIVES HERE AFTER THIS, and `bd_top.tcl` needs no change at all.
file copy -force $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "BD_REC WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "BD_REC DONE"
