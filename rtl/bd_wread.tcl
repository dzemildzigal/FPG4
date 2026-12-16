# bd_wread.tcl
#
# ONE TIME MIGRATION: refresh the engine_top_bd module reference (it gained the m_axi_w AXI4 read-only interface)
# and connect it to a new PS high-performance port S_AXI_HP3 through an AXI4-to-AXI3 protocol converter `w_pc`.
#
# Existing HP0/HP1 (DMA MM2S/S2MM) and HP2 (record writer) stay as they are. The change is written back into rtl/fwd.bd.
set root    [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig_w"]

file delete -force $projdir
create_project -force bdmig_w $projdir/mig -part xc7z020clg400-1

foreach d {package number datapath encoder engine memory stream registers top} {
    set sv [glob -nocomplain $root/$d/*.sv]
    if {[llength $sv] > 0} {
        add_files -norecurse $sv
        foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
    }
}
add_files -norecurse $root/top/engine_top_bd.v

file mkdir $projdir/mig/bdmig_w.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig_w.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig_w.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "BD_WREAD SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}

# Refresh and rebuild the module reference from the wrapper that now carries m_axi_w.
update_module_reference -quiet [get_files engine_top_bd.v]
if {[llength [get_bd_cells -quiet fwdtop]]} {
    delete_bd_objs [get_bd_cells fwdtop]
}
create_bd_cell -type module -reference engine_top_bd fwdtop

# Re-make the existing connections.
connect_bd_net [get_bd_pins fwdtop/clk] [get_bd_pins ps/FCLK_CLK0]
connect_bd_net [get_bd_pins fwdtop/clr] [get_bd_pins gnd/dout]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI] [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins dma/S_AXIS_S2MM] [get_bd_intf_pins fwdtop/m_axis_result]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_rec] [get_bd_intf_pins rec_pc/S_AXI]
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "BD_WREAD fwdtop rebuilt"

# Enable HP3 and add the read-only protocol converter.
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP3 {1} CONFIG.PCW_S_AXI_HP3_DATA_WIDTH {64}] [get_bd_cells ps]
set w_pc [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_protocol_converter:2.1 w_pc]
set_property CONFIG.MI_PROTOCOL {AXI3} $w_pc
trynet w_pc/aclk ps/FCLK_CLK0
trynet w_pc/aresetn rst/peripheral_aresetn
trynet ps/S_AXI_HP3_ACLK ps/FCLK_CLK0
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_w] [get_bd_intf_pins w_pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins w_pc/M_AXI] [get_bd_intf_pins ps/S_AXI_HP3]

foreach ifp {fwdtop/m_axi_w fwdtop/m_axi_rec} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "BD_WREAD clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

# HP2 (the record writer) was assigned into fwdtop/m_axi_rec before the rebuild; the rebuild deleted that
# assignment, so it is made again here.
set seg2 [get_bd_addr_segs -quiet ps/S_AXI_HP2/HP2_DDR_LOWOCM]
set spc2 ""
foreach s [get_bd_addr_spaces -quiet] {
    if {[string match *m_axi_rec* $s]} { set spc2 $s }
}
if {$seg2 ne "" && $spc2 ne ""} {
    assign_bd_address -target_address_space $spc2 $seg2
    puts "BD_WREAD assigned $seg2 into $spc2"
} else {
    error "BD_WREAD cannot assign the HP2 segment: space='$spc2' seg='$seg2'"
}

set seg [get_bd_addr_segs -quiet ps/S_AXI_HP3/HP3_DDR_LOWOCM]
set spc ""
foreach s [get_bd_addr_spaces -quiet] {
    if {[string match *m_axi_w* $s]} { set spc $s }
}
puts "BD_WREAD master space = $spc"
puts "BD_WREAD hp3 segment  = $seg"
if {$seg ne "" && $spc ne ""} {
    assign_bd_address -target_address_space $spc $seg
    puts "BD_WREAD assigned $seg into $spc"
} else {
    error "BD_WREAD cannot assign the HP3 segment: space='$spc' seg='$seg'"
}

validate_bd_design
save_bd_design
file copy -force $projdir/mig/bdmig_w.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "BD_WREAD WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "BD_WREAD DONE"
