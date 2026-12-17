# bd_wread3.tcl
#
# Migrate the block design to the THREE-PORT weight read path (docs/rtl-plan.md 5.191.5a).
#   port 0 (fwdtop/m_axi_w)  -> existing w_pc -> PS S_AXI_HP3 (dedicated)
#   port 1 (fwdtop/m_axi_w1) -> new int0 S01 + DMA MM2S S00 -> pc -> PS S_AXI_HP0
#   port 2 (fwdtop/m_axi_w2) -> new int1 S01 + DMA S2MM S00 -> s2mm_pc -> PS S_AXI_HP1
#   record writer (fwdtop/m_axi_rec) -> rec_pc -> PS S_AXI_HP2 (unchanged)
#
# The two new AXI4 interconnects each merge one weight read master with one DMA master onto the existing AXI4-to-AXI3
# protocol converter. During weight streaming the DMA channels are idle, so the weight ports see no steady contention.
set root    [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig_w3"]

file delete -force $projdir
create_project -force bdmig_w3 $projdir/mig -part xc7z020clg400-1

foreach d {package number datapath encoder engine memory stream registers top} {
    set sv [glob -nocomplain $root/$d/*.sv]
    if {[llength $sv] > 0} {
        add_files -norecurse $sv
        foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
    }
}
add_files -norecurse $root/top/engine_top_bd.v

file mkdir $projdir/mig/bdmig_w3.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig_w3.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig_w3.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "BD_WREAD3 SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}

# Refresh the module reference and rebuild the fwdtop cell.
update_module_reference -quiet [get_files engine_top_bd.v]
if {[llength [get_bd_cells -quiet fwdtop]]} {
    delete_bd_objs [get_bd_cells fwdtop]
}
create_bd_cell -type module -reference engine_top_bd fwdtop

# Re-make the existing connections to the rebuilt cell.
connect_bd_net [get_bd_pins fwdtop/clk] [get_bd_pins ps/FCLK_CLK0]
connect_bd_net [get_bd_pins fwdtop/clr] [get_bd_pins gnd/dout]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI] [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins dma/S_AXIS_S2MM] [get_bd_intf_pins fwdtop/m_axis_result]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_rec] [get_bd_intf_pins rec_pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_w] [get_bd_intf_pins w_pc/S_AXI]
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "BD_WREAD3 fwdtop rebuilt"

# Disconnect the DMA AXI4 masters from their protocol converters, then insert the two 2-to-1 interconnects.
foreach pin {dma/M_AXI_MM2S dma/M_AXI_S2MM} {
    set n [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins $pin]]
    if {$n ne ""} { delete_bd_objs $n; puts "BD_WREAD3 removed net for $pin" }
}

set int0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 int0]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $int0
set int1 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 int1]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $int1

connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S] [get_bd_intf_pins int0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_w1] [get_bd_intf_pins int0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins int0/M00_AXI] [get_bd_intf_pins pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins int1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axi_w2] [get_bd_intf_pins int1/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins int1/M00_AXI] [get_bd_intf_pins s2mm_pc/S_AXI]

foreach c {int0 int1} {
    foreach pfx {ACLK S00_ACLK S01_ACLK M00_ACLK} {
        catch { trynet $c/$pfx ps/FCLK_CLK0 }
    }
    foreach pfx {ARESETN S00_ARESETN S01_ARESETN M00_ARESETN} {
        catch { trynet $c/$pfx rst/peripheral_aresetn }
    }
}

# The interface clock domain is read-only on a rebuilt module reference; the connection to ps/FCLK_CLK0 sets it.

# Address assignments: each new master needs the DDR segment of the HP port it reaches through its interconnect.
proc assign_seg {spc seg_path} {
    set seg [get_bd_addr_segs -quiet $seg_path]
    if {$seg eq ""} { error "BD_WREAD3 missing segment $seg_path" }
    if {[lsearch -exact [get_bd_addr_spaces -quiet] $spc] < 0} {
        error "BD_WREAD3 missing master address space $spc; spaces=[get_bd_addr_spaces -quiet]"
    }
    assign_bd_address -target_address_space $spc $seg
    puts "BD_WREAD3 assigned $seg_path into $spc"
}
assign_seg /fwdtop/m_axi_w  ps/S_AXI_HP3/HP3_DDR_LOWOCM
assign_seg /fwdtop/m_axi_w1 ps/S_AXI_HP0/HP0_DDR_LOWOCM
assign_seg /fwdtop/m_axi_w2 ps/S_AXI_HP1/HP1_DDR_LOWOCM
assign_seg /fwdtop/m_axi_rec ps/S_AXI_HP2/HP2_DDR_LOWOCM

validate_bd_design
save_bd_design
file copy -force $projdir/mig/bdmig_w3.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "BD_WREAD3 WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "BD_WREAD3 DONE"
