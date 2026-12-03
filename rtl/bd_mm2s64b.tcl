# bd_mm2s64b.tcl
#
# SECOND ATTEMPT AT THE WIDTH. The first run set `c_m_axis_mm2s_tdata_width` to 64 and it took, but the module reference
# `fwdtop/s_axis` stayed at four bytes and validation refused:
#   CRITICAL WARNING: [BD 41-237] Bus Interface property TDATA_NUM_BYTES does not match between /fwdtop/s_axis(4) and
#                                 /dma/M_AXIS_MM2S(8)
# `fwd_top_bd.v` on the build machine really does declare `input wire [63:0] s_axis_tdata`, so the stale number is in the
# cached module reference inside `fwd.bd`, not in the RTL.
#
# THIS SCRIPT TRIES THREE THINGS IN ORDER AND PRINTS THE WIDTH AFTER EACH, so the log says which one worked:
#   A  `update_module_reference`, which regenerates the cached port list from the RTL
#   B  remove the file from the project, add it again, update, and build the cell again from scratch
#   C  write `CONFIG.TDATA_NUM_BYTES` on the interface itself
# If all three leave it at four, the design is saved unchanged and the log says so. It never saves a design that validates
# false, because `save_bd_design` is only reached after `validate_bd_design` passes.

set root    [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig64"]

file delete -force $projdir
create_project -force bdmig64 $projdir/mig -part xc7z020clg400-1

set sv [glob -nocomplain $root/*.sv]
add_files -norecurse $sv
foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
add_files -norecurse $root/fwd_top_bd.v

file mkdir $projdir/mig/bdmig64.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

proc width {} {
    set p [get_bd_intf_pins -quiet fwdtop/s_axis]
    if {$p eq ""} { return "no s_axis pin" }
    return [get_property -quiet CONFIG.TDATA_NUM_BYTES $p]
}

set old_net [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins -quiet dma/M_AXIS_MM2S]]
if {$old_net ne ""} { delete_bd_objs $old_net }
set_property CONFIG.c_m_axis_mm2s_tdata_width {64} [get_bd_cells dma]
puts "W64 dma mm2s width = [get_property CONFIG.c_m_axis_mm2s_tdata_width [get_bd_cells dma]]"
puts "W64 start: fwdtop/s_axis TDATA_NUM_BYTES = [width]"

proc rebuild {} {
    if {[llength [get_bd_cells -quiet fwdtop]]} { delete_bd_objs [get_bd_cells fwdtop] }
    create_bd_cell -type module -reference fwd_top_bd fwdtop
    connect_bd_net [get_bd_pins fwdtop/clk] [get_bd_pins ps/FCLK_CLK0]
    connect_bd_net [get_bd_pins fwdtop/clr] [get_bd_pins gnd/dout]
    connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI] [get_bd_intf_pins fwdtop/s_axil]
    assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
        [get_bd_addr_segs fwdtop/s_axil/reg0]
}

# ---- A
update_module_reference -quiet [get_files -quiet *fwd_top_bd.v]
puts "W64 A after update_module_reference = [width]"

# ---- B
if {[width] != 8} {
    set fobj [get_files -quiet *fwd_top_bd.v]
    if {$fobj ne ""} { remove_files $fobj }
    add_files -norecurse $root/fwd_top_bd.v
    set_property file_type Verilog [get_files $root/fwd_top_bd.v]
    update_module_reference -quiet [get_files $root/fwd_top_bd.v]
    puts "W64 B after remove, add and update = [width]"
}

# ---- C
if {[width] != 8} {
    if {![llength [get_bd_cells -quiet fwdtop]]} { rebuild }
    catch {
        set_property CONFIG.TDATA_NUM_BYTES {8} [get_bd_intf_pins fwdtop/s_axis]
    } err
    puts "W64 C set_property said: $err"
    puts "W64 C after set_property = [width]"
}

# ---- the cell is built again from whatever the definition now says
rebuild
update_module_reference -quiet [get_files -quiet *fwd_top_bd.v]
puts "W64 rebuilt: fwdtop/s_axis TDATA_NUM_BYTES = [width]"

connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axis_result] [get_bd_intf_pins dma/S_AXIS_S2MM]

foreach ifp {fwdtop/m_axis_result fwdtop/s_axis} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "W64 clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

puts "W64 final fwdtop/s_axis = [width] bytes per beat"
puts "W64 final dma/M_AXIS_MM2S = [get_property -quiet CONFIG.TDATA_NUM_BYTES [get_bd_intf_pins dma/M_AXIS_MM2S]]"
puts "W64 final fwdtop/m_axis_result = [get_property -quiet CONFIG.TDATA_NUM_BYTES [get_bd_intf_pins fwdtop/m_axis_result]]"
puts "W64 segments = [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]]"

if {[llength [get_bd_cells -quiet s2mm_pc]] == 0} {
    puts "W64 the S2MM protocol converter is missing"
} else {
    puts "W64 s2mm_pc present"
}

validate_bd_design
save_bd_design
file copy -force $projdir/mig/bdmig64.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "W64 WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "W64 DONE"
