# bd_s2mm.tcl
#
# ONE TIME MIGRATION: put the results out on an S2MM DMA channel, and write the change back into `rtl/fwd.bd`.
#
# WHY THIS FILE EXISTS. I said the block design had to be edited in the Vivado GUI. That was wrong. Every command below
# is what the GUI issues when a person clicks, and `save_bd_design` writes the result to the same `.bd`. So the committed
# file stays the architecture, `bd_top.tcl` keeps copying it and reading it, and this script runs ONCE and never again.
#
# WHAT IT CHANGES, in order:
#   1  `dma` gains its memory to stream channel: S2MM, 64 bits on the memory side, 64 on the stream side, same burst.
#      THE STREAM SIDE WAS 32, and that made the walk spend four clocks on the four words of one address because a
#      32 bit port carries one word a clock. `out_stream` sends two words a beat now (`rtl-plan` 5.69).
#   2  `ps` gains a second high performance port, S_AXI_HP1, which is the memory side of that channel
#   3  `fwdtop` is refreshed from `fwd_top_bd.v`, which grew the four `m_axis_result` ports today
#   4  the two new interfaces and their clock and reset are connected
#   5  the design is validated and saved, and the saved `.bd` is copied back over `rtl/fwd.bd`
#
# WHY IT RUNS IN ITS OWN PROJECT DIRECTORY. The gate runs `xsim.dir` in `rtl/`. A second Vivado process in the same
# directory while the gate runs is a fault I have already committed twice. This project lives in `../bdmig/`.

set root   [file normalize [file dirname [info script]]]
set projdir [file normalize "$root/../bdmig"]

file delete -force $projdir
create_project -force bdmig $projdir/mig -part xc7z020clg400-1

# THE RTL COMES FIRST, because a module reference cannot be resolved without the module it names.
set sv [glob -nocomplain $root/*.sv]
add_files -norecurse $sv
foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
add_files -norecurse $root/fwd_top_bd.v

# THE COMMITTED `.bd` ONLY REGISTERS IF IT SITS IN THE SOURCES TREE BEFORE `add_files`. This is the rule that cost a
# whole build when it was first written down.
file mkdir $projdir/mig/bdmig.srcs/sources_1/bd/fwd
file copy -force $root/fwd.bd $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd
add_files -norecurse $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd
open_bd_design [get_files fwd.bd]

# THE MODULE DEFINITION IS REFRESHED BEFORE ANY CELL IS MADE FROM IT. The `.bd` carries a cached copy of the wrapper's port
# list and of its clock port's ASSOCIATED_BUSIF. Refreshing after creating the cell is too late: the cell was already built
# from the old definition, which is why `m_axis_result` kept the domain `fwd_clk` while `s_axis` resolved correctly.
update_module_reference -quiet [get_files fwd_top_bd.v]

# 3  THE WRAPPER GREW FOUR PORTS TODAY. `update_module_reference` adds the new pins but NOT their clock association, and
# validation then refuses the design: `AXI interface pin /fwdtop/m_axis_result is not associated to any clock pin`, then
# `Bus Interface property CLK_DOMAIN does not match between /dma/S_AXIS_S2MM(fwd_ps_0_FCLK_CLK0) and
# /fwdtop/m_axis_result(fwd_clk)`. The property is READ ONLY, so it cannot be patched afterwards. What does work is to
# build the cell again from the RTL, which brings every port in with its association, and reconnect the five things it
# owns. That is what happens below.
set has_top [llength [get_bd_cells -quiet fwdtop]]
if {$has_top} {
    delete_bd_objs [get_bd_cells fwdtop]
}
create_bd_cell -type module -reference fwd_top_bd fwdtop
connect_bd_net [get_bd_pins fwdtop/clk] [get_bd_pins ps/FCLK_CLK0]
# `clr` IS ACTIVE HIGH AND THE BUILT DESIGN TIES IT TO GROUND, not to a reset. Tying an active high clear to
# `peripheral_aresetn` is also an active low reset, which validation refuses with `Port/Pin property POLARITY does not
# match between /fwdtop/clr(ACTIVE_HIGH) and /rst/peripheral_aresetn(ACTIVE_LOW)`.
connect_bd_net [get_bd_pins fwdtop/clr] [get_bd_pins gnd/dout]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI] [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]
# THE ADDRESS SEGMENT IS RE-ASSIGNED, because it belonged to the cell that was just deleted. Without this the register
# file has no address and the first read of 0x00 ID returns zero.
assign_bd_address -target_address_space [get_bd_addr_spaces ps/Data] -offset 0x43C00000 -range 4K \
    [get_bd_addr_segs fwdtop/s_axil/reg0]
puts "BD_S2MM fwdtop rebuilt, segment reassigned at 0x43C00000"
puts "BD_S2MM clk association = [get_property -quiet CONFIG.ASSOCIATED_BUSIF [get_bd_pins fwdtop/clk]]"
update_module_reference -quiet [get_files fwd_top_bd.v]

# 1  THE CHANNEL, AND THE ORDER MATTERS. The S2MM parameters DO NOT EXIST until the channel is enabled, so enabling it and
# setting its widths in one `-dict` fails with `Cannot set the parameter c_m_axis_s2mm_tdata_width on /dma. Parameter does
# not exist`, which is exactly what the first run of this script printed. Two calls, in this order, is the fix.
set_property CONFIG.c_include_s2mm {1} [get_bd_cells dma]
# THE STREAM WIDTH PARAMETER IS A SLAVE ON THIS CHANNEL, so it is `c_s_axis_s2mm_tdata_width`, not `c_m_axis_...`. The
# MM2S side is `c_m_axis_mm2s_tdata_width` because that stream is an output. Getting this backwards produced
# `Cannot set the parameter c_m_axis_s2mm_tdata_width on /dma. Parameter does not exist` twice.
set_property -dict [list \
    CONFIG.c_m_axi_s2mm_data_width   {64} \
    CONFIG.c_s_axis_s2mm_tdata_width {64} \
    CONFIG.c_s2mm_burst_size         {16} \
] [get_bd_cells dma]

# THE PINS ARE PRINTED SO THE LOG NAMES THEM, and every connection below tolerates a missing pin instead of aborting the
# whole script on the first one.
foreach p [get_bd_pins -quiet -of_objects [get_bd_cells dma]] { if {[string match *s2mm* $p]} { puts "BD_S2MM pin $p" } }
proc trynet {a b} {
    set pa [get_bd_pins -quiet $a]
    set pb [get_bd_pins -quiet $b]
    if {$pa eq "" || $pb eq ""} { puts "BD_S2MM SKIP $a -> $b, a pin is missing"; return }
    connect_bd_net $pa $pb
}

# 2  THE SECOND MEMORY PORT. The MM2S channel already owns HP0, and one AXI master cannot be shared by two channels.
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP1 {1} CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64}] [get_bd_cells ps]

# 4  THE WIRING. A stream into a DMA needs three things, and a missing one fails validation with a message that does not
# name which: the stream, the clock, and the reset.
connect_bd_intf_net [get_bd_intf_pins fwdtop/m_axis_result] [get_bd_intf_pins dma/S_AXIS_S2MM]
trynet dma/m_axi_s2mm_aclk ps/FCLK_CLK0
# THE PORT HAS ITS OWN CLOCK PIN AND VALIDATION NAMES IT: `The following clock pins are not connected to a valid clock
# source: /ps/S_AXI_HP1_ACLK`. HP0 is already in the FCLK net and HP1 is not, because it did not exist until now.
trynet ps/S_AXI_HP1_ACLK ps/FCLK_CLK0
trynet dma/m_axi_s2mm_aresetn rst/peripheral_aresetn

# THE MEMORY SIDE NEEDS A PROTOCOL CONVERTER, AND THE DESIGN ALREADY PROVES IT. `dma/M_AXI_MM2S` does not reach
# `ps/S_AXI_HP0` directly: it goes through `pc`, which is an `axi_protocol_converter` whose MI_PROTOCOL is AXI3. The PS7
# high performance port is AXI3 and the DMA master is AXI4, so connecting them straight fails with
# `The protocols of the interfaces M_AXI_S2MM (AXI4) and S_AXI_HP1 (AXI3) are incompatible`, which is the second thing
# the first run printed. Same cell, same one parameter, second channel.
set s2mm_pc [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_protocol_converter:2.1 s2mm_pc]
set_property CONFIG.MI_PROTOCOL {AXI3} $s2mm_pc
trynet s2mm_pc/aclk ps/FCLK_CLK0
trynet s2mm_pc/aresetn rst/peripheral_aresetn
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins s2mm_pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins s2mm_pc/M_AXI] [get_bd_intf_pins ps/S_AXI_HP1]

# THE CLOCK DOMAIN OF A MODULE REFERENCE INTERFACE IS A PROPERTY, NOT A NET, and the wrapper declares its own domain name
# in `fwd_top_bd.v`. Validation refuses to join two interfaces in different domains:
# `Bus Interface property CLK_DOMAIN does not match between /dma/S_AXIS_S2MM(fwd_ps_0_FCLK_CLK0) and
# /fwdtop/m_axis_result(fwd_clk)`. The built design already carries fwd_ps_0_FCLK_CLK0 on `s_axis` with value source
# `default_prop`, which is what the GUI filled in when the design was drawn. This writes the same value on both streams.
foreach ifp {fwdtop/m_axis_result fwdtop/s_axis} {
    set pin [get_bd_intf_pins -quiet $ifp]
    if {$pin ne ""} {
        catch { set_property -dict [list CONFIG.CLK_DOMAIN {fwd_ps_0_FCLK_CLK0} CONFIG.FREQ_HZ {100000000}] $pin }
        puts "BD_S2MM clock domain on $ifp = [get_property -quiet CONFIG.CLK_DOMAIN $pin]"
    }
}

# THE RESULT IS PRINTED, SO THE LOG IS THE PROOF AND NOT MY WORD.
puts "BD_S2MM c_include_s2mm = [get_property CONFIG.c_include_s2mm [get_bd_cells dma]]"
puts "BD_S2MM stream pins    = [get_bd_intf_pins dma/S_AXIS_S2MM]"
puts "BD_S2MM memory pins    = [get_bd_intf_pins dma/M_AXI_S2MM]"
puts "BD_S2MM result pins    = [get_bd_intf_pins fwdtop/m_axis_result]"
foreach p {m_axis_result_tdata_tvalid m_axis_result_tdata_tlast} {
    set pin [get_bd_pins -quiet fwdtop/$p]
    puts "BD_S2MM $p = $pin"
}
foreach p {m_axis_result_tdata_tready} {
    puts "BD_S2MM $p = [get_bd_pins -quiet fwdtop/$p]"
}
puts "BD_S2MM segments = [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]]"

# THE MEMORY SEGMENT MUST BE ASSIGNED TO THE NEW ADDRESS SPACE, or validation says `Slave segment
# /ps/S_AXI_HP1/HP1_DDR_LOWOCM is not assigned into address space /dma/Data_S2MM`. This is the Address Editor step, done in
# one line. Without it the channel would have no address to write to and the first transfer would fail on silicon.
set seg [get_bd_addr_segs -quiet ps/S_AXI_HP1/HP1_DDR_LOWOCM]
set spc [get_bd_addr_spaces -quiet dma/Data_S2MM]
if {$seg ne "" && $spc ne ""} {
    assign_bd_address -target_address_space $spc $seg
    puts "BD_S2MM assigned $seg into $spc"
} else {
    puts "BD_S2MM WARNING cannot assign the HP1 segment, seg=$seg space=$spc"
}

validate_bd_design
save_bd_design

# 5  IT LIVES HERE AFTER THIS, and `bd_top.tcl` needs no change at all.
file copy -force $projdir/mig/bdmig.srcs/sources_1/bd/fwd/fwd.bd $root/fwd.bd
puts "BD_S2MM WROTE $root/fwd.bd, [file size $root/fwd.bd] bytes"
puts "BD_S2MM DONE"
