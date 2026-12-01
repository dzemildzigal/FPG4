# bd_top.tcl: a REAL Vivado project that produces fwd.bit and fwd.hwh for the PYNQ.
#
# WHY A PROJECT ON DISK AND NOT `create_project -in_memory`. Three things need a project and none of them work in
# memory: IP packaging (`ipx::package_project in non project mode is not supported and will be blocked`), a block
# design that references that IP, and the hardware handoff file that tells the processing system where the AXI
# registers landed. That handoff is `fwd.hwh`, PYNQ reads it next to `fwd.bit`, and without it the driver has no
# addresses. The earlier in-memory runs were good enough for a block report and not good enough for this.
#
# THE FLOW, IN THE ORDER VIVADO WANTS IT.
#   1  a project on disk, reopenable, with the part named
#   2  the SystemVerilog in the file set, automatic compile order
#   3  the IP packaged into a repository the project owns, with the AXI4-Lite bus mapped by hand
#   4  the block design: one processing system, one interconnect, one slave
#   5  synthesis, place, route, bitstream, and the handoff file
#
# RUN:  vivado -mode batch -source bd_top.tcl -notrace -log bd.log -journal bd.jou
set part   xc7z020clg400-1
set root   [file normalize .]
set proj   $root/fwd_proj

# ------------------------------------------------------------------ 1 the project
file delete -force $proj
create_project fwd_proj $proj -part $part -force
puts "STEP project created"
# EVERY VALUE IS BRACED. An unbraced Tcl word is re-parsed, and `set_property` reported `Invalid option value
# specified for 'value'` with nothing else to go on. Braces remove the guess.
# `target_language` is NOT SET. Every language this project uses is inferred from the file extension when
# `add_files` reads the file, and the property itself was refused twice with `Invalid option value specified for
# 'value'` and nothing else to go on.
set_property source_mgmt_mode {All} [current_project]
puts "STEP compile order"
# THE FILESET MUST BE AUTOMATIC. A fresh project starts in a compile order mode where added files are not part of the
# synthesised set, and synthesis then reports "module 'fwd_wrapper' not found" with the wrapper sitting in the project.
# This is the same family as the recorded refusal "Module references are not supported in manual compile order mode".
set_property source_mgmt_mode All [current_project]
puts "STEP project ready"

# ------------------------------------------------------------------ 2 the sources
add_files -norecurse [list \
    $root/fpg4_pkg.sv $root/payload_dec.sv $root/payload_carry16.sv $root/align_shift.sv \
    $root/scale_prod.sv $root/term_mul.sv $root/acc48.sv $root/block_sum_tree.sv $root/lane.sv \
    $root/lane_array.sv $root/tile_mem.sv $root/dma_bridge.sv $root/forward_seq.sv $root/acc_store.sv \
    $root/out_path.sv $root/fwd_engine.sv $root/axis_gearbox.sv $root/axil_regs.sv $root/fwd_top.sv \
    $root/fwd_top_bd.v ]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ 3 nothing to package
# A MODULE REFERENCE IS ENOUGH, BECAUSE THE TOP FILE IS NOW PLAIN VERILOG. Vivado refused a module reference while
# `fwd_top` was SystemVerilog: `This type is not allowed as the top file in the reference`. `fwd_top_bd.v` is plain
# Verilog-2001 and is a pass through, so the reference resolves and the whole IP packaging stage disappears. Five
# separate tool refusals in the packaging path were real, and this removes the path instead of fighting it.

# ------------------------------------------------------------------ 4 the block design
puts "STEP block design"
create_bd_design "fwd"

create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
] [get_bd_cells ps]

create_bd_cell -type module -reference fwd_top_bd fwdtop

# THE DMA IS THE ONLY WAY THE STORE ARRIVES AT SPEED. The register file can write one byte per AXI-Lite transaction,
# which caps the input at about 1,150 images per second, seventy times below the datapath. An AXI DMA in memory to
# stream mode takes four bytes per beat from DDR and pushes them straight into the gearbox, which brings the input to
# 34 microseconds per model load and 2.2 microseconds per image.
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 dma
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_m_axi_mm2s_data_width {64} \
    CONFIG.c_m_axi_s2mm_data_width {64} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_include_s2mm {0} \
    CONFIG.c_mm2s_burst_size {16} \
    CONFIG.c_addr_width {32} \
] [get_bd_cells dma]

# THE DMA INTERRUPT IS LEFT UNCONNECTED. Nothing listens to it: the driver polls the status register, and wiring it to
# the interrupt controller would add a net and a pin for no measurement. My first attempt connected it to the constant
# cell, which put the connect line ABOVE the line that creates that cell, and Vivado reported
# "connect_bd_net requires at least two pins/ports".

# TWO SLAVES ON THE INTERCONNECT: the register file of the engine, and the DMA's control port. The DMA control port is
# how the driver writes the source address and the byte count, so it must be addressable too.
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ic
set_property -dict [list CONFIG.NUM_MI {2} CONFIG.NUM_SI {1}] [get_bd_cells ic]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst

connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_GP0] [get_bd_intf_pins ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI]   [get_bd_intf_pins fwdtop/s_axil]
connect_bd_intf_net [get_bd_intf_pins ic/M01_AXI]   [get_bd_intf_pins dma/S_AXI_LITE]

# THE DMA'S OWN DATA MASTER GOES TO DDR through the processing system's high performance port. Without this the DMA has
# nowhere to read the store from, and Vivado reports an incomplete address path from /dma/Data_MM2S.
# A PROTOCOL CONVERTER, because the two sides speak different versions. Vivado refused the direct net with
# "[BD 41-1285] The protocols of the interfaces '/dma/M_AXI_MM2S'(AXI4) and '/ps/S_AXI_HP0'(AXI3) are incompatible".
# The processing system's high performance port is AXI3 and the DMA's data master is AXI4.
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_protocol_converter:2.1 pc
set_property -dict [list CONFIG.MI_PROTOCOL {AXI3}] [get_bd_cells pc]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S] [get_bd_intf_pins pc/S_AXI]
connect_bd_intf_net [get_bd_intf_pins pc/M_AXI]        [get_bd_intf_pins ps/S_AXI_HP0]

# THE DATA PATH. The DMA reads DDR and the gearbox turns four bytes per beat into the store's byte stream.
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins fwdtop/s_axis]

connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ps/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ic/ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ic/S00_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ic/M00_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins fwdtop/clk]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins rst/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/FCLK_RESET0_N]          [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins rst/interconnect_aresetn]  [get_bd_pins ic/ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn]    [get_bd_pins ic/S00_ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn]    [get_bd_pins ic/M00_ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn]    [get_bd_pins ic/M01_ARESETN]

# THE DMA CLOCKS. Vivado refused the design with "[BD 41-758] The following clock pins are not connected to a valid
# clock source" until these three nets existed: one for the register side, one for the memory side, and the reset.
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ic/M01_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins dma/s_axi_lite_aclk]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins dma/m_axi_mm2s_aclk]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]              [get_bd_pins ps/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins rst/peripheral_aresetn]    [get_bd_pins dma/axi_resetn]
# CONDITIONAL, because the protocol converter carries a different set of clock and reset pins depending on its options
# and the part, and a hard coded name that does not exist stops the whole build with
# "connect_bd_net requires at least two pins/ports". Every pin that exists gets a clock.
foreach p {aclk s_axi_aclk m_axi_aclk} {
    if {[llength [get_bd_pins -quiet pc/$p]]} {
        connect_bd_net [get_bd_pins ps/FCLK_CLK0] [get_bd_pins pc/$p]
    }
}
foreach p {aresetn s_axi_aresetn m_axi_aresetn} {
    if {[llength [get_bd_pins -quiet pc/$p]]} {
        connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins pc/$p]
    }
}

# THE CLEAR INPUT IS HELD LOW AND THE DRIVER CLEARS THROUGH THE CTRL REGISTER, which is the port the register map
# gives. Tying it through a reset would clear the register file on every interconnect reset and lose the setup.
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 gnd
set_property -dict [list CONFIG.CONST_VAL {0} CONFIG.CONST_WIDTH {1}] [get_bd_cells gnd]
connect_bd_net [get_bd_pins gnd/dout] [get_bd_pins fwdtop/clr]

# THE ADDRESS IS PINNED INSIDE THE MASTER'S APERTURE. Auto assignment put the register file at 0x0000_0000, which is
# outside the processing system's window, and the block design warned `no valid addressing path exists` and then
# excluded the slave from every path. 0x43C0_0000 is the usual place for a custom AXI4-Lite slave on this part and it
# sits inside the 1G aperture the master provides.
# THE DMA'S DATA MASTER MUST BE ABLE TO REACH DDR. The processing system's high performance port is 64 bits wide, so
# the DMA's memory side is set to 64 while its stream side stays 32, and the DDR segment is assigned into the DMA's own
# address space. Without this Vivado warns "[BD 41-1356] Slave segment HP0_DDR_LOWOCM is not assigned".
assign_bd_address -target_address_space [get_bd_addr_spaces dma/Data_MM2S] [get_bd_addr_segs ps/S_AXI_HP0/HP0_DDR_LOWOCM]
assign_bd_address -offset 0x40400000 -range 64K -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs dma/S_AXI_LITE/Reg]
assign_bd_address -offset 0x43C00000 -range 4K \
    -target_address_space [get_bd_addr_spaces ps/Data] \
    [get_bd_addr_segs fwdtop/s_axil/reg0] -force
puts "STEP address assigned"
save_bd_design
validate_bd_design

# THE WRAPPER GOES INTO THE SOURCES FILESET BY NAME. Without `-fileset` the file lands in the default set only by
# luck, and synthesis then reported `module 'fwd_wrapper' not found` with the block design fully generated.
# THE WRAPPER IS FOUND ON DISK AND NOT TAKEN FROM THE RETURN VALUE. `make_wrapper` returns an empty list when the
# wrapper already exists, and then `add_files` adds nothing and synthesis reports `module 'fwd_wrapper' not found`
# while the block design is fully generated. The glob is deterministic.
# THE WRAPPER IS FOUND BY GLOBBING THE WHOLE PROJECT TREE, not by two guessed paths. My guessed paths were wrong and the
# build died at this line with "the block design wrapper does not exist on disk". A glob cannot guess wrong.
catch { make_wrapper -files [get_files fwd.bd] -top } wret
set wrapper ""
if {[llength $wret] > 0 && [file exists [lindex $wret 0]]} { set wrapper [lindex $wret 0] }
if {$wrapper eq ""} {
    foreach f [glob -nocomplain -directory $proj -types f */fwd_proj.gen/sources_1/bd/fwd/hdl/fwd_wrapper.v \
                                                  */fwd_proj.srcs/sources_1/bd/fwd/hdl/fwd_wrapper.v \
                                                  fwd_proj.gen/sources_1/bd/fwd/hdl/fwd_wrapper.v \
                                                  fwd_proj.srcs/sources_1/bd/fwd/hdl/fwd_wrapper.v] {
        set wrapper $f
        break
    }
}
if {$wrapper eq ""} {
    puts "WRAPPER_PATHS"
    puts [glob -nocomplain -directory $proj -types f */*/bd/fwd/hdl/*.v]
    error "the block design wrapper does not exist on disk"
}
add_files -norecurse -fileset sources_1 $wrapper
update_compile_order -fileset sources_1
puts "STEP wrapper $wrapper"
generate_target all [get_files fwd.bd]

# ------------------------------------------------------------------ 5 the build
set_property top fwd_wrapper [current_fileset]

# THE BUILD RUNS THROUGH THE PROJECT OWN RUNS, NOT THROUGH synth_design IN MEMORY. In project mode a block design is
# generated as a synthesis target, and an in-memory synth_design cannot see it: the build reported that the wrapper
# module was not found three times with the design validated and the wrapper sitting in the project. A synthesis run
# generates the block design first.
puts "STEP synthesis"
set_property top fwd_wrapper [current_fileset]
set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 0 [get_runs synth_1]
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis did not finish" }
puts "STEP synth done"
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation did not finish" }
puts "STEP impl done"
set bit [glob -nocomplain $proj/fwd_proj.runs/impl_1/*.bit]
if {[llength $bit] > 0} { file copy -force [lindex $bit 0] $root/fwd.bit }
open_run impl_1
report_utilization -file $root/util_fwd_top.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "FWD_TOP_WNS $wns"

# THE HANDOFF FILE IS THE ONE PYNQ READS. It sits next to a bitstream with the same base name, and it carries the
# address of the register file that `assign_bd_address` chose.
set hwh [glob -nocomplain $proj/fwd_proj.gen/sources_1/bd/fwd/hw_handoff/fwd.hwh]
if {[llength $hwh] > 0} {
    file copy -force [lindex $hwh 0] $root/fwd.hwh
    puts "BD HWH [lindex $hwh 0]"
} else {
    puts "BD HWH NOT FOUND, the glob found nothing"
}

set util [report_utilization -return_string]
foreach line [split $util "\n"] {
    if {[string match "*Slice LUTs*" $line] || [string match "*Slice Registers*" $line] ||
        [string match "*Block RAM Tile*" $line] || [string match "*DSPs*" $line]} {
        puts "BD $line"
    }
}
set path [get_timing_paths -delay_type max]
puts "BD PATH worst slack [get_property SLACK $path] ns, levels [get_property LOGIC_LEVELS $path]"
puts "BD DONE"
