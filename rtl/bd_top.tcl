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
puts "STEP project ready"

# ------------------------------------------------------------------ 2 the sources
add_files -norecurse [list \
    $root/fpg4_pkg.sv $root/payload_dec.sv $root/payload_carry16.sv $root/align_shift.sv \
    $root/scale_prod.sv $root/term_mul.sv $root/acc48.sv $root/block_sum_tree.sv $root/lane.sv \
    $root/lane_array.sv $root/tile_mem.sv $root/dma_bridge.sv $root/forward_seq.sv $root/acc_store.sv \
    $root/out_path.sv $root/fwd_engine.sv $root/axil_regs.sv $root/fwd_top.sv $root/fwd_top_bd.v ]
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
    CONFIG.PCW_USE_S_AXI_HP0 {0} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
] [get_bd_cells ps]

create_bd_cell -type module -reference fwd_top_bd fwdtop

create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ic
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] [get_bd_cells ic]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst

connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_GP0] [get_bd_intf_pins ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI]   [get_bd_intf_pins fwdtop/s_axil]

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

# THE CLEAR INPUT IS HELD LOW AND THE DRIVER CLEARS THROUGH THE CTRL REGISTER, which is the port the register map
# gives. Tying it through a reset would clear the register file on every interconnect reset and lose the setup.
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 gnd
set_property -dict [list CONFIG.CONST_VAL {0} CONFIG.CONST_WIDTH {1}] [get_bd_cells gnd]
connect_bd_net [get_bd_pins gnd/dout] [get_bd_pins fwdtop/clr]

# THE ADDRESS IS PINNED INSIDE THE MASTER'S APERTURE. Auto assignment put the register file at 0x0000_0000, which is
# outside the processing system's window, and the block design warned `no valid addressing path exists` and then
# excluded the slave from every path. 0x43C0_0000 is the usual place for a custom AXI4-Lite slave on this part and it
# sits inside the 1G aperture the master provides.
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
make_wrapper -files [get_files fwd.bd] -top
set wrapper ""
foreach pat {
    $proj/fwd_proj.gen/sources_1/bd/fwd/hdl/fwd_wrapper.v
    $proj/fwd_proj.srcs/sources_1/bd/fwd/hdl/fwd_wrapper.v
} {
    if {$wrapper eq "" && [file exists $pat]} { set wrapper $pat }
}
if {$wrapper eq ""} { error "the block design wrapper does not exist on disk" }
add_files -norecurse -fileset sources_1 $wrapper
update_compile_order -fileset sources_1
puts "STEP wrapper $wrapper"
generate_target all [get_files fwd.bd]

# ------------------------------------------------------------------ 5 the build
set_property top fwd_wrapper [current_fileset]

puts "STEP synthesis"
synth_design -top fwd_wrapper -part $part -max_dsp 0
opt_design
place_design
route_design
write_bitstream -force $root/fwd.bit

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
