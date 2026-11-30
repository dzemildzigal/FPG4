# bd_top.tcl: the block design that puts the forward engine behind the processing system.
#
# WHAT THIS BUILDS. One processing system, one AXI interconnect, and `fwd_top` as an AXI4-Lite slave. The PS drives
# the clock, so there is one clock domain and no synchroniser anywhere. The AXI address of the register file is
# assigned by the interconnect, so the driver on the board reads it from the `.hwh` file and never hard codes it.
#
# WHAT IT DOES NOT BUILD. No DMA, no high performance port, no interrupt. The store loads one byte per AXI write
# through the bridge that already exists, and the accumulators come back four words at a time from the register
# file. That is enough to run the bench case on the board and compare 24 numbers.
#
# RUN:  vivado -mode batch -source bd_top.tcl
set part xc7z020clg400-1

create_project -in_memory -part $part

# THE SYSTEMVERILOG MUST BE IN THE PROJECT BEFORE THE BLOCK DESIGN CAN REFERENCE IT. A module reference is resolved
# by the project's own file set, and manual compile order ignores module references entirely: measured, `Module
# references are not supported in manual compile order mode` and then `Unable to resolve module-source`.
set_property source_mgmt_mode All [current_project]
add_files -norecurse [list \
    fpg4_pkg.sv payload_dec.sv payload_carry16.sv align_shift.sv scale_prod.sv term_mul.sv acc48.sv \
    block_sum_tree.sv lane.sv lane_array.sv tile_mem.sv dma_bridge.sv forward_seq.sv acc_store.sv \
    out_path.sv fwd_engine.sv axil_regs.sv fwd_top.sv ]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ the block design
create_bd_design "fwd"

# The processing system. One master port, one clock at 100 MHz, which is the clock every block was measured at.
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {0} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
] [get_bd_cells ps]

# The engine, as a module reference. Vivado reads the SystemVerilog itself.
create_bd_cell -type module -reference fwd_top fwdtop

# The interconnect carries one master to one slave, so it is depth one and needs no arbitration.
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ic
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] [get_bd_cells ic]

# The reset. The PS provides one, active low, and every AXI block needs it.
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst

# ------------------------------------------------------------------ the wiring
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_GP0] [get_bd_intf_pins ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ic/M00_AXI]   [get_bd_intf_pins fwdtop/s_axil]

connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins ps/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins ic/ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins ic/S00_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins ic/M00_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins fwdtop/clk]
connect_bd_net [get_bd_pins ps/FCLK_CLK0]        [get_bd_pins rst/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/FCLK_RESET0_N]    [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins rst/interconnect_aresetn] [get_bd_pins ic/ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins ic/S00_ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins ic/M00_ARESETN]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins fwdtop/clr]

# The clear input of the register file is active high and the block design keeps it low. The driver clears through
# the CTRL register, which is the port the specification gives.
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 gnd
set_property -dict [list CONFIG.CONST_VAL {0} CONFIG.CONST_WIDTH {1}] [get_bd_cells gnd]

assign_bd_address

# ------------------------------------------------------------------ the build
save_bd_design
validate_bd_design

make_wrapper -files [get_files fwd.bd] -top
add_files -norecurse [make_wrapper -files [get_files fwd.bd] -top]
set_property top fwd_wrapper [current_fileset]

generate_target all [get_files fwd.bd]

synth_design -top fwd_wrapper -part $part -max_dsp 0
opt_design
place_design
route_design
write_debug_probes -force probes.ltx
write_bitstream -force fwd.bit

# ------------------------------------------------------------------ the report, one line each
set util [report_utilization -return_string]
foreach line [split $util "\n"] {
    if {[string match "*Slice LUTs*" $line] || [string match "*Slice Registers*" $line] ||
        [string match "*Block RAM Tile*" $line] || [string match "*DSPs*" $line]} {
        puts "BD $line"
    }
}
set path [get_timing_paths -delay_type max]
puts "BD PATH worst slack [get_property SLACK $path] ns, levels [get_property LOGIC_LEVELS $path]"
puts "BD ADDR [get_property offset [get_bd_addr_segs ps/Data/SEG_fwdtop_s_axil_reg0]]"
puts "BD HW_HANDOFF [get_property DIRECTORY [current_project]]/fwd.sdk"
puts "BD DONE"
