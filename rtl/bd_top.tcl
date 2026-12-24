# bd_top.tcl: set up the project, read the block design that is committed beside this file, build, and hand off.
#
# THE WORKFLOW, IN HIS WORDS: "there is a .bd file that sets up the arch for the thing, there is a .tcl for setting up
# the project itself. The .bd is the architecture, built once in the GUI, committed. The .tcl only sets up the project,
# adds sources and reads the .bd."
#
# So this script does NOT build the block design. `fwd.bd` beside it holds the architecture: the processing system, the
# interconnect, the DMA, the protocol converter, the reset, the module reference to `engine_top_bd`, and the addresses
#   register file  0x43C00000, range 4K
#   DMA control    0x40400000, range 64K
# The script creates the project, adds the RTL and the block design, generates the targets, and drives the build. If the
# architecture has to change, change it in the GUI and commit `fwd.bd` again.
#
# WHAT STILL HAS TO BE IN THIS SCRIPT, AND WHY.
#
#   source_mgmt_mode All          a module reference is refused in manual compile order mode:
#                                 "Module references are not supported in manual compile order mode"
#   the plain Verilog wrapper     Vivado refused a module reference whose top file is SystemVerilog:
#                                 "This type is not allowed as the top file in the reference". `engine_top_bd.v` is
#                                 Verilog-2001 and passes through, so the whole IP packaging stage disappears.
#   make_wrapper and a glob       `make_wrapper` returns an empty list when the wrapper already exists, and then
#                                 synthesis reports "module 'fwd_wrapper' not found" with the design fully generated.
#   launch_runs, not synth_design in project mode a block design is a synthesis target, and an in-memory `synth_design`
#                                 cannot see it: the build reported the wrapper missing three times.
#   MAX_DSP 0                     the datapath ships with no DSP48E1 in any report.
#
# RUN:  vivado -mode batch -source bd_top.tcl -notrace
set part   xc7z020clg400-1
set root   [file normalize .]
set proj   $root/fwd_proj

# ------------------------------------------------------------------ 1 the project
file delete -force $proj
create_project fwd_proj $proj -part $part -force
puts "STEP project created"
set_property source_mgmt_mode {All} [current_project]
puts "STEP compile order"

# ------------------------------------------------------------------ 2 the sources
add_files -norecurse [list \
    $root/stream/tile_stream_in.sv \
    $root/package/fpg4_pkg.sv $root/number/payload_dec.sv $root/number/payload_carry16.sv $root/datapath/align_shift.sv \
    $root/number/scale_prod.sv $root/datapath/term_mul.sv $root/datapath/acc48.sv $root/datapath/block_sum_tree.sv $root/datapath/lane.sv \
    $root/datapath/lane_array.sv $root/memory/act_store.sv $root/memory/tile_mem.sv $root/memory/tile_mem_bank5.sv $root/memory/tile_mem_bank4.sv $root/memory/tile_bank16.sv $root/stream/axis_block_asm.sv $root/stream/out_stream.sv $root/stream/out_stream512.sv $root/stream/out_stream_wide.sv $root/engine/relu.sv $root/engine/bias_read64.sv $root/encoder/enc_block.sv $root/encoder/enc_block_pipe.sv $root/encoder/enc_block_dual.sv $root/encoder/collector.sv $root/encoder/tile_encode.sv $root/encoder/tile_encode_wide.sv $root/encoder/enc_share.sv $root/encoder/tile_reencode.sv $root/encoder/tile_reencode_wide.sv $root/engine/weight_reencode_loader_wide.sv $root/encoder/amax16.sv $root/encoder/amax16p.sv $root/number/mag48.sv $root/number/norm_window.sv $root/number/payload_quant.sv $root/number/exp2_rom.sv $root/number/exp2_neg.sv $root/number/exp2_neg_pipe.sv $root/number/div_seq.sv $root/number/softmax_row.sv $root/number/softmax_tap.sv $root/number/softmax_row_stream.sv $root/number/hadamard16.sv $root/number/hadamard16_ser.sv $root/datapath/dz_colsum.sv $root/datapath/grad_relu.sv $root/datapath/grad_window.sv $root/datapath/store_step.sv $root/datapath/db_acc.sv $root/datapath/m_ema.sv $root/datapath/v_ema.sv $root/datapath/v_pow_half.sv $root/datapath/adam_delta.sv $root/datapath/step_at.sv $root/datapath/bfp_round.sv $root/datapath/v_store_r6.sv $root/datapath/inject.sv $root/datapath/decode_at_p.sv $root/datapath/store_project.sv $root/datapath/optim_loop.sv $root/datapath/step_walk.sv $root/datapath/train_seq.sv $root/datapath/rec_fetch.sv $root/datapath/rec_buf.sv $root/datapath/opt_engine.sv $root/datapath/opt_seq.sv $root/datapath/opt_serial.sv $root/datapath/opt_iter.sv $root/datapath/opt_compact.sv $root/datapath/opt_shift.sv $root/datapath/opt_shift_fast.sv $root/datapath/opt_bitlen.sv $root/datapath/opt_bitlen_fast.sv $root/datapath/opt_mul16.sv $root/datapath/opt_mul_low4.sv $root/datapath/opt_shift_pipe.sv $root/datapath/opt_shift_bank.sv $root/datapath/opt_vpow.sv $root/datapath/opt_vpow_dual.sv \
    $root/datapath/opt_vpow_bank.sv $root/datapath/opt_vpow_pipe.sv $root/datapath/opt_pair_buf.sv $root/datapath/opt_stream_lib.sv $root/datapath/opt_stream.sv $root/datapath/shift_seq48.sv $root/datapath/opt_rec.sv $root/datapath/grad_rec.sv $root/datapath/grad_rec_ser.sv $root/datapath/lane_feeder.sv $root/datapath/da_feeder.sv $root/datapath/ans_block16.sv $root/datapath/ans_store.sv $root/datapath/stage_seq.sv $root/datapath/stage2_core.sv $root/datapath/rot_mask.sv $root/datapath/dz_chain.sv $root/datapath/train_step.sv $root/datapath/tr_regs.sv $root/top/train_top.sv $root/top/engine_top.sv $root/top/train_s2.sv $root/top/engine_top_s2.sv $root/top/stream_top.sv $root/top/auto_ctrl.sv $root/top/train_aux.sv $root/top/softmax_aux.sv $root/top/softmax_compact.sv $root/top/aux_cpu.sv $root/top/aux_engine.sv $root/top/aux_prog.sv $root/top/aux_tables.sv $root/number/log2_rom.sv $root/number/log2_pair_rom.sv $root/number/log2_q24.sv $root/number/quant_shift.sv $root/number/scale_snap.sv $root/engine/rng.sv $root/datapath/block_sum16.sv $root/number/payload_mul.sv $root/number/payload_mul16.sv $root/stream/dma_bridge.sv $root/engine/engine_core.sv $root/engine/forward_seq.sv $root/engine/rec_axi_rd.sv $root/engine/rec_rd_dual.sv $root/engine/rec_axi_wr.sv $root/engine/rec_wr_dual.sv $root/stream/pack_unpack.sv $root/stream/weight_merge.sv $root/engine/weight_window.sv $root/engine/weight_axi_rd.sv $root/engine/weight_loader.sv $root/stream/weight_merge3.sv $root/stream/stream_mon.sv $root/stream/stream_rd_mux2.sv $root/stream/stream_rd_arb2.sv $root/stream/stream_sched.sv $root/stream/dma_fold_core.sv $root/stream/dma_fold_bd.v $root/stream/pack_unpack3.sv $root/engine/weight_loader3.sv $root/engine/weight_loader3_rec.sv $root/encoder/collector_wide.sv $root/encoder/collector_pipe64.sv $root/encoder/collector_row64.sv $root/datapath/acc_store.sv \
    $root/stream/out_path.sv $root/stream/out_path64.sv $root/stream/out_path_row64.sv $root/engine/fwd_shell.sv $root/engine/fwd_engine.sv $root/engine/layer_seq.sv $root/engine/run_sel.sv $root/engine/dgemm.sv $root/engine/dw_addr.sv $root/engine/da_addr.sv $root/stream/axis_gearbox.sv $root/registers/axil_regs.sv $root/registers/desc_ram.sv \
    $root/top/engine_top_bd.v ]
update_compile_order -fileset sources_1
puts "STEP sources added"

# ------------------------------------------------------------------ 3 the architecture, read from the committed file
if {![file exists $root/fwd.bd]} { error "rtl/fwd.bd is missing: the block design is the architecture and it is committed" }
#
# THE COMMITTED FILE IS PLACED WHERE THE PROJECT KEEPS BLOCK DESIGNS BEFORE IT IS ADDED. `add_files` and even
# `import_files` register NOTHING for a `.bd` given by path: measured, `[get_files -all]` stayed at zero files. The same
# file added from `<project>.srcs/sources_1/bd/fwd/fwd.bd` registers at once. That is the layout Vivado writes itself, so
# the script puts the committed architecture there and then adds it.
set bddir $proj/fwd_proj.srcs/sources_1/bd/fwd
file mkdir $bddir
file copy -force $root/fwd.bd $bddir/fwd.bd
add_files -norecurse -fileset sources_1 $bddir/fwd.bd
update_compile_order -fileset sources_1
set bdfile [get_files fwd.bd]
if {[llength $bdfile] == 0} { error "the project has no fwd.bd after add_files" }
puts "STEP block design added from fwd.bd"

# The design is opened, checked and saved so a broken commit fails here and not four hundred seconds later in synthesis.
open_bd_design $bdfile
validate_bd_design
save_bd_design
close_bd_design [current_bd_design]
puts "STEP block design validated"
if {[info exists ::env(FPG4_VALIDATE_ONLY)] && $::env(FPG4_VALIDATE_ONLY) ne ""} {
    puts "STEP validate only: stop after block design validation"
    exit 0
}

# ------------------------------------------------------------------ 4 the wrapper
catch { make_wrapper -files $bdfile -top } wret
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
generate_target all $bdfile
puts "STEP wrapper $wrapper"

# ------------------------------------------------------------------ 5 the build
set_property top fwd_wrapper [current_fileset]
set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 0 [get_runs synth_1]
# THE OUT-OF-CONTEXT GATE MEASURES THE LANES=64 ENGINE WITH -shreg_min_size 32: delay bits stay in flip flops
# instead of SRL16E, the slice LUTs fall, and the measured netlist is the one that must fit the device. The
# property goes on synth_1 and on every block design synthesis run, like MAX_DSP above.
catch { set_property STEPS.SYNTH_DESIGN.ARGS.SHREG_MIN_SIZE 32 [get_runs synth_1] }
# AND ON EVERY SYNTHESIS RUN THE BLOCK DESIGN CREATES. A module reference is synthesised as its own out-of-context IP
# run (`fwd_fwdtop_0_synth_1`), and it does NOT inherit the top run's MAX_DSP: the first one-engine bitstream came
# back with 16 DSP48E1 in forward_seq's 2-D address multiplies and WNS -1.94 ns through three cascaded DSPs, while
# -max_dsp 0 sat on synth_1 only. Every run gets the rule, and the rule is checked in the routed report afterwards.
# A block design's IPs and module references are synthesised as their own out-of-context runs. They only exist once
# they have been created (generate_target creates the BD IPs' runs, an explicit create_ip_run covers the rest), so the
# runs are made to exist first and the rule is set on every IS_SYNTHESIS run that does.
foreach _ip [get_ips -quiet] {
    set _f [get_property -quiet IP_FILE $_ip]
    if {$_f ne ""} { catch { create_ip_run [get_files -quiet $_f] } }
}
foreach _r [get_runs -filter {IS_SYNTHESIS == 1}] {
    catch { set_property STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 0 $_r }
    # FLATTEN THE MODULE REFERENCE THE SAME WAY THE OUT-OF-CONTEXT GATE DOES. A module reference run uses the
    # default `rebuilt` hierarchy, and on the same RTL it measured 1,147 LUT more than `syn.tcl`'s
    # `-flatten_hierarchy full` (fwd_fwdtop_0 54,982 against syn_l64f 53,835). `full` lets the optimiser remove
    # hierarchy boundary logic, so the board build now measures the design the OOC gate sized.
    catch { set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY full $_r }
    catch { set_property STEPS.SYNTH_DESIGN.ARGS.SHREG_MIN_SIZE 32 $_r }
    puts "STEP max_dsp 0 flatten [get_property -quiet STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY $_r] on $_r"
}

# TWO LOAD CONTROLS, AND THEY EXIST BECAUSE FIVE BUILDS AT ONCE FROZE THIS MACHINE. Five Vivado runs at `-jobs 4` is
# twenty jobs on eight cores, and the host stopped answering. Both default to the old behaviour so nothing changes
# unless the environment asks for it. `FPG4_JOBS` sets the job count and `FPG4_STOP` sets the last step.
set JOBS 16
if {[info exists ::env(FPG4_JOBS)] && $::env(FPG4_JOBS) ne ""} { set JOBS $::env(FPG4_JOBS) }
set STOP write_bitstream
if {[info exists ::env(FPG4_STOP)] && $::env(FPG4_STOP) ne ""} { set STOP $::env(FPG4_STOP) }

# THE PHYSICAL OPTIMISATION HOOK, WHICH IS LEVER FIVE. The gearbox path in build 66 measured 8.638 ns of which 6.663 ns
# was route and only 1.975 ns was logic, and two nets on it carried fanout 111 and fanout 147. `phys_opt_design` has a
# directive that exists for exactly that shape: `AggressiveFanoutOpt` replicates a net that drives too many loads.
# Default is the stock directive, so an unset environment variable changes nothing.
if {[info exists ::env(FPG4_PHYS)] && $::env(FPG4_PHYS) ne ""} {
    set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
    set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE $::env(FPG4_PHYS) [get_runs impl_1]
    puts "STEP phys opt directive $::env(FPG4_PHYS)"
}
# THE PLACE DIRECTIVE IS AN EXPERIMENT LEVER AND IT IS OFF UNLESS THE ENVIRONMENT ASKS FOR IT. Setting the variable
# only when it exists means one script serves every variant and the default build is byte for byte the build that came
# before it. `set FPG4_PLACE=Explore` before vivado turns it on.
if {[info exists ::env(FPG4_PLACE)] && $::env(FPG4_PLACE) ne ""} {
    set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE $::env(FPG4_PLACE) [get_runs impl_1]
    puts "STEP place directive $::env(FPG4_PLACE)"
}
catch { set_param general.maxThreads 16 }
puts "STEP maxThreads [get_param general.maxThreads]"
# The project run executes each step in a child Vivado process. A parent set_param does not reach that
# process, and its measured default was 2 threads. Attach the hook to every step of every run.
set thread_hook $root/maxthreads.tcl
foreach _r [get_runs -filter {IS_SYNTHESIS == 1 || IS_IMPLEMENTATION == 1}] {
    foreach _s {INIT_DESIGN SYNTH_DESIGN OPT_DESIGN PLACE_DESIGN PHYS_OPT_DESIGN ROUTE_DESIGN POST_ROUTE_PHYS_OPT_DESIGN WRITE_BITSTREAM} {
        catch { set_property STEPS.$_s.TCL.PRE $thread_hook $_r }
    }
}
puts "STEP thread hook $thread_hook on all runs"
puts "STEP synthesis jobs $JOBS stop $STOP"
# RUN THE OUT-OF-CONTEXT DEPENDENCY SYNTHESES ONE AT A TIME.
# The host froze twice with Kernel-Power 41 when launch_runs synth_1 started all twelve child synth runs at once:
# the large module reference fwd_fwdtop_0_synth_1 and synth_1 ran together and the machine stopped answering.
# Each child still gets general.maxThreads 16 from maxthreads.tcl. The main synth_1 and impl_1 runs keep -jobs 8.
set _top_synth [get_runs synth_1]
foreach _r [get_runs -filter {IS_SYNTHESIS == 1}] {
    if {$_r eq $_top_synth} { continue }
    puts "STEP ooc synth [get_property NAME $_r]"
    launch_runs $_r -jobs 1
    wait_on_run $_r
    if {[get_property PROGRESS $_r] ne "100%"} { error "out-of-context synthesis failed: [get_property NAME $_r]" }
}
puts "STEP ooc synths done"
launch_runs synth_1 -jobs $JOBS
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis did not finish" }
puts "STEP synth done"
launch_runs impl_1 -to_step $STOP -jobs $JOBS
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation did not finish" }
puts "STEP impl done"

# ------------------------------------------------------------------ 6 the handoff
set bit [glob -nocomplain $proj/fwd_proj.runs/impl_1/*.bit]
if {[llength $bit] > 0} { file copy -force [lindex $bit 0] $root/fwd.bit }
set hwh [glob -nocomplain $proj/fwd_proj.gen/sources_1/bd/fwd/hw_handoff/fwd.hwh]
if {[llength $hwh] > 0} {
    file copy -force [lindex $hwh 0] $root/fwd.hwh
    puts "BD HWH [lindex $hwh 0]"
} else {
    puts "BD HWH NOT FOUND, the glob found nothing"
}

open_run impl_1
report_utilization -file $root/util_fwd_top.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "FWD_TOP_WNS $wns"
set util [report_utilization -return_string]
foreach line [split $util "\n"] {
    if {[string match "*Slice LUTs*" $line] || [string match "*Slice Registers*" $line] ||
        [string match "*Block RAM Tile*" $line] || [string match "*DSPs*" $line]} {
        puts "BD $line"
    }
}
set path [get_timing_paths -delay_type max]
puts "BD PATH worst slack [get_property SLACK $path] ns, levels [get_property LOGIC_LEVELS $path]"
