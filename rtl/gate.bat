@echo off
REM gate.bat <bench> ... : compile every source, then elaborate and run the named benches.
REM Kept separate from run_all.bat so a single change can be gated in a minute instead of twenty.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
set SRC=fpg4_pkg.sv payload_dec.sv payload_mul.sv payload_mul16.sv payload_carry16.sv block_sum16.sv block_sum_tree.sv scale_prod.sv term_mul.sv align_shift.sv acc48.sv lane.sv mag48.sv norm_window.sv payload_quant.sv amax16.sv rng.sv scale_snap.sv lane_array.sv tile_mem.sv dma_bridge.sv forward_seq.sv acc_store.sv out_path.sv fwd_engine.sv
set TBS=%*
call xvlog.bat --sv %SRC% tb\tb_lane.sv tb\tb_lane_array.sv tb\tb_fwd_engine.sv
if errorlevel 1 goto fail
for %%T in (tb_lane_ue6m2 tb_lane_ue5m3 tb_lane_array_ue6m2 tb_lane_array_ue5m3 tb_fwd_engine) do (
  call xelab.bat -debug typical %%T -s snap_%%T
  if errorlevel 1 goto fail
  call xsim.bat snap_%%T -runall
  if errorlevel 1 goto fail
)
echo GATES DONE
goto end
:fail
echo GATES FAILED
:end
