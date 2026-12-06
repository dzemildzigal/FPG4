@echo off
REM gate.bat <bench> ... : compile every source, then elaborate and run the named benches.
REM Kept separate from run_all.bat so a single change can be gated in a minute instead of twenty.
REM EVERY SOURCE IS COMPILED, INCLUDING THE ONES NO BENCH INSTANTIATES. `axil_regs.sv` was outside this list and a
REM missing declaration inside it went straight to synthesis, where it cost a twenty minute build to learn. Compiling
REM a file costs seconds; not compiling it costs a build.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
set SRC=fpg4_pkg.sv axil_regs.sv fwd_top.sv axis_gearbox.sv axis_block_asm.sv out_stream.sv payload_dec.sv payload_mul.sv payload_mul16.sv payload_carry16.sv block_sum16.sv block_sum_tree.sv scale_prod.sv term_mul.sv align_shift.sv acc48.sv lane.sv mag48.sv norm_window.sv payload_quant.sv quant_shift.sv amax16.sv amax16p.sv rng.sv scale_snap.sv lane_array.sv tile_mem.sv tile_mem_bank5.sv dma_bridge.sv forward_seq.sv acc_store.sv out_path.sv relu.sv enc_block.sv collector.sv fwd_engine.sv
set TBS=%*
call xvlog.bat --sv %SRC% tb\tb_lane.sv tb\tb_lane_array.sv tb\tb_fwd_engine.sv tb\tb_dma_bridge.sv tb\tb_axis_gearbox.sv tb\tb_tile_mem.sv tb\tb_axis_block_asm.sv tb\tb_out_stream.sv tb\tb_relu.sv tb\tb_enc_block.sv tb\tb_collector.sv tb\tb_amax16p.sv tb\tb_quant_shift.sv tb\tb_payload_quant.sv
if errorlevel 1 goto fail
for %%T in (tb_lane_ue6m2 tb_lane_ue5m3 tb_lane_array_ue6m2 tb_lane_array_ue5m3 tb_fwd_engine tb_dma_bridge tb_axis_gearbox tb_axis_block_asm tb_out_stream tb_tile_mem tb_relu tb_enc_block_ue6m2 tb_enc_block_ue5m3 tb_collector tb_amax16p tb_qshift_ue6m2 tb_qshift_ue5m3 tb_pquant_ue6m2 tb_pquant_ue5m3) do (
  call xelab.bat -debug typical %%T -s snap_%%T
  if errorlevel 1 goto fail
  REM XSIM RETURNS ZERO AFTER A $FATAL. Measured: the bridge bench could not open its vector file, printed Fatal,
  REM and the gate still printed GATES DONE. So the log is searched and not the exit code. A gate that cannot fail
  REM is not a gate.
  call xsim.bat snap_%%T -runall > sim_%%T.log 2>&1
  type sim_%%T.log
  REM FINDSTR RETURNS ZERO WHEN IT FINDS THE STRING, so the two searches read "if not errorlevel 1". My first
  REM version put a bare "if errorlevel 1 goto fail" after the first search, and that fires exactly when the bench
  REM is CLEAN. Measured: the gate stopped after the first bench.
  findstr /C:"Fatal" /C:"FAIL:" sim_%%T.log >nul
  if not errorlevel 1 goto fail
  REM A BENCH MUST PRINT ITS PASS LINE. A bench that dies before its summary has proved nothing.
  findstr /C:" PASS: " sim_%%T.log >nul
  if errorlevel 1 goto fail
)
echo GATES DONE
goto end
:fail
echo GATES FAILED
:end
