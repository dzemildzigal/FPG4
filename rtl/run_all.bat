@echo off
REM Every RTL gate at once: the testbenches in xsim, then an out of context synthesis of each block.
REM Run it from this directory. The lane testbench reads the vector files in tb\, which python\lane_vectors.py writes.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
set SRC=fpg4_pkg.sv number\payload_dec.sv number\payload_mul.sv number\payload_mul16.sv number\payload_carry16.sv datapath\block_sum16.sv datapath\block_sum_tree.sv number\scale_prod.sv datapath\term_mul.sv datapath\align_shift.sv datapath\acc48.sv datapath\lane.sv number\mag48.sv number\norm_window.sv number\payload_quant.sv encoder\amax16.sv engine\rng.sv number\scale_snap.sv datapath\lane_array.sv memory\tile_mem.sv stream\dma_bridge.sv engine\forward_seq.sv datapath\acc_store.sv stream\out_path.sv engine\fwd_engine.sv
set TBS=tb\tb_pkg.sv tb\tb_payload_dec.sv tb\tb_payload_mul16.sv tb\tb_block_sum16.sv tb\tb_scale_prod.sv tb\tb_term_mul.sv tb\tb_align_shift.sv tb\tb_acc48.sv tb\tb_lane.sv tb\tb_mag48.sv tb\tb_norm_window.sv tb\tb_payload_quant.sv tb\tb_amax16.sv tb\tb_rng.sv tb\tb_scale_snap.sv tb\tb_lane_array.sv tb\tb_tile_mem.sv tb\tb_dma_bridge.sv tb\tb_fwd_engine.sv
echo === SIM ===
call xvlog.bat --sv %SRC% %TBS%
if errorlevel 1 goto fail
for %%T in (tb_pkg tb_payload_dec tb_payload_mul16 tb_block_sum16 tb_scale_prod tb_term_mul tb_align_shift tb_acc48 tb_lane_ue6m2 tb_lane_ue5m3 tb_mag48 tb_norm_window tb_pquant_ue6m2 tb_pquant_ue5m3 tb_amax16 tb_rng tb_snap_ue6m2 tb_snap_ue5m3 tb_lane_array_ue6m2 tb_lane_array_ue5m3 tb_tile_mem tb_dma_bridge tb_fwd_engine) do (
  call xelab.bat -debug typical %%T -s snap_%%T
  if errorlevel 1 goto fail
)
for %%T in (tb_pkg tb_payload_dec tb_payload_mul16 tb_block_sum16 tb_scale_prod tb_term_mul tb_align_shift tb_acc48 tb_lane_ue6m2 tb_lane_ue5m3 tb_mag48 tb_norm_window tb_pquant_ue6m2 tb_pquant_ue5m3 tb_amax16 tb_rng tb_snap_ue6m2 tb_snap_ue5m3 tb_lane_array_ue6m2 tb_lane_array_ue5m3 tb_tile_mem tb_dma_bridge tb_fwd_engine) do (
  call xsim.bat snap_%%T -runall
)
echo === SYN ===
for %%T in (payload_dec payload_mul payload_mul16 block_sum16 scale_prod term_mul align_shift acc48 lane mag48 norm_window payload_quant amax16 rng scale_snap lane_array tile_mem dma_bridge) do (
  call vivado.bat -mode batch -source syn.tcl -tclargs %%T -nojournal -nolog
)
echo ALL RTL JOBS DONE
goto end
:fail
echo RTL JOBS FAILED
:end
