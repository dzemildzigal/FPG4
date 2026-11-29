@echo off
REM Every RTL gate at once: the testbenches in xsim, then an out of context synthesis of each block.
REM Run it from this directory. The lane testbench reads the vector files in tb\, which python\lane_vectors.py writes.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
set SRC=fpg4_pkg.sv payload_dec.sv payload_mul.sv payload_mul16.sv payload_carry16.sv block_sum16.sv block_sum_tree.sv scale_prod.sv term_mul.sv align_shift.sv acc48.sv lane.sv
set TBS=tb\tb_pkg.sv tb\tb_payload_dec.sv tb\tb_payload_mul16.sv tb\tb_block_sum16.sv tb\tb_scale_prod.sv tb\tb_term_mul.sv tb\tb_align_shift.sv tb\tb_acc48.sv tb\tb_lane.sv
echo === SIM ===
call xvlog.bat --sv %SRC% %TBS%
if errorlevel 1 goto fail
for %%T in (tb_pkg tb_payload_dec tb_payload_mul16 tb_block_sum16 tb_scale_prod tb_term_mul tb_align_shift tb_acc48 tb_lane_ue6m2 tb_lane_ue5m3) do (
  call xelab.bat -debug typical %%T -s snap_%%T
  if errorlevel 1 goto fail
)
for %%T in (tb_pkg tb_payload_dec tb_payload_mul16 tb_block_sum16 tb_scale_prod tb_term_mul tb_align_shift tb_acc48 tb_lane_ue6m2 tb_lane_ue5m3) do (
  call xsim.bat snap_%%T -runall
)
echo === SYN ===
for %%T in (payload_dec payload_mul payload_mul16 block_sum16 scale_prod term_mul align_shift acc48 lane) do (
  call vivado.bat -mode batch -source syn.tcl -tclargs %%T -nojournal -nolog
)
echo ALL RTL JOBS DONE
goto end
:fail
echo RTL JOBS FAILED
:end
