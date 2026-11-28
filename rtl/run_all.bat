@echo off
REM Every RTL gate at once: the three testbenches, then an out of context synthesis of each block.
cd /d %~dp0
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
echo === SIM ===
call xvlog.bat --sv fpg4_pkg.sv payload_dec.sv payload_mul.sv payload_mul16.sv block_sum16.sv scale_prod.sv term_mul.sv align_shift.sv acc48.sv tb\tb_pkg.sv tb\tb_payload_dec.sv tb\tb_payload_mul16.sv tb\tb_block_sum16.sv tb\tb_scale_prod.sv tb\tb_term_mul.sv tb\tb_align_shift.sv tb\tb_acc48.sv
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_pkg -s snap_pkg
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_payload_dec -s snap_dec
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_payload_mul16 -s snap_mul
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_block_sum16 -s snap_sum
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_scale_prod -s snap_sp
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_term_mul -s snap_tm
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_align_shift -s snap_as
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_acc48 -s snap_acc
if errorlevel 1 goto fail
call xsim.bat snap_pkg -runall
call xsim.bat snap_dec -runall
call xsim.bat snap_mul -runall
call xsim.bat snap_sum -runall
call xsim.bat snap_sp -runall
call xsim.bat snap_tm -runall
call xsim.bat snap_as -runall
call xsim.bat snap_acc -runall
echo === SYN ===
call vivado.bat -mode batch -source syn.tcl -tclargs payload_dec -nojournal -nolog
call vivado.bat -mode batch -source syn.tcl -tclargs payload_mul -nojournal -nolog
call vivado.bat -mode batch -source syn.tcl -tclargs payload_mul16 -nojournal -nolog
call vivado.bat -mode batch -source syn.tcl -tclargs block_sum16 -nojournal
call vivado.bat -mode batch -source syn.tcl -tclargs scale_prod -nojournal
call vivado.bat -mode batch -source syn.tcl -tclargs term_mul -nojournal
call vivado.bat -mode batch -source syn.tcl -tclargs align_shift -nojournal
call vivado.bat -mode batch -source syn.tcl -tclargs acc48 -nojournal -nolog -nolog -nolog -nolog -nolog
echo ALL RTL JOBS DONE
goto end
:fail
echo RTL JOBS FAILED
:end
