@echo off
REM Step 0 simulation gate. Run from anywhere, it moves to its own directory.
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
cd /d %~dp0
call xvlog.bat --sv fpg4_pkg.sv payload_dec.sv payload_mul.sv payload_mul16.sv tb\tb_pkg.sv tb\tb_payload_dec.sv tb\tb_payload_mul16.sv
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_pkg -s snap_pkg
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_payload_dec -s snap_dec
if errorlevel 1 goto fail
call xsim.bat snap_pkg -runall
if errorlevel 1 goto fail
call xelab.bat -debug typical tb_payload_mul16 -s snap_mul
if errorlevel 1 goto fail
call xsim.bat snap_dec -runall
if errorlevel 1 goto fail
call xsim.bat snap_mul -runall
if errorlevel 1 goto fail
echo STEP0 SIM OK
goto end
:fail
echo STEP0 SIM FAILED
:end
