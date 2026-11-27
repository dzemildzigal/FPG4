@echo off
REM Out of context synthesis, on the machine that holds Vivado.
set PATH=D:\Xilinx\Vivado\2024.1\bin;%PATH%
cd /d %~dp0
call vivado.bat -mode batch -source syn.tcl -tclargs %1 -nojournal -nolog
