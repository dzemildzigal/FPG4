# rtl/Makefile
#
# One building block, one testbench, one synthesis report. The simulation and the synthesis both run on the
# machine that holds Vivado, which is the Ryzen. This machine has no SystemVerilog simulator.
#
#   make sim                 the step 0 gate, both testbenches, in xsim
#   make syn TOP=payload_dec the out of context synthesis of one block
#   make clean
SIM ?= xsim
TOP ?= payload_dec
PKG  = fpg4_pkg.sv
SRC  = $(PKG) payload_dec.sv
TBS  = tb/tb_pkg.sv tb/tb_payload_dec.sv

sim:
	xvlog --sv $(SRC) $(TBS)
	xelab -debug typical tb_pkg -s snap_pkg
	xelab -debug typical tb_payload_dec -s snap_dec
	xsim snap_pkg -runall
	xsim snap_dec -runall

syn:
	vivado -mode batch -source syn.tcl -tclargs $(TOP) -nojournal -nolog

clean:
	rm -rf xsim.dir *.log *.pb *.jou .Xil webtalk* out_syn

.PHONY: sim syn clean
