# mkbin.tcl
#
# A .bin beside the .bit, from the routed design, with no re-synthesis and no re-place and route.
# The Xilinx fpga manager on a Zynq-7000 in kernel 6.6 rejected the .bit container with EINVAL on both the echo and the
# cat path, and it has no `loading` attribute for a streaming load, so the .bin is the form that path wants.
open_project C:/Users/dzemi/fpg4/rtl/fwd_proj/fwd_proj.xpr
open_run impl_1
write_bitstream -force -bin_file C:/Users/dzemi/fpg4/rtl/fwd
puts "BIN_DONE"
