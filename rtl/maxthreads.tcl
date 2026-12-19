# Run before every synthesis, implementation and bitstream step in a project run.
# The run script executes in a child Vivado process, so a set_param in the parent does not reach it.
# This hook makes the build host use all 16 logical threads, not the Vivado default of 2.
set_param general.maxThreads 16
puts "STEP child step maxThreads [get_param general.maxThreads]"
