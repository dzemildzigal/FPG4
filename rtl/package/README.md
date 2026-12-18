# rtl/package

One file: `fpg4_pkg.sv`. It defines the types, widths, scale format constants, and training constants used by every folder.

Key values: block size 16, payload 4 bits, scale 8 bits, accumulator 48 bits, scale-product widths 17 and 21 bits, optimizer `m` 16 bits, `v` exponent 8 bits and code 6 bits, learning rate `1049 / 2^20`, six optimizer counters. No other folder declares its own copy of these values.
