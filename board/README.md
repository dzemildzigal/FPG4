# The board, set up the way PYNQ expects

## What goes on the board

| File | From | Why |
|-|-|-|
| `fwd.bit` | the Vivado `write_bitstream` run | the configuration data |
| `fwd.hwh` | the same run, same base name | it carries the IP list and the register base address |
| `fwd4.py` | this directory | the driver class for `fwd_top` |
| `main.py` | this directory | the program |

## How it runs

    sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 main.py'

**`sudo -i` is not a workaround, it is the requirement.** Two things need root: writing `/dev/mem` and programming the
programmable logic. The root login shell sources `/etc/profile.d/xrt_setup.sh`, which sets `XILINX_XRT`. PYNQ imports
its device layer only when that variable is set:
`pynq/pl_server/__init__.py` has `if os.environ.get("XILINX_XRT", False): from .embedded_device import EmbeddedDevice`.
Without it, `Device.devices` is empty and `Overlay` raises `No Devices Found`.

## Why a driver class and not `register_map`

`register_map` is generated from a register list in the handoff file, and only the IP packager writes that list. A
module reference carries its memory range and nothing more, so `register_map` raises
`register_map only available if the .hwh is provided`. The supported route is `bindto`: the class declares the IP type
it drives, PYNQ attaches it to every instance of that type, and `DefaultIP` maps the base address it read from the
handoff. **No address is written in the driver.**

## What this replaced

The earlier version hard-coded `0x43C00000`, exported the environment by hand in every command, wrote the bitstream
through `/sys/class/fpga_manager/fpga0/firmware` by slicing it to the sync word, and deleted a PYNQ cache file. All of
that is gone. The block design, the bitstream and the handoff come out of one Vivado run, and PYNQ does the loading.
