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

## The cases that run on the board, and what each one proves

| Script | Runs | Proves |
|-|-|-|
| `out/board3b.sh` | `run3b.py`, three layers, one image or a batch | the real model 784-64-64-10 answers like Python, and the encoder writes eight blocks per image |
| `out/acc10k.sh` | `acc10k.py`, the whole test set in batches of 250 | 120,000 of 120,000 logits exact, 9,689 of 10,000 correct, 0.4 s of wall time |
| `board/acc3.py` | the per-image driver of the P2 run | the same exactness with one transfer per image, 52.2 s. Kept because it is the case that names a deadline |
| `board/enc_run.py` | the encoder on its own | four blocks land bit exact in the tile memory |

`board/run3b.py` and `board/acc10k.py` take the batch size as their argument. Both read the descriptor stride from the
**last** layer's word in `desc3.txt`, which is index eight, and stop if that stride does not match the model's output count.
Reading layer one's word instead of layer two's armed the transfer for 64 words per image against 12 and made every image
after the first read zero. `docs/rtl-plan.md` section 5.62 has the record.

`board/check_sources.py`, `board/check_instances.py` and `rtl/check_ports.py` need no board and no Vivado. They catch three
kinds of drift: a source file that is in one build script and not the other, an instance with a port left out, and a wrapper
whose ports no longer match the top module.
