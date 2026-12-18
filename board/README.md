# Board

Board: PYNQ-Z2, Zynq XC7Z020, 100 MHz. The board runs as user `xilinx`, with files under `/home/xilinx/fpg4`.

## Run the current build

Copy these files to `/home/xilinx/fpg4`:

```
fwd.bit  fwd.hwh
wstream3_L64.bin  desc3_L64.txt  bias3_L64.txt
act10k.bin  want10k.txt  labels10k.txt
stream_run.py  profile_run.py  tr_run.py
```

Run as root, because the board needs `/dev/mem` and the XRT setup:

```
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u profile_run.py 16 160 64'
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u stream_run.py 16 10000 64'
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u tr_run.py'
```

- `profile_run.py` prints busy, read-out, stall, loader, and encoder counters for 160 images.
- `stream_run.py` runs the full MNIST test set and checks all 120,000 logits.
- `tr_run.py` checks one two-layer training step and reports the 24 gradient record words.

The build and expected numbers are in `docs/milestone_l64.md`.

## Board files

| File | Purpose |
|-|-|
| `stream_run.py` | Streaming inference driver. Arguments: batch, image limit, lane count. |
| `profile_run.py` | Same as `stream_run.py`, plus counter updates. |
| `tr_run.py` | Two-layer host-window training fixture. |
| `wstream3_L64.bin`, `desc3_L64.txt`, `bias3_L64.txt` | 64-lane streaming weights, descriptors, and bias. |
| `act10k.bin`, `want10k.txt`, `labels10k.txt` | MNIST activations, expected logits, and labels. |
| `fwd.hwh` | Hardware handoff file for the current bitstream. |

The old `acc10k.py`, `run3b.py`, and probe scripts are removed from the board.
