# The float free integer loop, six runs, both datasets, three seeds each

`python/fixp_train.py --rung full --epochs 10 --batch 128`. Full rung: rotation, drawn payload store, error
compensation, `m` at 16 bits with a block exponent, `r` on the half-octave `r6` grid, true bias corrected Adam,
16 bit draws, integers everywhere. Ryzen, 2026-11-30.

| Dataset | Seed | Epoch 10 accuracy | Loss | `r` clamps | Injection clips | Step clips | Floats |
|-|-|-:|-:|-:|-:|-:|-:|
| MNIST-1D | 42 | 87.65 | 0.3519 | 0 | 0 | 0 | 0 |
| MNIST-1D | 4242 | 87.50 | 0.3702 | 0 | 0 | 0 | 0 |
| MNIST-1D | 424242 | 87.58 | 0.3681 | 0 | 0 | 0 | 0 |
| MNIST-1D | mean | **87.58** | | | | | |
| MNIST | 42 | 96.89 | 0.0415 | 18,066 | 0 | 0 | 0 |
| MNIST | 4242 | 96.77 | 0.0413 | 82,358 | 0 | 5,759 | 0 |
| MNIST | 424242 | 97.22 | 0.0410 | 40,790 | 0 | 0 | 0 |
| MNIST | mean | **96.96** | | | | | |

Runtime: 5,349 to 5,469 s per MNIST-1D seed, 882 to 894 s per MNIST seed.

## The step clip counter

Seed 4242 walked past the window twice while the window was an exception: minus 91, then minus 97. It is now the
third counter, beside `r clamp hits` and `injection clips`, and seed 4242 finished with 5,759 clipped elements. A
step of 2^-97 at a point of 30 with an offset of 68 is 2^-59 of one unit of the store, so those elements cannot
move, and a clip that is counted is not silent.

## The record, before and after

| Run | Before this work | After |
|-|-:|-:|
| MNIST-1D from scratch, seed 42 | 22.23 | **87.65** |
| MNIST-1D, three seeds | 20.09 to 22.23 | **87.50 to 87.65** |
| MNIST from scratch, three seeds | 74.96 mean | **96.96 mean** |
| float32 arm, 1,170 steps, for scale | 71.31 | 71.31 |
