# The point during training, MNIST-1D, three paired seeds

31,250 steps per run, rung `full`, random He init from the seed, every draw from the 16-bit LFSR.
Raw traces stay on the Ryzen in `out/p_trace_mnist1d_s<seed>_<arm>.json`. Every per-epoch number behind this file is in `experiment_point_training.csv` next to it.

`lo live` recomputes the point every step. `top live` uses `P = hi - 24`. `lo held 39` calibrates on the
39 steps it just trained on and holds that point for the next 39.

| Arm | Accuracy per seed | Mean | Final training loss per seed | Mean loss |
| :--- | ---: | ---: | ---: | ---: |
| lo live | 88.00 / 87.13 / 87.47 | **87.53** | 0.3532 / 0.3661 / 0.3627 | **0.3606** |
| top live | 87.18 / 86.85 / 86.63 | **86.89** | 0.3673 / 0.3607 / 0.3649 | **0.3643** |
| lo held 39 | 87.16 / 85.83 / 88.31 | **87.10** | 0.3769 / 0.3822 / 0.3588 | **0.3726** |

Held 39 against live lo, paired accuracy: -0.84, -1.30, +0.84 -> mean -0.43, sd 1.13, se 0.65

Top against live lo, paired accuracy: -0.82, -0.28, -0.84 -> mean -0.65

## Loss per epoch, mean over the three seeds

| Epoch | lo live | top live | lo held 39 |
| ---: | ---: | ---: | ---: |
| 1 | 0.8872 | 0.8872 | 0.8876 |
| 2 | 0.6002 | 0.5998 | 0.5980 |
| 3 | 0.5260 | 0.5306 | 0.5264 |
| 4 | 0.4830 | 0.4841 | 0.4862 |
| 5 | 0.4509 | 0.4515 | 0.4547 |
| 6 | 0.4284 | 0.4263 | 0.4335 |
| 7 | 0.4084 | 0.4084 | 0.4147 |
| 8 | 0.3914 | 0.3921 | 0.3967 |
| 9 | 0.3748 | 0.3768 | 0.3848 |
| 10 | 0.3606 | 0.3643 | 0.3726 |
