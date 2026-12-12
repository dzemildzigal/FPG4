# The last integration: one whole step, sequenced

Everything this document schedules is **built, gated and benched on its own**. Nothing here is new arithmetic. What is
missing is the machine that drives the blocks in the order `fixp_train.train_step` uses, and this file states that order,
the memories it needs, and the bench that will prove it — so the work is a wiring job with a specification rather than a
research project.

## 1. What is already proven, with the number

| Claim | Bench | Number |
| :--- | :--- | :--- |
| a logit, on hardware, whole MNIST test set | board | 120,000/120,000 exact, 96.73 % |
| the loss gradient, softmax and cross entropy | `softmax_row` | 1,151 checks, 103 clocks a row |
| `dZ = p - onehot` in Q30, divided by the batch | `softmax_row` outputs `dz` | same bench |
| `dZ` encoded at point 38 into 8 tiles | `tile_encode` | 11,528 checks, its generator builds `dz` with `softmax_ce_int` |
| `dW` over the batch, all three layers | `step_full` | 206,420 checks, 3,440 records |
| the record writer | `grad_rec` | 55,198 checks, 3,449 records |
| the weight optimizer, four batch sizes | `train_state` | 441,744 checks |
| the bias optimizer | `train_state` | inside the same |
| `dA`, `db` arithmetic | `dgemm`, `dz_colsum`, `grad_relu` | gated by their own benches |
| encoding a tile, computing its scale | `tile_encode`, `enc_block`, `amax16p` | gated |

## 2. The order, from `fixp_train.train_step`

The reference does, per step:

1. `forward_fp4` — every layer, keeping `ac`, `asc` (the quantized input and its scales) and `z`, `P`.
2. `softmax_ce_int(z, y)` — the last layer's row to `p`, `dz`, loss.
3. For each layer from the last to the first: `dZ` tiled once and used by **both** GEMMs (ADR-033); `dW = A^T dZ`; `db` =
   the column sum of the unrounded `dZ`; `dA = dZ W^T`, the rotation undone, the rectifier's mask.
4. For each tensor: `m_ema`, `v_ema`, `adam_delta`, `step_at`, `store_project`, `inject`, `bfp_round`, `v_store_r6`.

Steps 1 and 2 are the inference engine plus `softmax_row`, both on the board. Step 4 is `opt_seq`, proven end to end.
**Only step 3 has no sequencer.**

## 3. The machine step 3 needs

    tile memory (tile_bank16, 72-bit records: 16 codes + 1 scale)
        A: the forward-quantized input of this layer, one record per (feature, batch block)
        G: dZ, one record per (class, batch block)
        W: the store, one record per (input, output) pair
          |
          v
    stage_seq  --(a_b, a_m, a_n0, ahead)-->  dw_addr / da_addr  -->  tile reads
          |
          v
    dgemm  -->  answers (4 lanes a set, 16 sets a record)
          |
          +-->  dW   --> grad_rec --> the record's `g` field --> opt_seq
          +-->  dA   --> rotation (hadamard16) --> rectifier mask --> encode --> the next layer's A

### The counts one layer needs

| Quantity | Where it comes from | Layer 0 | Layer 1 | Layer 2 |
| :--- | :--- | ---: | ---: | ---: |
| `n_m` for `dW` | the layer's input features | 784 | 64 | 64 |
| `n_n` for `dW` | the layer's outputs | 64 | 64 | 12 |
| `n_b` | batch blocks, `B/16` | 8 | 8 | 8 |
| `n_m` for `dA` | the batch | 128 | 128 | — |
| `n_n` for `dA` | the layer's input features | 784 | 64 | — |

### The address machines already own the patterns

`dw_addr` maps `(a_m, a_n0, a_b)` to `(tile, bank)` for the activation operand and to `(tile, bank)` for the gradient
operand, with `ng_a` and `ng_g` the tiles per batch block. `da_addr` does the same for `dA`, where the reduction runs
along the classes instead of the batch. **The transpose is in the address, not in the data** (ADR-024): a lane takes
sixteen values along the reduction axis and the encoder chose which sixteen those are.

## 4. What to build, in order, one bench at a time

| # | Block | What it is | Bench |
| :--- | :--- | :--- | :--- |
| 1 | ~~`tile_store`~~ **DONE** | `tile_bank16` behind `dw_addr`, read by the lanes | `tb_lane_feeder`: **4,098 checks, 0 failures** — layer one's whole `dW` with every operand out of the store, 512 + 512 records written, 17,408 clocks |
| 2 | `stage_seq` | the FSM: `dW` pass, `grad_rec` write, `dA` pass, rotation, rectifier, encode | `tb_stage_seq`: one layer, gradients and `dA` against the reference |
| 2a | ~~the `dZ` hand-off~~ **ALREADY CLOSED, by two benches** | `tb_softmax_row` checks the fabric's `dz` against `softmax_ce_int` (1,151 checks); `tb_tile_encode` encodes **that same `dz`** — its generator computes `dz` with `softmax_ce_int`, cuts it with `fit_bits` and encodes it at point 38 — for 8 tiles and 11,528 checks. The gap between them is one sign-extending port connection | none needed; the evidence is the two benches |
| 3 | `train_seq` grown | six stages a layer, three layers, the optimizer between | `tb_train_all`: one step, every weight and bias, against `train_step` |

**Bench 1 first, and it must print the transport**: address issued, record returned, position stored. A store behind two
address machines is exactly the block where a bench that feeds through its own DUT cannot see a wrong address.

### What bench 1 settled, and what it did not

Settled: the address machines, the store, the one-clock `ahead` handshake, the row read for the activation operand and
the quad read for the four gradient banks, and the scale that travels with the record. The store is **layer-agnostic**:
its tile count follows `ng_a` and `ng_g`, so layer nought's 784 features need 392 activation tiles and 32 gradient tiles,
inside the 1,024 a `tile_bank16` holds at TAW 10.

Not settled by it: the write side, which the bench drives and an encoder will drive. `tb_tile_encode` proves the encoder
produces records of exactly this shape (40 tiles, 11,528 checks), so the write side is a port connection and not a
question.

## 5. The fixture for bench 2 and 3 already exists in pieces

| Fixture | Holds | Used by |
| :--- | :--- | :--- |
| `vec_ts_128.txt` | every record's state and answers, six tensors | `train_state`, `step_full` |
| `vec_gw{0,1,2}_128.txt` | each layer's whole `dW`, operands and answers | `step_full` |
| `vec_dgemm.txt` | one `dW` and one `dA` call, the reference's own operands | `dgemm` |
| `vec_grad_walk.txt` | layer one's `dW` in the walk's format | `grad_walk` |
| `vec_softmax*.txt` | rows, `p`, `dz`, loss | `softmax_row`, `softmax_tap` |

**A step-level fixture does not exist yet**: the encoded tiles of every layer's `ac`, `zc`, `wt`, and the `dA` answers. It
is one more generator — `train_step_tiles.py` — wrapping `forward_fp4` and `backward_fp4` and writing what those calls
passed to `block_gemm`, which is what `dgemm_vectors.py` already does for two calls.

## 6. What this document does not promise

- It does not promise the board runs a training step at the end. The state is 867 kB in DDR and the burst engine of
  ADR-041 is not written.
- It does not promise the host driver. `P` is a host-written field (ADR-048) and the host loop is not written.
- It does not promise `db` from the fabric end to end: `dz_colsum` is gated against the reference's `dz`, and the
  sequencer that feeds it is `stage_seq`'s job.

It promises that the order, the counts, the address machines and the arithmetic are all known, and that the three
benches above are wiring against numbers that already exist.
