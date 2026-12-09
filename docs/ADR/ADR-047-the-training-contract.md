# ADR-047. The training contract, folded in before softmax and CNN

**Status:** Accepted in scope by Dzemo, 2026-12-07. The five decisions below are proposals that need his yes or no
before any RTL moves.

## Context

The fabric today is forward only. 89 SystemVerilog files, and not one of them computes a gradient or writes a weight.
Training exists in Python and in the experiment record: `python/fixp_train.py`, `python/optim.py`, `python/intupd.py`,
`python/qat.py`, ADR-031 (the gradient runs down the n axis), ADR-036 (error compensation), ADR-037 (the second moment
carries an exponent), ADR-038 (the optimizer state budget), ADR-039 (all six optimizer rules built).

So the numbers for training already exist off fabric. What does not exist is the arrangement that lets the same fabric
do training, and that arrangement constrains the format, the memory and the descriptor. Those three cost little to
change today and cost a redesign later, after a CNN and a softmax unit have been built on top of them.

This record lists the constraints training imposes, and the decisions to take now so that softmax and CNN do not have
to be rebuilt afterwards.

## The constraints training imposes

| # | Constraint | Why it cannot wait |
| :--- | :--- | :--- |
| C1 | gradients must have a representation | every store, encoder and datapath decision follows it |
| C2 | the forward activation must be **kept**, not discarded | a backward pass needs the input that made each output |
| C3 | the tile memory must serve a **transposed** read | `dW = dy x` and `dx = W dy` both read weights the other way round |
| C4 | the weight store becomes **read modify write** | the fabric only reads weights today; an update writes them |
| C5 | the optimizer state needs a home and an exponent per block | ADR-037 decides the exponent; nothing decides where it lives |
| C6 | weights must **persist** between sessions | continual learning means task N plus one starts from task N |

## The decisions to fold now

### D1. Gradients use the same block format as weights and activations

One encoder, one store, one datapath, one meaning per bit. A gradient block is sixteen payload codes and one scale
code, exactly like a weight block. The block scale carries the dynamic range, which is what it is for: gradients of one
block differ by magnitudes, and the scale is the field that absorbs that.

- **Test that closes it:** run the gradients `python/fixp_train.py` produces through the block quantizer, on every step
  of a full training run, and check the accuracy curve against the float run. If the curve moves, D1 is wrong and
  gradients need a wider format.
- **Cost if wrong later:** a second format means a second encoder, a second store layout and a second datapath.

### D2. The activation is kept, and the store must hold one layer's activation plus the gradient being made

Today the store holds the model's weights and a ring of accumulator regions. Training adds: the layer's input
activation for every image in flight, and the gradient block while the update reads it.

- **Test that closes it:** the widest planned layer's activation plus its gradient fits in the store together with the
  weights. For the current proof that is 64 values per image, which is 4 blocks, so the answer is yes with room to
  spare. A CNN changes that arithmetic and the test must be run again at CNN sizing.
- **Cost if wrong later:** the store is the chip. A resize is a new bitstream and a new board layout.

### D3. The tile memory must serve a transposed read, proven by a bench before the CNN

The repo already decided that transpose is the encoder's job
(`docs/ADR/experiment_ALL-transpose-is-encoder.md`). That decision was taken for inference. Training needs the same
transposed access for weights, and a CNN needs it as well. It is the one RTL item that touches the format.

- **Test that closes it:** a bench that reads a weight block transposed for at least two block shapes, compared against
  the Python reference, at the consumer's size.
- **Cost if wrong later:** every backward pass and every convolution pays for it, and both would be built on sand.

### D4. A weight update is its own run type, and the store is read modify write

Forward, backward and update are three runs of the same engine, not one fused run. The update run reads the weight
block, adds the scaled gradient, and writes the block back with a new scale. The optimizer state (first and second
moment, per ADR-037 with a per block exponent) lives in DDR and streams in with the weights, because it is too large
for the store.

- **Test that closes it:** one update run on the board changes a known weight block by a known amount, and Python
  reproduces the new payload codes and the new scale code, bit exact.
- **Cost if wrong later:** the store's port count. Read modify write on a block needs a second write port or a second
  pass, and only one of those is cheap.

### D5. The training step is three runs, and the POC is judged on exactness, not speed

Forward costs 1,135 clocks per image on the current proof. A training step is roughly three times that, and the
gradient check is what matters, not the clock count.

- **Test that closes it:** the MLP trains to the same accuracy as `fixp_train.py` with gradients matching bit exact at
  every step, and a stated clocks per step.
- **What it protects against:** optimising throughput before the arithmetic is proven, which is the mistake this
  project has already paid for once.

## Continual learning, and what it adds to the format

| Need | Where it goes | Depends on |
| :--- | :--- | :--- |
| weights persist across sessions | a versioned checkpoint directory in DDR, the format parked in `FUTURE_OF_PFG4.md` | D4 |
| a replay buffer | an address range in DDR, read like a data set | nothing |
| per task scale metadata | the checkpoint carries every block's scale, so task N plus one does not re-quantize the model | the format, one field |
| a forgetting bound | a bench that measures task N's accuracy after fine tuning on task N plus one | all of the above |

## Honest scope: foundation model training is not on one FPGA

A foundation model needs thousands of accelerators and a network between them. This board has 10,417 look up tables
and 10,354 flip flops. Stating anything else would be a lie, and the lie would cost the project its credibility.

What this format is genuinely worth to foundation models is different and smaller: **a checkpoint format for narrow
float deployment and fine tuning at the edge.** A model trains wherever it trains; this format is what it is stored in
when it leaves, and what continual learning at the edge operates on. That is a real claim, and it survives contact with
the hardware.

So the training scope of this repository is:

| In scope | Out of scope |
| :--- | :--- |
| training the MLP and the small CNN on fabric | pre-training anything large |
| exact gradients against the Python reference | distributed training |
| fine tuning a loaded checkpoint | multi chip scaling |
| continual learning with a stated forgetting bound | a training framework for general use |

## The order this imposes

1. **D3 first**, because it is the only item that touches RTL and because the CNN needs it. A transposed read bench.
2. **D1 and D2 off fabric**, in Python, on the existing training runs. No RTL, and it either holds or it does not.
3. **D4 last**, after the softmax unit and the CNN, because a read modify write on the store is a memory change and
   should happen once, not twice.
4. Softmax and the CNN proceed in parallel with items 1 and 2, because neither depends on the training path.
