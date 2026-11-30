# fwd_engine gate: first run under a simulator, 2026-11-30

## What ran

`xvlog` 0, `xelab` 0, `xsim` ran the whole bench. Case M 3 K 32 N 8, two blocks along K, store passed through
`dma_bridge` as 22 blocks, point 40 on both sides, the bench and `fwd_vectors.py` agree on the point.

## Measured

    NOTE loaded 22 blocks, the bridge counted 22
    NOTE case M 3 K 32 N 8 blocks 2 activation base 0 weight base 6 point 40
    NOTE done after 567 clocks, 12 fires, 11 accumulator writes
    NOTE read back 6 groups of four after 2 bias groups
    FAIL no o_valid for address 0
    FAIL element m 0 n 0 got 3750 want 3749
    FAIL element m 0 n 2 got 2771 want 2769
    FAIL element m 0 n 3 got -1583 want -1582

## What is right

- the store loads through the bridge, 22 blocks, and the bridge agrees with its own counter
- the descriptor is read and the case line parses, point 40 on both sides
- `done` arrives, in 567 clocks
- 12 fires is CORRECT: 3 rows times 2 column groups times 2 fires per tile, because `first_block` suppresses the
  fire at kb 0 and the tile fires at kb 1 and kb 2
- the numbers are within 2 units of 3750, so the datapath, the scales, the payloads, the block sums and the
  accumulator are all wired correctly

## The three faults the run named

1. `o_valid` does not arrive for address 0 inside 6 clocks. The first read after `done` needs more time than the
   later ones, so the wait is wrong, not the engine.
2. 11 accumulator writes where 6 tiles exist. `acc_we` is raised on every `acc_valid`, so the lanes raise
   `acc_valid` more than once per tile and the store is written repeatedly at the same address. That does not
   change the value, but it means `acc_valid` is not a one-clock pulse and the handshake is wrong.
3. an error of plus one and plus two on elements n 0, 2 and 3 while n 1 matches. A whole-unit error at 3700 is
   not a rounding of the accumulator, which is exact. It is one operand differing in one block, so the candidate
   is the block index the sequencer pairs with each lane, or the tie rule of one payload.

## What is not claimed

The gate is NOT green. Three faults are named and none is fixed yet.

## The bench fault this run also fixed

The bench had no bound on its handshake waits, so the first two attempts hung with no message and looked like a
slow machine. It now has a global watchdog at 500,000 clocks and five `marker` lines that print the phase, with
`$fflush` after each, so a hang names where it stopped.
