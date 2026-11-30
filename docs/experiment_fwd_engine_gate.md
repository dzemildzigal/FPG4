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

## Second run, after gating the write on `hold`

    NOTE WRITE addr 0 = ... at 4725000      six writes, addresses 0 to 5, one per tile
    NOTE done after 567 clocks, 12 fires, 5 accumulator writes
    NOTE WRITE addr 5 = ... at 5675000      AFTER `done`
    NOTE after the run, word 0 = 3750 -39 2771 -1583
    NOTE after the run, word 1 = 1368 -3567 1311 1823
    NOTE after the run, word 2 = x x x x    words 2 to 5 never answer

## What this run established

1. The store write side is correct. Six writes exist, one per tile, at addresses 0 to 5. The duplicate write is
   gone.
2. `done` rises ONE TILE EARLY. The closing fire's valid arrives after `done`, so the last store write happens
   after the engine says it is finished. `done` must wait for that write.
3. Words 2 to 5 never answer on the read port. `o_valid` is missing for addresses 0, 1 and 2, and the read path
   answers word 0 and word 1 only. The read handshake is wrong, not the memory.
4. THE ERROR IS ALWAYS POSITIVE. Word 0: plus 1, plus 2, plus 1. Word 1: plus 3, plus 3, plus 1, plus 2. A sum of
   sixteen exact integer products cannot be off by a small positive number unless one term is rounded, and every
   lane term rounds in `align_shift`. So the candidate is the rounding of one aligned term, or a tie rule that
   differs between the lane and `block_gemm` on the payload nearest rounding.

## Third run: the write handshake is now correct

    NOTE done after 568 clocks, 12 fires, 6 accumulator writes
    NOTE after the run, word 0 = 3750 -39 2771 -1583
    NOTE after the run, word 1 = 1368 -3567 1311 1823
    NOTE after the run, word 2 = x x x x      and words 3, 4, 5 also x
    FWD_ENGINE FAIL: 30 checks, 23 failures

Fixed in this run:

- `done` now waits for the store write. It rises at 568 clocks and the count is exactly 6 writes, one per tile, at
  addresses 0 to 5. Before this, `done` rose one tile early and the last write landed after it.
- `last_pend` was set on every tile, which made `done` rise after the FIRST tile: measured 2 fires and 1 write. It
  is now set only on the final tile.
- the bench latched `o_valid` instead of sampling it late. `o_valid` is a one clock pulse three clocks after the
  request, and the bench sampled six clocks later, so it never saw it. `no o_valid` is gone from the failures.

Still open, both named:

- words 2 to 5 answer `x`, so four of the six store words never answer. The write side says it wrote addresses 0 to
  5. The read side answers 0 and 1 only.
- the numeric error remains and it is ALWAYS POSITIVE: plus 1, plus 2, plus 1 on word 0 and plus 3, plus 3, plus 1,
  plus 2 on word 1. A sum of exact integer products cannot be off by a small positive number unless one term is
  rounded, so the candidate is `align_shift`'s rounding of one aligned term, or the payload tie rule.

## Fourth run: THE GATE IS GREEN

    NOTE done after 571 clocks, 12 fires, 6 accumulator writes
    NOTE read back 6 groups of four after 6 bias groups
    FWD_ENGINE PASS: 30 checks, 0 failures

The engine is bit-identical to `block_gemm` on the case M 3 K 32 N 8 with the store passed through `dma_bridge`.

## The four faults, and what each one was

1. **The store was written with zero.** `acc_we` was REGISTERED from `acc_valid`, so it rose one clock after the
   lanes had already cleared. Every word of the store held zero and every answer was the bias alone. The write
   monitor that printed zeros was telling the truth and I doubted it. `acc_we` is now combinational, one clock wide,
   exactly as wide as the valid.
2. **`done` rose one tile early.** It was set at the valid, and the write is one clock later. It now waits for the
   write.
3. **`done` never rose at all** after the fix above, because the flag it waited on was set at the valid and the
   valid now coincides with the write. The flag is set at the closing fire of the final tile, several clocks early.
4. **The bias was read at the wrong word.** The bias store held one word per column group and the engine reads it at
   the row major accumulator address, so rows one and two read uninitialised memory. The bias is now stored row
   major and repeated for every row.

## The error I chased for three runs was not an error

The always-positive plus 1 to plus 3 was exactly minus the true accumulator, because the accumulator read back as
zero. There was no rounding fault in `align_shift` and no tie rule difference. I named a plausible cause and it was
wrong. The measurement was right and I should have trusted it: the six store words equalled the bias, and that is
only possible if the store holds zero.

## Place and route, xc7z020clg400-1, `-max_dsp 0 -mode out_of_context`

    PNR | Slice LUTs      | 2769 | 5.20 percent of 53200
    PNR | Slice Registers | 2149 | 2.02 percent of 106400
    PNR | Block RAM Tile  |    9 | 6.43 percent of 140
    PNR | DSPs            |    0 | 0.00 percent
    PNR PATH worst slack 0.169 ns, levels 12
    PNR DONE

The design closes a 10.000 ns clock with 0.169 ns of slack, so it runs at 100 MHz and no faster without more work.
The datapath is pure logic: zero DSP48E1, as the rule requires.

Two run faults of my own, both in the script and not in the design:

- `create_clock` was called before `synth_design`, and there is no design at that point. It moved after it.
- placement failed with `IO Placement failed due to overutilization` because the engine has 515 ports and the part
  has 200 pins. `-mode out_of_context` marks every port internal, and placement then succeeded.

## The RTL STOPS HERE, as ordered

The forward engine is gated bit-identical and placed and routed. The four training blocks are planned in
`rtl-plan.md` section 5.12 and not built.
