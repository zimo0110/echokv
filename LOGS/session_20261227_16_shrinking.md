# Session 16: fast shrinking (2026-12-27)

Goal: make "write at INT8, shrink later" affordable, so a per-block policy can be built on it.
The shared memory pool across layers was left out on purpose until the method's quality on 8B is known.

## What changed

- `echokv_vllm/kernels/shrink.py`: all layers' blocks shrink in one pair of launches (requantize into
  scratch, copy back). Before: about 2.4 ms per layer, one layer at a time.
- When the cache is full: INT8 to INT4 first; INT4 to INT2 only if new blocks could not open at INT4.
  New blocks all get INT4 before any gets INT8.
- `store.shrink_blocks(blocks, bits)` for policies that choose blocks themselves.
- `control.get_state` reports `squeezed_blocks`, `blocks_now`, `avg_bits_now` and `tiers_in_sync`.

## Checks

- An independent review found no corruption. It did find that no test noticed when the backend skipped
  the shrinks. Added a test of `_plan` (fails if the call is removed) and a device-against-host
  tier check in the vLLM test. Also fixed: kernels were not compiled at startup for some settings.
- CPU: 99 passed. Triton interpreter: every file passed. Real vLLM on the CPU: passed.
- Old and new code on the same small full cache in real vLLM: 272 blocks to INT2 before, 288 to INT4 and
  none to INT2 now.

## H100 run 4, `20261227_024030/` ($0.28): stopped by failing tests

23 shrink tests failed by one rounding step in some stored scales. Cause: on CUDA, PyTorch computes
`x / 15` as `x * (1/15)`. The PyTorch reference was off, not the kernels. Proof: doing the same on the
CPU gives the same mismatches (31 of 8,192 at (23,1,3); 29 of 65,536 at (32,2,108); 119 of 4,096 at
(4,0,67); 628 of 12,288 at (16,2,15)). Fixed in `quant._scale16`; the tests stayed exact.

## H100 run 5, `20261227_025106/` ($0.68): everything passed

- One step over 32 layers: 0.8 / 1.3 / 5.2 ms for 1 / 8 / 64 blocks per layer. Old: about 80 ms.
- 256 x (1K, 1K), INT8 writes, 6-bit budget: 4,910 tok/s against 3,422 with the old code. Earlier
  session: stock 3,530, INT4 5,356.

## After the teammate's message (branch `quality-contract`)

They need to choose the blocks and tiers themselves, because shrinking oldest-first hurt 12-29x more than
plain INT4 in their simulations (same mix of tiers; the first block of a prompt goes first).

- `store.shrink_blocks(blocks, bits)` now takes one tier per block, and changes nothing if the list is bad.
- `control.set_shrink_policy(model, policy)`: the policy is asked first when memory runs out mid-step.
  Without it, a list between steps was not enough: the allocator would still pick the oldest.
- First version crashed in real vLLM when set before the first request (the stores do not exist yet).
  Fixed, and covered by `test_policy_picks_shrinks_in_vllm`. CPU and interpreter only; not run on a GPU
  (the kernels did not change).
- The shared memory pool stays on hold until their 8B numbers.

## Known limits

- One run per config; random-token prompts; model quality with shrinking not measured.
- Only full blocks shrink. If most requests are shorter than one block (64 tokens), new blocks can still
  open at INT2.
- Planning costs up to about 3-4 ms of CPU per step with 25,000-30,000 blocks (an 80 GiB cache),
  measured on a Mac. Fine at 8 GiB.

## Next

1. The teammate's method on 8B and on long prompts (quality).
2. Quality with a full cache, live and "write at INT8".
3. If 1 looks good: one memory pool shared by all layers.
