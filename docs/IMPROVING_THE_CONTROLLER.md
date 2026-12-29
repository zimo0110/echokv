# Improving how EchoKV picks precisions

**Update, 2026-12-27.** The plugin now has a second way to choose, from the `quality-contract` work
([QUALITY_CONTRACT.md](QUALITY_CONTRACT.md)): tiers per *block*, with memory shared by all layers, for any
average number of bits. Set `ECHOKV_MEM_BITS=3 ECHOKV_SCORES=llama-3.1-8b-instruct`. The rule is in
[`pool.py`](../echokv_vllm/pool.py), and what each block is worth in [`scores.py`](../echokv_vllm/scores.py).
The most useful things to improve there:

- **The score table.** It knows only the layer and the distance from the request's end. In simulation at 3 bits,
  the score measured from live queries ("shared") does less damage than the table alone ("static only"); see
  `evaluation/quality_contract/results/llama8_low_budget_long.txt`. The plugin has that live score now (`ECHOKV_LIVE=1`,
  [`live.py`](../echokv_vllm/live.py)), but on an H100 it only ties with the table: see [RESULTS.md](../RESULTS.md).
- **Better live scores.** On the 1B model a perfect score would do about 5x less damage than ours at 3 bits, so there is room.
  Open: on both 8B models live scores are better than the table on most passages and worse on a few. `results/live_score_sim/` has the scripts used to compare ideas.
- **Tables for other models.** `generic` is a guess: 100 for the first block, then distance to the power -0.6.
- `evaluation/serving/echokv_pool_sim.py` replays a benchmark's traffic without a GPU and shows the tiers a rule
  ends up with, in seconds.

The rest of this page is about the older controller, which picks one tier per layer.

For anyone who wants to work on the math that chooses INT8, INT4 or INT2 for each layer. You do not
need to touch the GPU kernels for this.

## How it works today

1. Every 64 steps (`ECHOKV_CANARY_INTERVAL`) the **canary** takes a few live queries and the last 64
   keys in full precision. For each tier it measures how much the attention weights change when those
   keys are quantized: `KL(attention with quantized keys || attention with exact keys)`.
2. Each layer keeps a running average of that KL per tier.
3. The **controller** gives each layer the lowest tier whose average is below one fixed threshold,
   tau (`ECHOKV_TAU0`, default 0.01).
4. New cache blocks in that layer are written at the chosen tier. Old blocks keep theirs, unless
   memory runs out: then those with the lowest score shrink, in any layer.

| File | What is in it |
|---|---|
| [`echokv_vllm/controller.py`](../echokv_vllm/controller.py) | the decision rule (`LayerController.observe`), about 80 lines. **Start here.** |
| [`echokv_vllm/canary.py`](../echokv_vllm/canary.py) | the measurement (`canary_kl`) |
| [`echokv_vllm/backend.py`](../echokv_vllm/backend.py), `_run_canary` | where every layer's KLs come together; the place for a rule that compares layers |
| [`echokv_vllm/config.py`](../echokv_vllm/config.py) | every setting |
| [`tests/echokv_vllm/test_canary_controller.py`](../tests/echokv_vllm/test_canary_controller.py) | tests for both |

## What is wrong with it

**One threshold for every layer is a cliff.** Llama-3.1-8B, WikiText, extra loss against stock vLLM:

| tau | layers at INT8 (of 32) | average bits | extra loss (nats) |
|---:|---:|---:|---:|
| 0.003 | 29 | 7.6 | +0.0002 |
| 0.005 | 1 | 4.1 | +0.0051 |
| 0.01 | 0 | 4.0 | +0.0050 |
| *(fixed INT8)* | 32 | 8.0 | −0.0006 |
| *(fixed INT4)* | 0 | 4.0 | +0.0050 |

The 0.005 row is from an earlier run on an H200; the others are from an H100. Most layers seem to have
an INT4 KL between 0.003 and 0.005, so a small change in tau, or noise in the KL, flips nearly all of
them together. Tuning tau more finely does not remove that.

**The KL may not point at the layers that matter.** At tau 0.005 the layer with the highest KL got
INT8, and the loss did not improve. The old research found the same weakness: the KL tracked loss
within a request weakly on RULER (rho 0.16) and not at all on GSM8K.

**It only looks at keys, over 64 recent tokens.** It ignores error in the values, and it may miss
damage to older context.

**INT4 is already very good.** It costs about 0.005 nats here. A better rule can win back no more than
that on this test, so finding a task that INT4 fails is as important as better math. None is known: INT4
matched full precision on every task tried so far. INT2 does fail, on 8B retrieval at 32K tokens (0.13 on
RULER, old emulation). So the clearer test may be **below** INT4's memory: can a mix at 3 to 3.5 bits keep
the score that INT4 gets?

## Ideas worth trying

1. **Share a budget instead of using a threshold.** Pick the tiers that minimize total expected damage
   subject to an average number of bits, for example by giving INT8 to the layers with the most KL
   saved per extra bit. That removes the cliff, because the number of INT8 layers is then set directly.
2. **Test the signal first.** Raise one layer at a time to INT8, record the real change in loss, and
   check whether any cheap signal ranks the layers correctly. If every layer matters about equally, no
   per-layer rule can beat a fixed setting, and that would be a useful result too.
3. **Better signals:** KL weighted by the size of the values, error in the attention output instead of
   the weights, or a sample of old tokens as well as recent ones.
4. **Less flipping:** use separate thresholds for moving up and down, or the variance of the KL.

## What the rest of the system lets you do

| Change | Work needed |
|---|---|
| Any rule that picks 2, 4 or 8 bits per layer | none in the kernels: each block's tier is read at run time |
| A different measurement | `canary.py` only, if it uses the queries and keys already collected |
| Choosing per block instead of per layer | done: change the scores (`control.set_scores`) or write a policy (below) |
| Moving memory from one layer to another | done: all layers share one chunk pool |
| New precisions (3 or 6 bits), or a precision per head | new storage format and new kernels |

Speed differs little between tiers. One decode call for 64 sequences of 1K tokens takes 94 us at INT2,
98 at INT4 and 109 at INT8 on an H100. What a lower tier buys is room for more tokens.

**Mixing tiers inside a sequence** (same memory as plain INT4, on an H100): 4-30% slower to read than
plain INT4 when tiers are scattered, 0-10% when each tier sits in long runs. If two choices are about
equally good, prefer the one that keeps neighbouring blocks at the same tier.

**Shrinking a stored block** is cheap. Shrinking 1 block in each of 32 layers takes 0.8 ms in all on an
H100, 8 blocks 1.3 ms, 64 blocks 5.2 ms. INT8 to INT4, INT8 to INT2 and INT4 to INT2 all work, so
"write everything at INT8, decide later" is practical. It ran at 1.39x stock's throughput, 8% behind
plain INT4. Shrinking later adds no error over writing at the lower tier directly (checked on synthetic
data: 1.000x the squared error).

To choose what shrinks yourself, give vLLM a policy. It is asked once, for all layers, whenever new blocks
lack memory:

```python
def policy(pool, chunks):
    blocks = pool.candidates()          # blocks that may shrink
    tiers = pool.tag[:, blocks]         # [layers, blocks]: 2, 4 or 8
    pool.first[blocks], pool.dist[blocks]   # first of its request? how many blocks from its end (1 = last)?
    ...
    return layers, blocks, new_tiers    # e.g. [0, 0, 5], [12, 7, 31], [4, 2, 2]

llm.apply_model(partial(control.set_shrink_policy, policy=policy))
```

`chunks` is how much is missing. INT8 to INT4 frees 2, INT4 to INT2 frees 1, INT8 to INT2 frees 3. If the
policy frees less, the built-in rule covers the rest. `tests/echokv_vllm/shrink_policy_driver.py` is a complete
example. To shrink blocks between steps instead, call `pool.shrink(layers, blocks, bits)`
(`pool = impl.store.pool`, `impl` from `control.iter_layers(model)`); the data moves with the next step.

Only completely filled blocks can shrink. A block grows back only with `ECHOKV_HOST_GIB` set (`ChunkPool.grow`). With tensor parallelism every
GPU must choose the same blocks. With an 8-bit budget, call `kernels.shrink.warm(store)` once at
startup, or the first shrink waits for the kernels to compile.

**Watch the memory budget.** All layers at INT8 under a 6-bit budget do not fit once the cache is full,
and blocks shrink to INT4 or, if that is not enough, INT2. Check `squeezed_blocks` (to INT4) and
`demoted_blocks` (to INT2) before trusting a quality number. `avg_bits_now` is the average over the
blocks in the cache; `avg_stored_bits` counts tokens at the tier they were written at.

## Testing an idea

**Careful:** a prompt chunk now reads its own tokens exactly, so the prompt loss that `echokv_quality_sweep.py` reports is
close to zero for any setting when a passage fits in one chunk. To see what a tier costs, use
`evaluation/serving/echokv_task_quality.py`, which makes vLLM generate known text and compares every prediction with stock.

**On a laptop, without a GPU** (about a minute on a Mac after the model download; too small a sample
to judge quality, but it shows whether the rule behaves):

```bash
.venv/bin/python -m pytest -q tests/echokv_vllm/test_canary_controller.py

TORCH_COMPILE_DISABLE=1 .venv/bin/python evaluation/serving/echokv_quality_sweep.py \
  --model unsloth/Llama-3.2-1B-Instruct --static 4 --taus 0.005 --mem-bits 6 \
  --passages 2 --passage-tokens 256 --warmup-tokens 16 --quiet --out /tmp/sweep.json
```

The JSON lists every layer's KL at each tier (`layers[i].ema`), its chosen bits, `squeezed_blocks` and `demoted_blocks`.

**On a GPU**, the comparison that counts:

```bash
python evaluation/serving/echokv_quality_sweep.py --model unsloth/Llama-3.1-8B-Instruct \
  --dtype bfloat16 --kv-cache-mib 8192 --static 8 4 --taus 0.003 0.004 0.005 --mem-bits 6 8 \
  --passages 32 --passage-tokens 2048 --quiet --out sweep.json
```

**To try a fixed set of tiers**, such as one worked out offline, start vLLM with `ECHOKV_FROZEN=1`,
`ECHOKV_MEM_BITS=8` and `VLLM_ALLOW_INSECURE_SERIALIZATION=1`:

```python
from functools import partial
from echokv_vllm import control
tiers = [8 if i in (13, 14) else 4 for i in range(32)]
llm.apply_model(partial(control.set_tier_vector, bits=tiers))
```

## What counts as a win

At the **same average bits**, lower loss or higher task accuracy than a fixed setting. Report:

- fixed INT4 and fixed INT8 next to the new rule, always
- average bits, `squeezed_blocks`, `demoted_blocks` and throughput along with quality
- several seeds for task scores; loss differences under about 0.003 nats are noise

Earlier attempts and why they failed are in [CLAUDE.md](../CLAUDE.md) under "What didn't work".
