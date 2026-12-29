# EchoKV for vLLM

`echokv_vllm/` adds a closed-loop, mixed-precision KV cache to stock vLLM
0.32 as an attention-backend plugin. There is no vLLM fork. Each layer's
KV precision (INT8, INT4 or INT2) is chosen live by a canary-driven
controller, every cache block keeps the precision it was written at, and
the savings are real: vLLM's own allocator fits more tokens in the same
memory.

## Quick start

```bash
pip install vllm==0.32.0
pip install -e .                       # registers the plugin; other vLLM versions are refused

# a server that finds its own setting (next section), with 16 GiB of CPU memory to bring precision back
ECHOKV_ENABLE=1 ECHOKV_AUTO=1 ECHOKV_HOST_GIB=16 vllm serve meta-llama/Llama-3.1-8B-Instruct --block-size 64
```

In Python, set the same variables before `LLM(model=..., block_size=64)`. The block size is any multiple of 32; everything was measured with 64. EchoKV becomes
vLLM's attention backend by itself; if you choose another one, the server refuses to start. `VLLM_ALLOW_INSECURE_SERIALIZATION=1` is only needed for the functions of
`control.py` that take a model. With Ray, pass the `ECHOKV_*` variables on to the workers: `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY=ECHOKV_`.

### A server that sets its own bits

`ECHOKV_AUTO=1`. You choose how far answers may drift from the original model; the server chooses the memory.

1. It starts at INT4's memory and checks 2% of the requests against full precision ("Watching quality"), 10% while it is still searching.
2. A check that drifted more than `ECHOKV_CHECK_LIMIT` raises the average by 0.225 bits, one that did not lowers it by 0.025. That comes to rest where one check in ten fails (`tuner.py`).
3. More bits mean that fewer tokens fit, fewer mean more. Nobody is preempted for it. Which layers and blocks get INT8, INT4 or INT2 is decided per block as before, by price.

**What it promises.** On average over many checks, at most 10% of the requests drift more than the limit. Not more than that:

- **Not for every few hundred requests.** In the longest test one of three phases had 22%: at 2% checks, 800 requests are 16 checks. `ECHOKV_CHECK_RATE=0.05` with `ECHOKV_CHECK_LIMIT=0.0015` stayed below 12% in all three, for 5% of the speed.

- **Drift is closeness to the original model, not correctness.** 0.002 nats per token is a bit stricter than INT4 (most articles drift more at INT4, about a tenth at live 3.5 bits; Llama-3.1-8B). A single lost
  fact can stay below it, which is why the bits do not go below what the model's calibration vouches for (3.5; 4 without a table) unless you set `ECHOKV_MEM_BITS`.
- **It learns after the fact.** When easy work turns into hard work, a few hundred requests are served with too few bits first, at the least those already running.
- **One setting for everybody.** If 8% of the traffic is much harder than the rest, all of it may drift too far while the total still says 8%. `echokv_task` shows the drift by kind.
- **Not checked, so not covered:** structured output (JSON schemas, choices, forced tool calls: vLLM reports its log-probabilities after the grammar has ruled out tokens, so there is nothing to compare), requests with images, prompt embeddings or LoRA adapters, and those that ask for `logprob_token_ids` (`skipped` and `echokv_checks_skipped_total` count them). They get the bits that the rest of the traffic needs. If hardly anything can be checked, pin the bits yourself.

**What it costs.** A check is one prefill of prompt and answer, ahead of waiting requests and without the prefix cache. At 2% that is little, but with long cached prompts it can be a large part of all prefill work:
lower `ECHOKV_CHECK_RATE` there.

**Watching and steering it.** The log says when the bits change, every 20 checks how they went, and every 10 minutes if the limit cannot be held. With
`VLLM_PLUGINS=echokv,echokv_http` the server also answers (`http.py`; keep these routes off the public network):

```bash
curl localhost:8000/echokv                                  # everything, as JSON
curl localhost:8000/echokv/metrics                          # for Prometheus: bits, drift, share over the limit, echokv_limit_unreachable
curl -X POST localhost:8000/echokv/bits -d '{"bits": 6}'     # pin a setting: safe and small, while you look into something
curl -X POST localhost:8000/echokv/bits -d '{"bits": null}'  # back to automatic
```

Turning EchoKV off needs a restart without `ECHOKV_ENABLE`. vLLM's own `kv_cache_usage` counts blocks that are held back as used.

**Tested:** one GPU, `LLM` and `vllm serve`. **Not tested with ECHOKV_AUTO:** several GPUs per model, mixture-of-experts models, quantized weights.

All settings are `ECHOKV_*` environment variables (`echokv_vllm/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `ECHOKV_AUTO` | 0 | 1: the server moves the bits itself, see above. Changes the defaults below: `ECHOKV_MEM_BITS` (now the lowest setting) to what the calibration vouches for, `ECHOKV_START_BITS` to 4, `ECHOKV_SCORES` to `auto` with `ECHOKV_LIVE=1`, `ECHOKV_CHECK_RATE` to 0.02. |
| `ECHOKV_AUTO_SHARE` | 0.1 | Share of requests that may drift more than the limit. |
| `ECHOKV_MEM_BITS` | 4 | Memory budget in bits/element, any number from 2 to 8, averaged over the whole cache. vLLM sizes the cache for it. |
| `ECHOKV_SCORES` | unset for budgets 2, 4, 6, 8; else `generic` | Choose tiers per block, by price, from this table: `auto` (the shipped table named like the model), `llama-3.1-8b-instruct`, `qwen3-8b`, `generic` or a path. Replaces the controller. |
| `ECHOKV_LIVE` | 0 | 1: correct that table block by block with what each prompt's last queries read. Needs a calibrated table, not `generic`. |
| `ECHOKV_LIVE_INTERVAL` | 0 | Steps between measurements of generating requests as well (0: never; 64 costs about 3% of the speed). |
| `ECHOKV_HOST_GIB` | 0 | CPU memory per GPU for copies, and for prefixes that vLLM drops. Needs `ECHOKV_SCORES` or `ECHOKV_FIXED_BITS`. See "Precision that comes back". |
| `ECHOKV_START_BITS` | `ECHOKV_MEM_BITS` | Average bits to start with, up to 8. `ECHOKV_MEM_BITS` is then the lowest setting, `control.set_bits(llm, bits)` moves between it and 8 while the server runs. |
| `ECHOKV_CHECK_RATE` | unset | Share of requests whose quality is checked against full precision, e.g. 0.01. See "Watching quality". |
| `ECHOKV_CHECK_LIMIT` | 0.002 | Drift a request may have, KL in nats per token. With `ECHOKV_AUTO=1` the bits follow it, otherwise it is only counted. |
| `ECHOKV_CHECK_LOG` | unset | File for the result of every check. |
| `ECHOKV_TAU0` | 0.01 | Per-layer canary KL budget: the quality/memory knob. |
| `ECHOKV_FIXED_BITS` | unset | Pin every layer to one tier, with the controller off (static baselines). |
| `ECHOKV_INIT_BITS` | highest tier the budget fits (8, 4, 4, 2 for budgets 8, 6, 4, 2) | Starting tier. |
| `ECHOKV_CANARY_INTERVAL` | 64 | Canary fires every N forward steps per layer. |
| `ECHOKV_TAU_SCALING` | none | `sqrt`: τ0·√(max(L, L0)/L0), loosening only above L0. |

Runtime control (read state, freeze, set tiers or τ) goes through
`llm.apply_model` with the functions in `echokv_vllm/control.py`.


### Watching quality

`ECHOKV_CHECK_RATE=0.01` sends 1% of the finished requests, prompt and answer, through the model once more as a prompt. A prompt chunk reads its own keys and
values exactly, so that gives (nearly) full-precision predictions to compare the served ones with. It works with `vllm serve` and on stock vLLM (`ECHOKV_ENABLE=0`), and clients
do not notice, except that a check takes one prefill. In Python: `control.engine_state(llm)["check"]`, `control.finish_checks(llm)`. `extra_args={"echokv_task": "facts"}` (`vllm_xargs` over
HTTP) reports a request under that name (at most 50 names), `{"echokv_check": False}` refuses its check, and `True` asks for one. Asking works with `ECHOKV_CHECK_RATE=0` or `ECHOKV_CHECK_ASKED=1` only,
since it lets a client buy a prefill of its whole prompt; the result is reported but does not move the bits.

It uses `prompt_logprobs`. vLLM's V2 runner (the default on CUDA) computes them 1,024 tokens at a time; the older V1 runner does all at once, which can run out of memory on long prompts.

### Changing the bits while running

```python
from echokv_vllm import control     # server started with ECHOKV_MEM_BITS=3 ECHOKV_SCORES=auto ECHOKV_LIVE=1
control.set_bits(llm, 4)            # fewer tokens fit, each keeps more bits
control.engine_state(llm)["capacity"]   # blocks in use, whether the change is complete, preemptions
```

vLLM has as many blocks as the lowest setting allows. For more bits, the ones with the highest ids are taken out of use as they become free, and their pages serve the others as
pool memory (`capacity.py`). With `ECHOKV_AUTO=1` a setting made this way stays until `control.set_bits(llm, None)`. Details and limits: [SELF_TUNING.md](SELF_TUNING.md), step 2.

### Precision that comes back

`ECHOKV_HOST_GIB=12` keeps copies of what blocks give up in the CPU's memory (per GPU, at INT4 or below; for documents beyond what the GPU holds, 41 KB per token at Llama-8B size plus a third: a quarter of the ring is always being rewritten). **Turn it on with prefix caching**: without it, a cached
document has lost much of its precision by the time a second question arrives (RESULTS.md, "When the work changes").

- *When a block grows back:* a prompt chunk is about to read it (a cached prefix), or, every 16 steps, for any running request, if it is worth at least twice what the memory costs
  (`ChunkPool.grow`, `MARGIN`). Finished requests get nothing.
- *What it pays with:* free memory first, then the cheapest blocks of others, which leave copies themselves.
- *What it returns to:* the stored bytes of its copy, INT4 at most: an INT8 block leaves exactly what shrinking it to INT4 gives. INT8 copies took twice the room and pushed older documents out (RESULTS.md).
- **Blocks vLLM drops are kept too** (`host_tier.py`). When vLLM reuses a cached block, its content goes to the same ring under the block's hash; a later prompt that starts with
  it (or a preempted request that comes back) gets it back instead of being read again. vLLM's scheduler sees a KV connector, the workers see (block, slot) pairs with the
  step. Before a prefix is promised the workers are asked what the ring still holds. Prefixes under 4 blocks are recomputed. `control.engine_state(llm)["host"]` counts;
  `ECHOKV_HOST_EVICTED=0` turns this part off.
- It also works with `ECHOKV_FIXED_BITS=4`: a plain INT4 server with a prefix cache in the CPU's memory.
- Not supported: vLLM's old Ray executor (`VLLM_USE_RAY_V2_EXECUTOR_BACKEND=0`), which does not order questions to the workers with the steps. A wrong answer there stops the server, it
  does not serve wrong data.
- `control.get_state(...)["spare"]` counts bytes and blocks moved. `evaluation/serving/echokv_again.py` measures second questions.

### A new model

Calibrate once, on one GPU (minutes at 8B; 26 s for a 0.5B model on a laptop):

```
python -m evaluation.quality_contract.budget --model ORG/NAME --out /tmp/name --table
```

It runs 8 sample texts, writes `echokv_vllm/score_tables/NAME.npz` and prints which budget to use. Then serve with
`ECHOKV_SCORES=auto ECHOKV_LIVE=1 ECHOKV_MEM_BITS=3.5`.

How it stays safe on models nobody has tried:

- **The table says how much a request's blocks are worth on the whole, the live score which of them matter.** Each request's live
  scores are scaled so that its typical block scores what the table says. Without that, requests with loud queries took the memory
  of quiet ones, and on Qwen3-8B live scores did worse than the table alone.
- **A measurement can raise a block without limit but lower it only to half the table's score.** It says what the prompt's last queries
  read; the answer may still need something else.
- **A prompt's blocks wait for their measurement at INT4 or better** (`ChunkPool.hold`, about 4 steps). Before this, the table alone wrote about a third of a prompt at INT2, and the measurement came too late to save a fact.
- **The calibration checks itself.** Every sample text is scored by a calibration that never saw it. The table's `safe_bits` is the
  lowest of 3.5, 3.75 and 4 bits from which on no text did worse than INT4; if there is none it says so: use plain INT4.
  The plugin logs a warning when `ECHOKV_MEM_BITS` is below it.
- **It never recommends less than 3.5 bits.** Below that, one badly judged block can ruin an answer, and 8 texts do not show it
  (`results/live_score_sim/`, `cliff.txt`, `pick.txt`).
- **It does not hang on the calibration being good.** On both 8B models, live scores with the other model's calibration, or with no
  per-layer correction at all, are still predicted to beat INT4 on every held-out text at 3.5 bits. Total damage: about the same as with
  their own (borrowed), 20-30% more (none), see `general_8b.txt`. Use all 8 texts: on Qwen3-8B two were clearly worse. Two calibrations
  of one model differ by 10-40% per text, because sensitivities are sampled.

These are predictions from gradients on 8 texts per model, not served requests, and they missed the problem with loud requests.
Measure a new model in vLLM before relying on it: `evaluation/serving/echokv_task_quality.py`.

## Design

### Quantization (decided by measurement)

* **K: per channel, over groups of 32 tokens (KIVI).** The open group of
  each block is held in a full-precision residual buffer until its 32nd
  token arrives.
* **V: per token, in groups of 32 along head_dim.**
* Both store an **fp16 scale and fp16 min** per group.

Two findings drove this:

1. **Bug in the repo's reference quantizer** (`evaluation/motivation/kivi.py`).
   It used an integer zero-point clamped to `[0, 2^b−1]`, which cannot
   represent groups that don't span zero. Values in [10, 11] reconstruct
   about 10 off, at INT8 and INT4 alike. K outlier channels are exactly
   such groups. The paper's emulation numbers were produced with this
   quantizer.
2. **Per-channel K wins by a wide margin** (WikiText-103, ΔNLL vs FP,
   simulated with post-RoPE K/V):

   | ΔNLL (nats) | Qwen2.5-0.5B INT4 | INT2 | Llama-3.2-1B INT4 | INT2 |
   |---|---|---|---|---|
   | per-token K (old) | +1.67 | +5.50 | +0.041 | +3.78 |
   | center + Hadamard | +0.28 | +3.49 | +0.044 | +2.30 |
   | **per-channel K** | **+0.011** | **+0.71** | **+0.018** | **+0.69** |

   K group 16 is slightly better at INT2, but its metadata costs 2
   bits/element. 32 costs 1 bit/element.

### Storage (`tiered_cache.py`)

vLLM allocates all layers' caches as one buffer. EchoKV divides it anew: one fixed page per
layer and block, then one pool of chunks that all layers share.

```
page: [ header | V stats [H,bs,2,D/32] | K scale, K min [bs/32,H,D] | chunk 0 ]   (64-byte aligned)
pool: [ chunk | chunk | ... ]
```

* A chunk is `[K or V, head, token, code bytes]`, so everything one head's
  attention program reads is contiguous.
* Codes `2j` and `2j+1` of each 32-bit word sit 16 bits apart: one shift and
  one mask turn a word into two 16-bit values (`quant.pack`).

* A chunk holds one block's K+V codes at INT2.
* An INT2 block lives in its own chunk 0. INT4 takes 1 chunk from the pool
  and INT8 takes 3; the page header lists them. The pool holds
  `mem_bits/2 - 1` chunks per page on average, so any budget from 2 to 8
  bits works, and a layer that matters little lends memory to one that
  matters a lot.
* The backend's `customize_spec` declares exactly these bytes, so vLLM's
  profiler, allocator and scheduler budget them.
* **Forward-only tiers:** a block's tier is set when its first token is
  written, and changing a layer's tier never rewrites old blocks.
  Attention reads every block at its own tier.
* **Memory pressure** (`pool.py`): lowering a block frees chunks and costs an
  estimated damage, `score * (noise(new tier) - noise(old tier))`. The
  cheapest damage per chunk goes first. Blocks about to open take part in
  the same sale, so they can open lower instead. The bookkeeping is on the
  host; `kernels/shrink.py` then moves every layer's blocks in one launch,
  before the step's other writes.
* **Scores** (`scores.py`): per layer, one for a request's first block and
  then by distance from the request's end. A block missing from the current
  batch belongs to a finished request and goes first (with prefix caching it
  keeps a tenth of its score).
* **With `ECHOKV_SCORES`**, the current price also sets the tier blocks open
  at, so most are written at the tier they keep.
* **Residual eviction:** if residual slots run out, the least-recently
  written open group is sealed. Its tokens are quantized now; any later
  tokens in that group reuse its stats, clamped. That is lossy, never
  corrupt.

### Write path

* Once per step, the metadata builder does all host-side work for every
  layer:
  * A `WritePlanner` works out, from the slot mapping alone, which blocks
    open, which K groups complete, residual slot assignment, evictions and
    each key's K_ref ring row. The slot mapping comes from a host mirror
    of vLLM's block table, so no device-to-host copy is needed.
  * The chunk pool opens blocks in every layer (host decisions; all page
    headers are written by one op).
  * One host-to-device copy uploads the whole step's metadata.
* Each layer's KV update is then two kernel launches and nothing else:
  * Triton K-finalize for completed groups.
  * One Triton token kernel: V quantize, K to the residual (open groups)
    or to codes under stored stats (sealed groups), and K into the K_ref
    ring.
  * The tier is a runtime value, so one launch covers all tiers.

### Read path

* **Decode:** a Triton paged-attention kernel (flash-decoding with split
  KV) reads each block at its tier and takes the open group's K from the
  residual.
  * **Batch-invariant:** fixed split boundaries per sequence, so a
    request's output doesn't depend on its batch neighbours.
  * **No dequantization:** with `x = 1 + code / 2^bits` (an fp16 built by
    bit operations), `q·K = (q·scale·2^bits)·x + Σ(q·min − q·scale·2^bits)`.
    K scales go into the queries, V scales into the softmax weights, and the
    rest is an offset per group, so each 64-token block costs two dot
    products on its codes.
  * **Launch config:** timed once at startup on a synthetic cache
    (`kernels/tune.py`; `ECHOKV_AUTOTUNE=0` skips it).
* **Prefill chunks:** one Triton kernel dequantizes the contexts into a
  dense buffer (at most 64K tokens at a time), then flash-attention runs on
  it. Chunks of 16 tokens or fewer go through the decode kernel, one entry
  per token.
* **CPU, or no Triton:** a PyTorch gather, dequantize and SDPA.

### Controller (`canary.py`, `controller.py`)

* **Canary:** an FP32 ring of the last 64 keys per layer, filled by the
  write kernel. Every `ECHOKV_CANARY_INTERVAL` steps, attention copies a
  few query rows aside. At the next step the builder computes
  δ̂_b = KL(softmax(Q·K̃_b) ‖ softmax(Q·K_ref)) for b ∈ {2, 4, 8}, for
  all layers in one batched computation.
  * K̃_b is the cache's exact K format, so the canary measures what the
    cache does.
  * Under TP, δ̂ is averaged across ranks, so every rank makes the same
    decision.
* **Controller:** keeps an EMA of δ̂ per tier and picks the lowest tier
  under τ, never above what the memory budget sustains (`ECHOKV_MAX_BITS`):
  INT8 blocks under a 4-bit budget would only make other blocks shrink.

### CUDA graphs

* The builder reports `AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE`.
  vLLM's default mode then replays decode-only steps as one full CUDA
  graph, attention included. Mixed prefill/decode steps run piecewise,
  with attention eager.
* This works because `forward` and the KV update only launch kernels on
  device metadata:
  * The metadata sits at fixed addresses (a persistent buffer).
  * Every host decision (planning, block opens, seals, the canary) happens
    in the builder, which runs every step outside the graph.
  * Kernels launch at their full captured grid and mask padding by
    device-side counts.
  * Decode splits each sequence into a fixed number of splits, sized from
    its own length.
* `ECHOKV_CUDAGRAPH=0` reports `NEVER` instead, so attention always runs
  eagerly.

## Results on GPU (DGX Spark, GB10, Llama-3.1-8B-Instruct, bf16)

Raw files: `results/echokv_gpu/dgx_spark_Llama-3.1-8B-Instruct/`. All 52
unit tests (Triton kernels compiled on sm_121) and the end-to-end vLLM
test pass.

**Quality.** WikiText-103, 32 passages × 2,048 tokens; prompt NLL vs stock
vLLM (1.886). INT4 differences under ~0.003 are noise: they come from
rounding flips.

| config | ΔNLL | perplexity | stored bits | tiers |
|---|---|---|---|---|
| INT8 | −0.0006 | ≈0% | 8.0 | all INT8 |
| INT4 | +0.0066 | +0.7% | 4.0 | all INT4 |
| INT2 | +0.196 | +22% | 2.0 | all INT2 |
| live τ=0.005 | +0.0065 | +0.7% | 4.25 | INT4, layers 13–14 INT8 |
| live τ=0.01 (default) | +0.0066 | +0.7% | 4.0 | all INT4 |
| live τ=0.05 | +0.0152 | +1.5% | 3.94 | layer 0 INT2 |

**Capacity and speed.** 8 GiB KV budget, 256 × (1024 in, 256 out),
CUDA graphs on (piecewise). Measured before the speed fixes in 7372522.

| config | KV tokens | capacity | out tok/s | speed |
|---|---|---|---|---|
| stock (bf16) | 65,536 | 1.00× | 347 | 1.00× |
| INT8 | 116,288 | 1.77× | 158 | 0.46× |
| INT4 | 209,024 | 3.19× | 171 | 0.49× |
| live, 6-bit budget | 149,440 | 2.28× | 156 | 0.45× |
| live, 4-bit budget | 209,024 | 3.19× | 169 | 0.49× |

Takeaways:
* INT4 with per-channel K is nearly lossless at 8B, giving 3.2× KV
  capacity for +0.7% perplexity.
* The controller correctly finds INT4 safe everywhere. INT2 costs more
  than it saves, so it should stay a last resort.
* Throughput is the open problem. Targeted so far:
  * PyTorch prefill
  * fp32 decode dots
  * per-layer host work

GPU porting issues found on this machine, all fixed:
* Triton's branch-typing rule
* the ~100 KB shared-memory limit
* never-written blocks read during warmup
* vLLM's 0.92 memory-utilization default on unified memory
* a teardown abort

## Results (macOS CPU, fp32, vLLM 0.32.0)

**Quality vs memory.** Prompt NLL on WikiText-103 against stock vLLM. Live
rows warm up on generation first.

| | Llama-3.2-1B ΔNLL | bits | Qwen2.5-0.5B ΔNLL | bits |
|---|---|---|---|---|
| static INT8 | +0.0001 | 8.0 | +0.0001 | 8.0 |
| static INT4 | +0.0209 | 4.0 | +0.0116 | 4.0 |
| static INT2 | +0.746 | 2.0 | +0.749 | 2.0 |
| live τ=0.005 | +0.0015 | 7.75 | +0.0001 | 8.0 |
| live τ=0.01 | +0.0209 | 4.0 | +0.003–0.0045 | 6.7–7.0 |
| live τ=0.02 | +0.0209 | 4.0 | +0.0114 | 4.5 |

τ is a real quality/memory knob, and the controller avoids INT2. On these
small models, per-layer adaptivity is roughly neutral against a uniform
INT8/INT4 mix at equal bits. The big gain came from the quantizer.

**KV capacity in vLLM, same budget.** Llama-3.2-1B, 256 MiB, measured from
vLLM's allocator. Per-token byte counts match the layout's prediction
exactly.

| | vs fp16 |
|---|---|
| INT8 | 1.8× |
| INT4 | 3.2× |
| INT2 | 5.6× |

These include scale/min overhead.

**Correctness checks**
* Attention path vs stock vLLM with FP K/V: mean |Δlogprob| 1e-5.
* Store vs oracle: bit-identical.
* TP=2: identical EMAs and tiers on both ranks.
* Greedy outputs for repeated prompts: 36/36 identical without memory
  pressure, like stock vLLM.
* Stress test: 48 requests in a 19-block cache with prefix caching. No
  errors; 87 demotions; output stays coherent.

## Testing

```bash
pytest tests/echokv_vllm                     # 40 tests; Triton cases skip without CUDA
pytest -m slow tests/echokv_vllm             # + boots real vLLM
docker build -t echokv-triton-interp docker/triton-interp
docker run --rm -v "$PWD":/work echokv-triton-interp python -m pytest -q -p no:cacheprovider tests/echokv_vllm
bash scripts/echokv_gpu_validate.sh          # on a CUDA box: tests, quality sweep, throughput
```

The interpreter run puts every store write and decode in the tests
through the Triton kernels and checks them against the PyTorch oracle.
That verifies kernel logic without a GPU. `scripts/echokv_compile_check.py`
(in `docker/triton-compile`) compiles them to H100 machine code offline.
On an H100 the `fast-decode` kernels pass the same tests;
`scripts/echokv_lambda_h100.sh` runs them there with the benchmarks.

macOS needs one vLLM 0.32 fix (`vllm_patches/0001-*.patch`, CPU
slot-mapping shim argument names).

## Limitations

* **Preempted or re-chunked requests can produce different (equally
  valid) greedy outputs.** During decode a query sees its own K group in
  full precision (from the residual); when vLLM recomputes a preempted
  request as a prefill, those tokens are read back quantized. The fix is
  prefill attention with "own group exact" semantics, merging two partial
  attentions by log-sum-exp.
* **Precision given up is gone unless `ECHOKV_HOST_GIB` is set**, and a block that opened at INT2 has no better copy.
* **EchoKV needs GPU memory outside vLLM's cache:** a full-precision buffer for the open 32-token groups, about 2 MiB per `max_num_seqs` for Llama-3.1-8B. That is 2 GiB at vLLM's default of 1,024; set
  `--max-num-seqs` to what you need. All benchmarks here take it off EchoKV's share.
* **Only full blocks shrink.** The last, partly filled block of a finished
  request keeps its chunks until vLLM reuses it. That only matters in tiny
  caches.
* **A named score table fits one model** (its number of layers), and does
  not work with pipeline parallelism; `generic` does, with each rank
  balancing its own layers.
* **Unsupported:** speculative decoding, KV transfer and offloading, sleep mode, models
  with several KV cache groups (all refused at startup), sliding window, ALiBi, soft-cap, sinks, MLA,
  encoder-decoder. Head size must be divisible by 32 (powers of two for
  the Triton path).
