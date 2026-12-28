# Find the memory setting by itself: build plan (2026-12-28)

**Goal.** The user gives a quality limit instead of `ECHOKV_MEM_BITS=3.5`. The server starts at INT4's memory, checks a few requests, and
moves the setting itself while traffic changes. This is now the paper's main claim. Nothing of it is in the plugin yet.

**The contract.** At most 10% of requests may drift more than the limit. Drift: mean KL to the full-precision model over a request's own
answer, in nats per token. First limit to try: 0.003, close to what INT4 does at its 90% mark on text (0.0033 on Llama, 0.0042-0.0046 on Qwen3,
0.0034 on Qwen2.5, 0.0016 on Mistral). The final number is ours to settle, so keep it a setting.

```
request sampled for checking (1%)  ->  served as usual, with logprobs=20
        ->  its prompt + answer sent once more as a prompt (the check)  ->  KL between the two
        ->  over the limit?  bits += 0.9 * step      under it?  bits -= 0.1 * step
        ->  vLLM admits more or fewer requests       (which blocks shrink: the pool decides, as today)
```

The knob is the average bits, not a price. The pool then needs no change: with fewer tokens in the cache it finds chunks free and shrinks less.

## Why we think it works

`python -m evaluation.quality_contract.switch` replays the saved Llama-3.1-8B damage (87 requests, simulated quantization, 8 to 2.5 bits), output
in `evaluation/quality_contract/results/llama8_switch.txt`. Starting at 4 bits, step 0.25, each result arriving 10 checks late:

| limit | settles at, on text | within 0.1 bit after | facts, then text: over the limit in checks 1-10 / 11-30 | under 12% again after |
|---|---:|---:|---:|---:|
| 0.001 | 3.46 bits | 28 checks | 77% / 12% | 13 checks |
| 0.002 | 3.14 | 41 | 40% / 12% | 14 |
| 0.003 | 2.97 | 48 | 17% / 13% | 19 |

- **Small steps.** With late results a step of 1 bit overshoots (it settles at 4.95 instead of 3.5 bits at limit 0.001). 0.25 does not.
- **At 1% checking, 20 checks are 2,000 requests.** So go to 10% after a failed check, and back to 1% after 20 passes in a row.
- **One setting hides differences.** Text and facts half and half: 10% over in total, but 14-20% of the text and at most 1% of the facts. On the
  small Qwen the facts were the hard half instead (QUALITY_CONTRACT.md, section 4). Always report by kind of task.
- **Not covered:** the replay draws from few requests, stops at 2.5 bits and uses simulated quantization, which was more optimistic than vLLM.

## Step 1: the check

No second model is needed. A prompt chunk already reads its own keys and values exactly, so sending prompt + answer as a prompt with
`prompt_logprobs=20, max_tokens=1` gives (nearly) full-precision predictions for the answer, for the price of one prefill.
`kl()` in `evaluation/serving/echokv_task_quality.py` compares the two top-20 lists.

- **Earlier chunks are read from the cache.** If prompt + answer does not fit one chunk, hold the check's blocks at INT8, not at INT4 as `hold` does.
- **It must not read the served request's damaged blocks** through prefix caching. vLLM skips the cache for `prompt_logprobs` requests by default;
  a test should pin that down.
- **Pick requests when they arrive, at random.** If memory is short, delay a check, never drop it: those are the requests most likely to be damaged.
- Also log how often the most likely token changed. One fact was lost at a KL of only 0.002 (Llama, 3 bits, before the `hold` fix), which a limit of 0.003 misses.

**Done when:** on stock vLLM the check reads close to zero (90% of requests under 0.0003), and with INT4 and 3.5 bits its KL agrees with
`task_quality`'s KL to stock on the same forced texts (means within 20%). If stock is not close to zero, tell us: the limit then has to sit above that noise.

## Step 2: change the capacity while running

vLLM fixes the number of blocks at startup, but it can hold some back. Start with the lowest setting allowed (`ECHOKV_MEM_BITS=3`), which gives the most blocks, and
keep a reserve free. `KVCacheManager.watermark_blocks` (0.32.0, `vllm/v1/core/kv_cache_manager.py:208`) does this: it is a plain attribute, read on every
admission, and applies only to waiting and preempted requests, so raising it stops new ones and does not preempt running ones.

    reserve = num_blocks * (1 - per_token_bytes(3) / per_token_bytes(bits))

| bits | 3 | 3.5 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| reserve (Llama-3.1-8B) | 0% | 11% | 20% | 43% | 56% |

- Allow up to 8 bits: on a hard workload the limit may need more than INT4's 4.
- Read from the source, not tried. It is not a public interface; if it does not hold, `scheduler_cls` accepts our own scheduler class.
- vLLM ignores the reserve when nothing else is scheduled, and running requests can grow into it. Report the real average (`avg_bits_now`), not the target.
- The scheduler lives in the engine core process. For a first version, `LLM` with `VLLM_ENABLE_V1_MULTIPROCESSING=0` keeps everything in one process.

**Done when:** a server started at 3 bits and set to 4 while running holds as many tokens as one started at 4 (within 3%), and changing it preempts nobody.

## Step 3: close the loop

`OnlinePrice` in `evaluation/quality_contract/contract.py` is this update rule with its proof. Use it with bits in place of the log price (sign flipped). The proof needs a
safest setting that never fails, which is why 8 bits must be reachable. Settings: limit, allowed share (0.1), step (0.25), start (4), lowest (3), share checked.

**Test:** Llama-3.1-8B on one H100, text, then facts, then text, about 500 requests each, checking 10% to keep it short. Against fixed 3, 3.5 and 4 bits.

**Done when:**
- after the first 30 checks of each phase at most 10% of checks are over the limit, give or take the noise of that many checks, reported by task;
- it settles within 0.25 bits of the lowest fixed setting that keeps the contract;
- throughput is within 3% of that fixed setting, the checks included.

## Not in this version

- **More memory for a sensitive prompt than for an easy one.** `ChunkPool.relative` evens out requests on purpose, because comparing them raw failed on Qwen3.
  It needs a better score first.
- **Repairing blocks that are already at INT2.** A failed check only helps later requests. Follow-up questions on a shrunk prompt are untested.
- An alarm that drops to INT4 when the limit cannot be held.

## Who does what

Steps 1 and 2 are useful whatever happens: the check measures quality on real traffic, and step 2 ends restarting for each budget. **Before step 3**, we compare
EchoKV with simpler formats at equal real memory (INT4 with half the scaling data, 4-bit keys with 2-bit values). If one of them matches us, step 3 has to run on top of it.
