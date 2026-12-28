# Real 7-8B models without a GPU: which tiers do a fact's blocks get, and what does that cost?

- `stream.py`: prefills with one layer in memory (Apple GPU, bf16), saves each prompt's exact cache (1 GB) and what live scores would measure;
  `score()` gives the output KL for any `bits[layer, block]`. About 35 s per 8K prompt.
- `pool_sim.py`: the served quality test (96 jobs, 64 random-token fillers) in the real `ChunkPool`.
- `facts.py` -> `mistral.txt`, `qwen25.txt`: facts. `text.py` -> `mistral_text.txt`, `qwen25_text.txt`: WikiText, 3 cache states each.
- `same_choices.py`: the pool before and after the change; needs the old one as `old_pool.py` (`git show b54c865:echokv_vllm/pool.py`).

Example, from this folder (weights must be in the Hugging Face cache):

    python stream.py prefill unsloth/mistral-7b-instruct-v0.3 /tmp/mistral f0 f1 f2 41 83 93
    python facts.py unsloth/mistral-7b-instruct-v0.3 /tmp/mistral mistral-7b-instruct-v0.3 3386 3.5,3
