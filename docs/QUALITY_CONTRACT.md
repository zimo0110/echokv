# Replacing τ with a quality contract

**Proposal.** Drop τ. The user states a contract instead: *at most a fraction α of requests may lose more
than ε nats/token of output KL.* One internal knob, a price λ in nats per bit, is calibrated so the contract
holds, then corrected online. If the user does not want to pick ε either, set it to uniform INT4's own
(1−α) quantile; the contract then reads "no worse than INT4" and nothing is left to tune.

**Status.** Validated by fake quantisation on Qwen2.5-0.5B and Llama-3.2-1B, 1,536-token prefixes, 512-token (or
short-answer) continuations. The block choice (not the contract itself) was then tested on Llama-3.1-8B at 8K and 32K:
at INT4's memory it does 11-12x less damage than INT4 on ordinary text, but no task score improves, because INT4 already
answers every retrieval question we asked ([RESULTS.md](../RESULTS.md)). Not yet run on 70B or in the plugin.

## 1. Why τ cannot be tuned

τ compares each layer's canary δ_ℓ (attention KL over the last 64 keys) with one number. Three problems:

1. **δ is not damage.** Rank correlation across layers between δ₄ and the measured output KL of quantising that
   layer alone, per workload: Qwen +0.03, −0.45, +0.11, +0.07; Llama −0.34, −0.05, +0.05, −0.22. δ sees only
   recent keys, ignores V (34–52% of the damage), and is not converted to output units.
2. **One τ means a different quality for every model and workload**, because δ has no fixed exchange rate to the output.
3. **Layers are the wrong unit.** See the band in §2.

With τ calibrated as fairly as possible (§4), the canary needs as many bits as, or more than, uniform quantisation.

## 2. The math

**Damage.** For a request, D = mean over output tokens of KL(p_FP ‖ p_quant). To second order in the
quantisation error,

    D ≈ Σ_u C_u · g(b_u),   g(b) = 1/(2^b − 1)²,   C_u = (1/24T) Σ_{groups in u} R² · Σ_i (∂ log p(y)/∂x_i)²

for units u (layer × K/V × block), group range R, y sampled from the model. One backward pass gives every C_u.
Checks: the sum of solo INT4 damages matches the measured total within 7% on all 8 model–workload pairs; INT4/INT8 damage
is 286–384× (theory 289). At INT2 the expansion breaks: INT2/INT4 is 22–51× (theory 25), and raw predictions of
mixed INT4/INT2 damage were low by a median 4×. **So predictions are used only to order blocks, never as the budget.**

**Proposition 1 (when adapting pays).** With tiers 2/4/8 and an average of 4 bits, uniform INT4 minimises Σ C_u g(b_u)
unless max C / min C > 2(g(2)−g(4))/(g(4)−g(8)) = **48.2**.
*Proof.* The cheapest budget-neutral exchange takes two units 4→2 and one 4→8. It costs 2C_lo(g(2)−g(4)) and
gains C_hi(g(4)−g(8)). By convexity of g no other exchange has a better ratio. ∎
Measured spread per layer × K/V is 9–42×, below 48: layer-level tiers cannot beat uniform INT4 at 4 bits. Per *block* the
spread is 10⁴–10⁷. This explains the paper's INT4 ≈ EchoKV results and says where adaptation has to happen.

**Price.** Minimising Σ C_u g(b_u) + λ Σ b_u gives, per block, 8→4 when C(g(4)−g(8))/4 < λ and 4→2 when
C(g(2)−g(4))/2 < λ. Under memory pressure, demote in increasing order of C.

**Scoring blocks.** The online score is a closed-form local error energy from the last 128 prefix queries times an offline
gain G per layer × K/V (nats per unit of energy):

    E_V = Σ_t a_t² Var(e^V_t),    E_K = Σ_t a_t² Var(q·e^K_t) ‖v_t − o‖²,    online = G·E

The static score is the mean C_u by layer × position on calibration traffic. Each fails where the other is strong, so
they are combined: log C = w₀ + w₁ log(static) + w₂ log(online), least squares on 8 calibration requests. R² for log C on held-out
requests (squared correlation): Qwen .53 static, .70 online, .72 both; Llama .62, .69, .75.

**Proposition 2 (offline contract).** For each of n calibration requests let s_i be the largest λ such that every smaller
setting has KL ≤ ε. Deploy the ⌊α(n+1)⌋-th smallest s_i. If the new request is exchangeable with them,
P(KL > ε) ≤ α, however bad the score is.
*Proof.* A violation needs s_new < s_(k), k = ⌊α(n+1)⌋; by exchangeability its probability is at most k/(n+1) ≤ α. ∎
A bad score costs bits, not validity. n ≥ 1/α − 1 requests are needed (9 for α = 0.1, 99 for 0.01).

**Proposition 3 (online contract, no assumption on traffic).** On measured requests update
θ ← θ + γ(α − 1[KL > ε]), θ = log λ, and use the safe floor when θ ≤ θ_min. If the floor never violates, then for **any**
sequence of T measured requests

    violations / T  ≤  α + (θ₀ − θ_min + γ)/(γT).

*Proof.* A violation needs θ > θ_min and lowers θ by less than γ, so θ_T > θ_min − γ. Capping θ from above only lowers it, so
θ_T ≤ θ₀ + γ(αT − violations). Combine. ∎
The floor is INT8: its worst KL over 40 requests was 0.00015, against ε ≥ 0.003. (An FP16 floor makes it exact.)
"Measured" means a shadow full-precision pass, so on a random sample of traffic; it costs about one extra request per sampled request.

This is adaptive conformal inference applied to a compression price; the theorems are standard, the use is what is new.

## 3. What to run

1. Offline, per model: one backward pass on 8 requests → G, static map, w. Then ~50+ requests from real traffic → ε (if anchored) and λ.
2. Online: refresh block scores, assign tiers by λ. Shadow ~1% of requests and update λ.
3. Under memory pressure: demote the lowest-scored blocks, not the oldest.

## 4. Evidence

48 fresh requests per model: 24 needle (six codes at random positions, one asked for) and 24 generic (wiki, math, code, chat).
500 random calibration/test halves, α = 0.1. Average payload bits needed to meet the contract:

| score | Qwen "no worse than INT4" | Qwen ε=.01 | Llama "no worse than INT4" | Llama ε=.01 |
|---|---|---|---|---|
| **blend (proposed)** | **3.20** | **3.61** | **3.44** | **3.17** |
| max(static, online) | 3.14 | 3.35 | 3.75 | 3.55 |
| static map only | 3.48 | 4.22 | 3.72 | 3.60 |
| online only | 3.27 | 3.61 | 4.12 | 3.73 |
| canary + τ (current) | 4.02 | 4.45 | 4.02 | 3.85 |
| uniform | 4.01 | 4.36 | 4.01 | 3.72 |
| true Fisher (not deployable) | 2.67 | 2.95 | 3.16 | 3.04 |

Violation rates were 6–9% in every cell. Bits saved by the blend at ε=.01, 90% bootstrap interval: against uniform +0.75 [0.44, 1.03] on Qwen
and +0.54 [0.43, 0.64] on Llama; against the canary +0.80 [0.41, 1.39] and +0.67 [0.62, 0.73].

**Traffic shift** (calibrate on one kind, then serve the other; ε=.01; target 0.10). Violation rate after the shift:

| score | Qwen gen→needle | Qwen needle→gen | Llama gen→needle | Llama needle→gen |
|---|---|---|---|---|
| blend, fixed λ | .26 | .00 | .00 | .13 |
| static map, fixed λ | .41 | .00 | .55 | .00 |
| canary, fixed τ | .20 | .02 | .00 | 1.00 |
| blend, **online λ** | **.11** | **.09** | **.10** | **.10** |

No score survives a shift with a fixed knob. The online update holds the target for every score.

**Memory pressure.** Demoting half the blocks INT4→INT2 (8 needle / 8 generic requests, mean KL):

| victim order | Qwen | Llama |
|---|---|---|
| LRU, as in the plugin | .288 / .107 | .083 / .121 |
| LRU, never the first block | .274 / .017 | .046 / .014 |
| online score | .006 / .006 | .006 / .009 |

The plugin's `_demote_lru` picks the least recently *written* block, so the attention sink goes first. Exempting block 0 is a cheap fix by itself.

## 5. Limits

- **Payload bits only.** fp16 scale + min per group of 32 adds 1 bit per value. "No worse than INT4" is then 4.2 against 5.0 bits on Qwen (−16%)
  and 4.4 against 5.0 on Llama (−11%), not −20% and −14%.
- **The plugin cannot turn 3.2 bits into more tokens today.** Page size is fixed by `mem_bits` (2, 4, 6 or 8), per layer. At INT4's memory
  the gain is lower damage instead. Mean KL, needle / generic (12 each, `results/*_budget.json`):

  | at 4.0 bits | Qwen | Llama |
  |---|---|---|
  | uniform INT4 | .0050 / .0039 | .0020 / .0039 |
  | our blocks, 4 bits per layer (today's layout) | .0053 / .0021 | .0011 / .0027 |
  | our blocks, memory shared across layers | .0008 / .0010 | .0005 / .0018 |
  | that same mix of tiers, but oldest blocks shrunk first | .0572 / .1098 | .0441 / .1155 |

  The shared mix is 8–11% INT8, 66–77% INT4 and 16–23% INT2 blocks.

  Writing blocks at INT8 first and shrinking them later costs almost nothing extra (.0053 → .0054, .0011 → .0010).
- `max` was fixed as the choice before the Llama run; the blend was defined beforehand too but is preferred after seeing both models. Confirm it on a third model.
- An earlier set of 40 Qwen requests, used while developing, had the static map ahead at strict ε. It fell back on fresh requests.
- Knobs were interpolated between measured grid points so every score could spend the full α. Real uniform quantisation has only three settings, so "uniform" is favoured.
- Proposition 2 is marginal: 10% overall can be 0% on one traffic class and 20% on another. If classes matter, calibrate each and take the safest λ.
- With ε anchored on the same requests that set λ, the guarantee is approximate; use separate requests to make it exact. Measured violations were 8%.
- The shift test resamples 24 requests per class; it is a simulation, not a trace.
- KL is teacher-forced and per token. It has not been tied to task accuracy here, and the earlier in-repo check found almost no correlation between δ and ΔNLL.
- The online score needs attention over the full prefix for 128 queries; its cost on GPU is unmeasured.

## 6. Where this sits in the literature

- [TRACE](https://arxiv.org/abs/2611.34954): conformal guarantee for cache *eviction*, calibrated offline. So "first distribution-free guarantee for KV compression" is taken.
- [WitCert](https://arxiv.org/abs/2607.28699): certified attention-level error bounds for KV quantisation. It lists conformal calibration of its threshold on live traffic as future work.
- [Downshift](https://arxiv.org/abs/2612.18060): runtime INT8→INT4→INT2 demotion in vLLM, fixed layer order, victims by blocks freed. It overlaps most of the systems contribution.
- [KVTuner](https://arxiv.org/abs/2502.04420), [KVmix](https://arxiv.org/abs/2506.08018), [RDKV](https://arxiv.org/abs/2605.08317): offline or one-shot sensitivity-based allocation.
- [Adaptive conformal inference](https://arxiv.org/abs/2106.00170): the update in Proposition 3.

Defensible claim: *block-level KV demotion priced in output units, with a contract that holds online under traffic shift.* Proposition 1, with its
explanation of why layer-level adaptation ties INT4, is a second contribution.

## 7. Reproduce

    python -m evaluation.quality_contract.run --model Qwen/Qwen2.5-0.5B-Instruct --out evaluation/quality_contract/results/new
    python -m evaluation.quality_contract.analyze evaluation/quality_contract/results/qwen05_contract.json
    python -m evaluation.quality_contract.sensitivity --out evaluation/quality_contract/results/qwen05_sensitivity.npz
    modal run --detach scripts/modal_quality_contract.py --name NAME --args "--tasks 16"     # 8B, long prompts; then --fetch
    pytest tests/test_quality_contract.py

`results/*_demotion.json` (memory-pressure table) and `results/*_budget.json` (the 4.0-bit table in §5) came from exploratory
scripts that are not in the repo; everything else regenerates.
