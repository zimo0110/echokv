# EchoKV vs stock vLLM: 20261231_040330_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
20a5695734a952728cf0d58f56400c05ada4667f
```

## Math, code and long reasoning

**short**, 921 questions, compared with stock (90% interval, McNemar's p)

| config | humaneval | math | mbpp | all | difference, points | lost / gained | p | tokens per answer | cut off | wall, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 86.6% of 164 | 78.6% of 500 | 74.7% of 257 | 78.9% | | | | 484 |  | 41 |
| vllm-fp8 | 84.1% of 164 | 77.2% of 500 | 72.4% of 257 | 77.1% | -1.8 +- 1.4 | 38 / 21 | 0.036 | 474 |  | 36 |
| echokv-int4 | 84.8% of 164 | 79.4% of 500 | 74.7% of 257 | 79.0% | +0.1 +- 1.3 | 25 / 26 | 1.000 | 470 |  | 44 |

**thinking**, 260 questions, compared with stock (90% interval, McNemar's p)

| config | aime | humaneval | math level 5 | all | difference, points | lost / gained | p | tokens per answer | cut off | wall, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 23.3% of 60 | 90.0% of 100 | 51.0% of 100 | 59.6% | | | | 5,478 | 90 | 422 |
| vllm-fp8 | 23.3% of 60 | 91.0% of 100 | 54.0% of 100 | 61.2% | +1.5 +- 2.4 | 5 / 9 | 0.424 | 5,358 | 85 | 262 |
| echokv-int4 | 30.0% of 60 | 88.0% of 100 | 57.0% of 100 | 62.7% | +3.1 +- 2.8 | 6 / 14 | 0.115 | 5,405 | 79 | 309 |

**drift** on the same texts, KL x 1000 per token (standard error), and by stretch from start to end

| config | math (24 texts) | code (24 texts) | articles (24 texts) |
|---|---:|---:|---:|
| vllm-fp8 | 6.83 (0.24); 7.72 / 6.16 / 6.60 | 9.40 (0.38); 14.08 / 7.98 / 6.13 | 8.76 (0.31); 8.92 / 8.20 / 9.15 |
| echokv-int4 | 2.99 (0.12); 3.39 / 2.87 / 2.71 | 4.37 (0.23); 6.38 / 3.86 / 2.88 | 4.29 (0.13); 4.39 / 4.27 / 4.21 |
