# EchoKV vs stock vLLM: 20261227_224938_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
68e246ea7f0bcbafad044923cf3be7fb36250491
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 64 x (8192 in, 1024 out) | stock | 619 (1.00x) | 65,536 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,091 (1.76x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit | 1,059 (1.71x) | 216,704 (3.31x) | 3.50 | 72,483 / 173,164 |
| 64 x (8192 in, 1024 out) | echokv-3bit | 1,075 (1.74x) | 243,712 (3.72x) | 3.00 | 53,678 / 153,679 |

## Serving (x stock at the same number of users)

| workload | config | users | tok/s | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | cache hits |
|---|---|---|---|---|---|---|---|---|
| 8K random | stock | 32 | 465 (1.00x) | 12,706 (1.00x) | 12 (1.00x) | 16,055 (1.00x) | 19,199 (1.00x) |  |
| 8K random | echokv-int4 | 32 | 662 (1.42x) | 2,724 (0.21x) | 32 (2.55x) | 10,766 (0.67x) | 18,710 (0.97x) |  |
| 8K random | echokv-3.5bit | 32 | 648 (1.39x) | 2,298 (0.18x) | 35 (2.86x) | 11,319 (0.70x) | 20,197 (1.05x) |  |
| 8K random | echokv-3bit | 32 | 676 (1.46x) | 1,608 (0.13x) | 38 (3.10x) | 11,394 (0.71x) | 21,087 (1.10x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.
