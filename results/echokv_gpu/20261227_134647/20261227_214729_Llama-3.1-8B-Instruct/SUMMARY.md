# EchoKV vs stock vLLM: 20261227_214729_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
91cb4c552169b300168180c1aec65e0045e24164
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,520 (1.00x) | 65,536 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,356 (1.52x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-4bit | 5,293 (1.50x) | 195,072 (2.98x) | 3.98 | 166,591 / 150,428 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit | 6,036 (1.71x) | 216,704 (3.31x) | 3.49 | 120,022 / 191,688 |
| 256 x (1024 in, 1024 out) | echokv-3bit | 5,998 (1.70x) | 243,712 (3.72x) | 3.00 | 60,519 / 200,926 |

## Serving (x stock at the same number of users)

| workload | config | users | tok/s | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | cache hits |
|---|---|---|---|---|---|---|---|---|
| 8K random | stock | 16 | 460 (1.00x) | 4,839 (1.00x) | 12 (1.00x) | 7,933 (1.00x) | 11,325 (1.00x) |  |
| 8K random | echokv-int4 | 16 | 605 (1.32x) | 1,339 (0.28x) | 21 (1.75x) | 6,722 (0.85x) | 9,285 (0.82x) |  |
| 8K random | echokv-4bit | 16 | 600 (1.30x) | 1,351 (0.28x) | 21 (1.75x) | 6,777 (0.85x) | 9,385 (0.83x) |  |
| 8K random | echokv-3.5bit | 16 | 602 (1.31x) | 1,356 (0.28x) | 21 (1.74x) | 6,756 (0.85x) | 9,356 (0.83x) |  |
| 8K random | echokv-3bit | 16 | 606 (1.32x) | 1,367 (0.28x) | 21 (1.72x) | 6,717 (0.85x) | 9,063 (0.80x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.
